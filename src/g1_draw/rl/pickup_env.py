"""Sim2Real RL Environment for Unitree G1 EDU U8 + BrainCo Revo 2 Any-Size Marker Pick-Up & Place.

Pure real-physics MuJoCo simulation (ZERO fake welds, ZERO retention collars):
  - Official Unitree G1 29-DOF (waist-locked 7-DOF right-arm gantry mode!) + official BrainCo Revo 2 CAD hand.
  - Real free-body cylindrical marker (<freejoint>) resting on a solid physical tabletop (fingers & marker both
    collide realistically with the table!).
  - Wide diameter randomization: 9.6 mm (thin marker/pencil) through 11.5 mm (slim Expo) up to 19.6 mm (jumbo Expo),
    at arbitrary table height, position, and yaw, with realistic camera/tactile/PD/latency sim2real DR.
  - Full 4-phase physical cycle: Approach -> Scoop & Adaptive Grasp -> Lift & Orient -> Place & Clean Release.
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

from ..sim.env_core import (
    LEFT_ARM_JOINTS,
    LEG_JOINTS,
    RIGHT_ARM_JOINTS,
    RIGHT_REVO2_JOINTS,
    WAIST_JOINTS,
    default_g1_xml_path,
)
from ..sim.scene_builder import _fmt, _lookat_xyaxes, default_revo2_dir, mat_to_quat_wxyz


@dataclass
class MarkerSpec:
    """Physical parameters of a free-body marker resting on the tabletop."""

    barrel_radius: float = 0.0062  # 12.4 mm OD (covers 9.6mm ultra-thin to 19.6mm jumbo Expo!)
    length: float = 0.138
    mass: float = 0.018
    barrel_friction: float = 1.45  # realistic silicone-pad-to-plastic friction
    rgba: Tuple[float, float, float, float] = (0.94, 0.95, 0.97, 1.0)
    cap_rgba: Tuple[float, float, float, float] = (0.10, 0.24, 0.58, 1.0)


@dataclass
class PickupRLConfig:
    """Domain randomization & control config for sim2real marker pick-and-place RL."""

    control_dt: float = 0.04  # 25 Hz (20 substeps of 2 ms) -> crisp 150-step full pick+lift+place episodes!
    domain_randomize: bool = True
    # Marker diameter range (meters radius): 4.8mm (9.6mm OD slim) -> 9.8mm (19.6mm OD jumbo Expo!)
    radius_range_m: Tuple[float, float] = (0.0048, 0.0098)
    length_range_m: Tuple[float, float] = (0.125, 0.155)
    mass_range_kg: Tuple[float, float] = (0.010, 0.032)
    # Tabletop & marker placement randomization (pelvis-anchored world frame: pelvis_z ~ 0.79m)
    table_z_range_m: Tuple[float, float] = (0.68, 0.82)
    marker_x_range_m: Tuple[float, float] = (0.26, 0.37)
    marker_y_range_m: Tuple[float, float] = (-0.16, 0.01)
    marker_yaw_range_rad: Tuple[float, float] = (-0.75, 0.75)  # +-43 deg on table
    # Sim2Real perception & hardware noise
    pos_obs_noise_m: float = 0.0045  # +-4.5 mm D435i/handcam marker pose error
    yaw_obs_noise_rad: float = 0.065  # +-3.7 deg marker yaw error
    rad_obs_noise_m: float = 0.0014  # +-1.4 mm diameter estimate error
    pd_noise: float = 0.18
    action_delay_max: int = 2
    vel_limit_range: Tuple[float, float] = (0.85, 2.2)
    sensor_noise_scale: float = 1.0
    # Phase durations (in 25 Hz control steps)
    steps_approach: int = 24
    steps_grasp: int = 40
    steps_lift: int = 38
    steps_place: int = 46
    # Action residual bounds
    max_dxyz_m: Tuple[float, float, float] = (0.028, 0.032, 0.026)
    max_dori_rad: float = 0.26
    max_dfinger: float = 0.45
    include_place_phase: bool = True


def _attach_pickup_revo2_right(g1_root: ET.Element, wrist_body: ET.Element, revo2_dir: Path) -> None:
    """Attach official BrainCo Revo 2 right hand with pure realistic tabletop-colliding silicone finger pads.

    NO web saddles, NO retention collars — pure physical palm + thumb + 4-finger contact capsules!
    """
    hand_xml_path = revo2_dir / "xml" / "revo2_right_hand.xml"
    mesh_dir = (revo2_dir / "meshes" / "revo2_right_hand").resolve()
    hroot = ET.parse(hand_xml_path).getroot()

    for g in list(wrist_body.findall("geom")):
        if g.attrib.get("mesh", "").endswith("rubber_hand"):
            wrist_body.remove(g)

    g1_default = g1_root.find("default")
    h_default = hroot.find("default")
    assert g1_default is not None
    if h_default is not None:
        existing_classes = {d.attrib.get("class") for d in g1_default.iter("default")}
        for child in list(h_default):
            cls_name = child.attrib.get("class")
            if cls_name and cls_name not in existing_classes:
                c_copy = copy.deepcopy(child)
                for sub in list(c_copy.findall("default")):
                    if sub.attrib.get("class") == "visual_hand":
                        sub.attrib["class"] = "visual_hand_right"
                jdef = c_copy.find("joint")
                if jdef is not None:
                    jdef.attrib["damping"] = "0.16"
                    jdef.attrib["armature"] = "0.003"
                    jdef.attrib["frictionloss"] = "0.02"
                g1_default.append(c_copy)

    g1_asset = g1_root.find("asset")
    h_asset = hroot.find("asset")
    assert g1_asset is not None and h_asset is not None
    existing_mats = {m.attrib.get("name") for m in g1_asset.findall("material")}
    existing_meshes = {m.attrib.get("name") for m in g1_asset.findall("mesh")}
    if "revo2_body_mat" not in existing_mats:
        ET.SubElement(g1_asset, "material", name="revo2_body_mat", rgba="0.16 0.17 0.20 1", specular="0.35", shininess="0.5")
    if "silver" not in existing_mats:
        ET.SubElement(g1_asset, "material", name="silver", rgba="0.82 0.84 0.87 1", specular="0.4", shininess="0.5")
    if "touch" not in existing_mats:
        ET.SubElement(g1_asset, "material", name="touch", rgba="0.22 0.62 0.86 1", specular="0.2", shininess="0.3")

    for m_el in h_asset.findall("mesh"):
        m_copy = copy.deepcopy(m_el)
        fname = m_copy.attrib["file"]
        m_copy.attrib["file"] = str((mesh_dir / fname).resolve()).replace("\\", "/")
        mname = m_copy.attrib.get("name", Path(fname).stem)
        if mname not in existing_meshes:
            g1_asset.append(m_copy)
            existing_meshes.add(mname)

    h_wb = hroot.find("worldbody")
    assert h_wb is not None
    base_body = copy.deepcopy(h_wb.find("body[@name='right_base_link']"))
    assert base_body is not None

    # Exact Unitree G1 -> BrainCo Revo 2 right wrist mounting transform
    R_mount = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    base_body.attrib["pos"] = "0.0415 -0.003 0.0"
    base_body.attrib["quat"] = _fmt(mat_to_quat_wxyz(R_mount))
    if base_body.find("inertial") is None:
        base_body.insert(0, ET.Element("inertial", pos="0 0 0.042", mass="0.34", diaginertia="0.00032 0.00030 0.00024"))

    for parent in list(base_body.iter("body")):
        for geom in list(parent.findall("geom")):
            is_vis = (geom.attrib.get("class") == "visual_hand") or (geom.attrib.get("contype") == "0")
            mesh_name = geom.attrib.get("mesh", "")
            if is_vis:
                if geom.attrib.get("class") == "visual_hand":
                    geom.attrib["class"] = "visual_hand_right"
                geom.attrib["group"] = "2"
                geom.attrib["contype"] = "0"
                geom.attrib["conaffinity"] = "0"
                geom.attrib["density"] = "0"
                if "touch" in mesh_name:
                    geom.attrib["material"] = "touch"
                elif "proximal" in mesh_name:
                    geom.attrib["material"] = "silver"
                else:
                    geom.attrib["material"] = "revo2_body_mat"
                geom.attrib.pop("rgba", None)
            else:
                parent.remove(geom)

    # Pure realistic silicone finger & palm colliders:
    # contype=2, conaffinity=4 -> collides with marker (contype=4, conaffinity=7) AND table (contype=4, conaffinity=7),
    # while never self-jamming adjacent fingers!
    col_kw = dict(
        group="3", contype="2", conaffinity="4",
        friction="2.4 0.06 0.015", condim="4", solref="0.006 1.0", solimp="0.94 0.99 0.0006",
    )
    ET.SubElement(base_body, "geom", name="right_palm_col", type="box", pos="0.004 0.0 0.048", size="0.011 0.032 0.034", **col_kw)

    for jnt in base_body.iter("joint"):
        if "actuatorfrcrange" in jnt.attrib:
            jnt.attrib["actuatorfrcrange"] = "-9.0 9.0"
        jname = jnt.attrib.get("name", "")
        if "distal_joint" in jname and "thumb" not in jname:
            jnt.attrib["range"] = "0 2.05"
        elif "proximal_joint" in jname and "thumb" not in jname:
            jnt.attrib["range"] = "0 1.65"

    # Thumb proximal + distal silicone pad (curved scoop profile for thin & thick barrels!)
    th_prox = base_body.find(".//body[@name='right_thumb_proximal_link']")
    if th_prox is not None:
        ET.SubElement(th_prox, "geom", name="right_th_p_col", type="capsule", fromto="0 0.008 0 0 0.044 0", size="0.0080", **col_kw)
    th_dist = base_body.find(".//body[@name='right_thumb_distal_link']")
    if th_dist is not None:
        ET.SubElement(th_dist, "geom", name="right_th_d_col", type="capsule", fromto="0.002 0.004 0.001 0.003 0.028 0.001", size="0.0082", **col_kw)

    # 4 fingers (index, middle, ring, pinky): realistic silicone pad capsules along +Z
    f_lens = {"index": (0.030, 0.034), "middle": (0.035, 0.038), "ring": (0.033, 0.037), "pinky": (0.027, 0.031)}
    for fname, (lp, ld) in f_lens.items():
        fp = base_body.find(f".//body[@name='right_{fname}_proximal_link']")
        if fp is not None:
            ET.SubElement(fp, "geom", name=f"right_{fname}_p_col", type="capsule", fromto=_fmt([0, 0, 0.006, 0, 0, lp]), size="0.0070", **col_kw)
        fd = base_body.find(f".//body[@name='right_{fname}_distal_link']")
        if fd is not None:
            ET.SubElement(fd, "geom", name=f"right_{fname}_d_col", type="capsule", fromto=_fmt([0.002, 0.0, 0.006, 0.011, 0.0, ld]), size="0.0078", **col_kw)

    for s in list(base_body.iter("site")):
        parent_map = {c: p for p in base_body.iter() for c in p}
        if s in parent_map:
            parent_map[s].remove(s)

    # Grasp pocket center site in right_base_link (measured directly from Revo 2 CAD finger/thumb closure!):
    #   +X = jaw-approach bisector normalize([0.66, 0.0, 0.75]) -> points straight DOWN (-Z) toward table during scoop!
    #        At this exact 48 deg tilt, thumb AND index/middle/ring/pinky kiss the tabletop at the SAME Z height
    #        straddling opposite sides of any 9.6-19.6mm marker barrel!
    #   +Y = ulnar-to-radial (thumb side = +Y, pinky side = -Y) -> aligns parallel to marker barrel shaft!
    #   +Z = jaw closing normal -> thumb on -Z, 4 fingers on +Z!
    ax_app = np.array([0.66, 0.0, 0.75], dtype=np.float64)
    ax_app /= np.linalg.norm(ax_app)
    ax_rad = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    ax_jaw = np.cross(ax_app, ax_rad)
    R_pick = np.column_stack([ax_app, ax_rad, ax_jaw])
    # Centered directly on the opposing midpoint between thumb_d and index/middle_d!
    ET.SubElement(
        base_body, "site", name="right_pickup_site",
        pos="0.052 0.012 0.064", quat=_fmt(mat_to_quat_wxyz(R_pick)), size="0.004", rgba="0.1 0.9 0.9 0.0",
    )

    # Tactile touch sites on all 5 distal fingertips
    tip_sites = {
        "thumb": ("right_thumb_distal_link", "0.002 0.018 0.0"),
        "index": ("right_index_distal_link", "0.008 0.0 0.024"),
        "middle": ("right_middle_distal_link", "0.008 0.0 0.026"),
        "ring": ("right_ring_distal_link", "0.008 0.0 0.025"),
        "pinky": ("right_pinky_distal_link", "0.008 0.0 0.022"),
    }
    for fname, (bname, spos) in tip_sites.items():
        b = base_body.find(f".//body[@name='{bname}']")
        if b is not None:
            ET.SubElement(b, "site", name=f"r_touch_{fname}", type="sphere", pos=spos, size="0.022", rgba="0.2 0.7 1.0 0.0")

    wrist_body.append(base_body)

    g1_contact = g1_root.find("contact")
    if g1_contact is None:
        g1_contact = ET.SubElement(g1_root, "contact")
    h_contact = hroot.find("contact")
    if h_contact is not None:
        for ex in h_contact.findall("exclude"):
            g1_contact.append(copy.deepcopy(ex))

    g1_eq = g1_root.find("equality")
    if g1_eq is None:
        g1_eq = ET.SubElement(g1_root, "equality")
    h_eq = hroot.find("equality")
    if h_eq is not None:
        for eq in h_eq.findall("joint"):
            eq_c = copy.deepcopy(eq)
            j1, j2 = eq_c.attrib["joint1"], eq_c.attrib["joint2"]
            if "proximal" in j1 and "distal" in j2:
                eq_c.attrib["joint1"] = j2
                eq_c.attrib["joint2"] = j1
            eq_c.attrib["solref"] = "0.004 1.0"
            g1_eq.append(eq_c)

    g1_act = g1_root.find("actuator")
    h_act = hroot.find("actuator")
    assert g1_act is not None and h_act is not None
    for act in h_act.findall("position"):
        a_c = copy.deepcopy(act)
        a_c.attrib["kp"] = "46"
        a_c.attrib["kv"] = "4.2"
        a_c.attrib["forcerange"] = "-7.5 7.5"
        if "thumb" not in a_c.attrib.get("joint", ""):
            a_c.attrib["ctrlrange"] = "0 1.65"
        g1_act.append(a_c)


def build_g1_pickup_xml(
    g1_xml_path: Path,
    marker: MarkerSpec,
    table_z: float,
    table_friction: float = 0.55,
    marker_init_xyz: Tuple[float, float, float] = (0.31, -0.07, 0.76),
    marker_init_yaw: float = 0.0,
    place_target_xy: Tuple[float, float] = (0.34, -0.14),
) -> str:
    """Build pure-physics MuJoCo scene: gantry G1 + Revo 2 right hand + solid table + free-body marker."""
    tree = ET.parse(g1_xml_path)
    root = tree.getroot()
    root.attrib["model"] = "g1_revo2_marker_pickup"

    compiler = root.find("compiler")
    assert compiler is not None
    mesh_dir = (g1_xml_path.parent / compiler.attrib.get("meshdir", "assets")).resolve()
    compiler.attrib["meshdir"] = str(mesh_dir).replace("\\", "/")

    option = root.find("option")
    assert option is not None
    option.attrib["timestep"] = "0.002"
    option.attrib["iterations"] = "40"
    option.attrib["noslip_iterations"] = "4"
    option.attrib["impratio"] = "8"
    option.attrib["cone"] = "pyramidal"
    option.attrib["jacobian"] = "dense"

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.68 0.68 0.70", ambient="0.34 0.34 0.37", specular="0.15 0.15 0.15")
    ET.SubElement(visual, "rgba", haze="0.12 0.18 0.26 1")
    ET.SubElement(visual, "global", offwidth="960", offheight="720")

    asset = root.find("asset")
    worldbody = root.find("worldbody")
    actuator = root.find("actuator")
    sensor = root.find("sensor")
    assert asset is not None and worldbody is not None and actuator is not None and sensor is not None

    ET.SubElement(asset, "texture", name="skybox", type="skybox", builtin="gradient", rgb1="0.88 0.91 0.96", rgb2="0.72 0.78 0.86", width="512", height="3072")
    ET.SubElement(asset, "texture", name="groundplane", type="2d", builtin="checker", mark="edge", rgb1="0.86 0.88 0.90", rgb2="0.80 0.82 0.85", markrgb="0.70 0.72 0.75", width="300", height="300")
    ET.SubElement(asset, "material", name="groundplane", texture="groundplane", texuniform="true", texrepeat="5 5", reflectance="0.06")
    ET.SubElement(worldbody, "geom", name="floor", size="0 0 0.05", type="plane", material="groundplane", contype="1", conaffinity="1")
    ET.SubElement(worldbody, "light", pos="-1.0 -1.2 2.4", dir="0.5 0.5 -1.0", diffuse="0.65 0.65 0.65", castshadow="false")

    pelvis = worldbody.find(".//body[@name='pelvis']")
    assert pelvis is not None
    for g in pelvis.iter("geom"):
        if g.attrib.get("class") == "collision":
            g.attrib["contype"] = "0"
            g.attrib["conaffinity"] = "0"
    fj = pelvis.find("freejoint")
    if fj is not None:
        pelvis.remove(fj)
    ET.SubElement(pelvis, "joint", name="pelvis_z_wbc", type="slide", axis="0 0 1", range="-0.16 0.12", damping="140")
    ET.SubElement(actuator, "position", name="pelvis_z_wbc", joint="pelvis_z_wbc", kp="18000", kv="900", ctrlrange="-0.14 0.10")

    for act in actuator.findall("position"):
        jname = act.attrib.get("joint", "")
        if jname == "pelvis_z_wbc":
            continue
        if "wrist" in jname:
            act.attrib["kp"] = "130"
            act.attrib["dampratio"] = "1.0"
        elif "shoulder" in jname or "elbow" in jname:
            act.attrib["kp"] = "240"
            act.attrib["dampratio"] = "1.0"
        elif "waist" in jname:
            act.attrib["kp"] = "340"
            act.attrib["dampratio"] = "1.0"
        else:
            act.attrib["kp"] = "220"
            act.attrib["dampratio"] = "1.0"

    right_wrist = worldbody.find(".//body[@name='right_wrist_yaw_link']")
    assert right_wrist is not None
    _attach_pickup_revo2_right(root, right_wrist, default_revo2_dir(g1_xml_path))

    # Solid folding table + flat whiteboard visual surface (contype=4, conaffinity=7 -> collides with BOTH fingers AND marker!)
    tbl_t = 0.018
    ET.SubElement(
        worldbody, "geom", name="table_top_geom", type="box",
        pos=_fmt([0.42, -0.05, table_z - tbl_t]), size="0.28 0.42 0.018",
        rgba="0.86 0.88 0.90 1", contype="4", conaffinity="7",
        friction=f"{table_friction:.3f} 0.008 0.0015", condim="4", solref="0.018 1.25", solimp="0.90 0.96 0.002",
    )
    # Visual whiteboard panel inset on table (pure visual)
    ET.SubElement(
        worldbody, "geom", name="wb_panel_vis", type="box",
        pos=_fmt([0.36, -0.06, table_z - 0.0005]), size="0.12 0.17 0.0006",
        rgba="0.97 0.98 0.99 1", contype="0", conaffinity="0",
    )
    # Visual green place target tray zone on table
    ET.SubElement(
        worldbody, "geom", name="place_zone_vis", type="box",
        pos=_fmt([place_target_xy[0], place_target_xy[1], table_z + 0.0004]), size="0.030 0.075 0.0004",
        rgba="0.18 0.78 0.42 0.55", contype="0", conaffinity="0",
    )
    for lx in (0.20, 0.62):
        for ly in (-0.38, 0.28):
            ET.SubElement(
                worldbody, "geom", name=f"tleg_{lx:.2f}_{ly:.2f}", type="cylinder",
                fromto=_fmt([lx, ly, 0.0, lx, ly, table_z - 2 * tbl_t]),
                size="0.016", rgba="0.22 0.24 0.28 1", contype="0", conaffinity="0",
            )

    # Pure REAL free-body marker lying flat on tabletop!
    # Marker local +Y axis is along the barrel shaft (so yaw=0 -> shaft runs along world Y, matching hand +Y!).
    r = float(marker.barrel_radius)
    half_l = 0.5 * float(marker.length) - r
    cy, sy = float(np.cos(marker_init_yaw)), float(np.sin(marker_init_yaw))
    R_mk = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    mb = ET.SubElement(worldbody, "body", name="free_marker", pos=_fmt(marker_init_xyz), quat=_fmt(mat_to_quat_wxyz(R_mk)))
    ET.SubElement(mb, "freejoint", name="marker_free")
    I_ax = max(0.5 * marker.mass * r * r, 8e-7)
    I_tr = max((1.0 / 12.0) * marker.mass * (marker.length ** 2), 1.5e-5)
    ET.SubElement(mb, "inertial", pos="0 0 0", mass=f"{marker.mass:.5f}", diaginertia=f"{I_tr:.7f} {I_ax:.7f} {I_tr:.7f}")

    # Physical marker barrel capsule (contype=4, conaffinity=7 -> collides with BOTH table AND Revo 2 fingers!)
    # Slight rolling damping (0.005) prevents unnatural infinite ice-skating on flat tables while still rolling realistically if bumped!
    ET.SubElement(
        mb, "geom", name="marker_barrel_col", type="capsule",
        fromto=_fmt([0.0, -half_l, 0.0, 0.0, half_l, 0.0]),
        size=f"{r:.5f}", rgba=_fmt(marker.rgba),
        contype="4", conaffinity="7", friction=f"{marker.barrel_friction:.3f} 0.035 0.008", condim="4",
        solref="0.007 1.0", solimp="0.93 0.98 0.0008",
    )
    # Visual marker writing nib at -Y end (points DOWN when wrist rolls to vertical fist grip!) & eraser cap at +Y end
    ET.SubElement(
        mb, "geom", name="marker_collar_vis", type="capsule",
        fromto=_fmt([0.0, -half_l - 0.002, 0.0, 0.0, -half_l + 0.016, 0.0]),
        size=f"{r * 1.02:.5f}", rgba=_fmt(marker.cap_rgba), contype="0", conaffinity="0",
    )
    ET.SubElement(
        mb, "geom", name="marker_nib_vis", type="capsule",
        fromto=_fmt([0.0, -half_l - 0.010, 0.0, 0.0, -half_l - 0.001, 0.0]),
        size=f"{max(r * 0.48, 0.0024):.5f}", rgba="0.08 0.12 0.25 1", contype="0", conaffinity="0",
    )
    ET.SubElement(mb, "site", name="marker_center", pos="0 0 0", size="0.003", rgba="1 0.8 0 0")
    ET.SubElement(mb, "site", name="marker_nib", pos=_fmt([0.0, -half_l - 0.010, 0.0]), size="0.003", rgba="0.1 0.9 0.3 0")

    # Cameras for crisp 3D + close-up hand showcase MP4s
    obs_eye = [-0.28, -0.78, table_z + 0.34]
    obs_tgt = [0.30, -0.07, table_z + 0.03]
    ET.SubElement(worldbody, "camera", name="observer_cam", pos=_fmt(obs_eye), xyaxes=_lookat_xyaxes(obs_eye, obs_tgt), fovy="44")
    cu_eye = [0.16, -0.44, table_z + 0.14]
    cu_tgt = [marker_init_xyz[0], marker_init_xyz[1], table_z + 0.03]
    ET.SubElement(worldbody, "camera", name="closeup_cam", pos=_fmt(cu_eye), xyaxes=_lookat_xyaxes(cu_eye, cu_tgt), fovy="38")

    for fname in ("thumb", "index", "middle", "ring", "pinky"):
        ET.SubElement(sensor, "touch", name=f"r_touch_{fname}", site=f"r_touch_{fname}")

    kf = root.find("keyframe")
    if kf is not None:
        root.remove(kf)
    return ET.tostring(root, encoding="unicode")


class G1MarkerPickPlaceEnv:
    """Gymnasium-style RL env: pick up ANY-size marker (9.6-19.6mm) off table, lift+orient, and place cleanly."""

    ACT_DIM = 10  # [d_across, d_along, dz, droll, dpitch, dyaw, dq_th_fl, dq_th_opp, dq_idx_mid, dq_rng_pnk]

    def __init__(self, cfg: Optional[PickupRLConfig] = None, seed: int = 42) -> None:
        self.cfg = cfg if cfg is not None else PickupRLConfig()
        self.rng = np.random.default_rng(seed)
        self.g1_xml_path = default_g1_xml_path()

        self.model: Optional[mujoco.MjModel] = None
        self.data: Optional[mujoco.MjData] = None
        self.ik_data: Optional[mujoco.MjData] = None
        self._renderer: Optional[mujoco.Renderer] = None
        self._cu_renderer: Optional[mujoco.Renderer] = None

        self.marker = MarkerSpec()
        self.table_z = 0.75
        self.marker_init_xy = np.array([0.32, -0.07], dtype=np.float64)
        self.marker_init_yaw = 0.0
        self.place_target_xy = np.array([0.34, -0.14], dtype=np.float64)
        self.obs_marker_xyz = np.zeros(3, dtype=np.float64)
        self.obs_marker_yaw = 0.0
        self.obs_marker_r = 0.0062

        self._step_i = 0
        self._ep_return = 0.0
        self._prev_action = np.zeros(self.ACT_DIM, dtype=np.float64)
        self._act_smooth = np.zeros(self.ACT_DIM, dtype=np.float64)
        self._act_queue: Deque[np.ndarray] = deque()
        self._action_delay = 0
        self._vel_limit = 1.4
        self._lifted_ok = False
        self._max_lift_h = 0.0
        self._placed_ok = False
        self._ctrl_prev = np.zeros(1, dtype=np.float64)

        obs0, _ = self.reset(seed=seed)
        self.obs_dim = int(obs0.shape[0])
        self.act_dim = self.ACT_DIM

    def _total_steps(self) -> int:
        c = self.cfg
        n = c.steps_approach + c.steps_grasp + c.steps_lift
        return n + (c.steps_place if c.include_place_phase else 0)

    def _phase_and_frac(self, step_i: int) -> Tuple[int, float]:
        c = self.cfg
        t1 = c.steps_approach
        t2 = t1 + c.steps_grasp
        t3 = t2 + c.steps_lift
        if step_i < t1:
            return 0, step_i / max(t1, 1)
        if step_i < t2:
            return 1, (step_i - t1) / max(c.steps_grasp, 1)
        if step_i < t3:
            return 2, (step_i - t2) / max(c.steps_lift, 1)
        return 3, min(1.0, (step_i - t3) / max(c.steps_place, 1))

    def _cache_ids(self) -> None:
        assert self.model is not None
        m = self.model
        self.jnt_qadr: Dict[str, int] = {}
        self.jnt_dadr: Dict[str, int] = {}
        self.act_id: Dict[str, int] = {}
        self.jnt_rng: Dict[str, Tuple[float, float]] = {}
        for jn in LEG_JOINTS + WAIST_JOINTS + LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS + RIGHT_REVO2_JOINTS:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
            self.jnt_qadr[jn] = int(m.jnt_qposadr[jid])
            self.jnt_dadr[jn] = int(m.jnt_dofadr[jid])
            self.act_id[jn] = int(aid)
            self.jnt_rng[jn] = (float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1]))

        self.r_dofs = np.array([self.jnt_dadr[j] for j in RIGHT_ARM_JOINTS], dtype=np.int32)
        self.r_lo = np.array([self.jnt_rng[j][0] for j in RIGHT_ARM_JOINTS], dtype=np.float64)
        self.r_hi = np.array([self.jnt_rng[j][1] for j in RIGHT_ARM_JOINTS], dtype=np.float64)
        self.r_q_nom = np.array([-0.42, -0.22, 0.05, 0.55, 0.0, 0.15, 0.0], dtype=np.float64)

        self.pickup_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_pickup_site")
        self.marker_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "marker_center")
        self.marker_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "marker_barrel_col")
        self.table_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top_geom")
        self.marker_qadr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "marker_free")])
        self.marker_dadr = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "marker_free")])
        self.pelvis_z_qadr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_z_wbc")])
        self.pelvis_z_aid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "pelvis_z_wbc"))

        self.thumb_geoms = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "right_th_p_col"),
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "right_th_d_col"),
        }
        self.finger_geoms = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"right_{fn}_{seg}_col")
            for fn in ("index", "middle", "ring", "pinky")
            for seg in ("p", "d")
        }
        self.palm_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "right_palm_col")
        self.all_hand_geoms = self.thumb_geoms | self.finger_geoms | {self.palm_geom}

        self.touch_adr = [
            int(m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, f"r_touch_{fn}")])
            for fn in ("thumb", "index", "middle", "ring", "pinky")
        ]

    def reset(
        self,
        seed: Optional[int] = None,
        marker: Optional[MarkerSpec] = None,
        table_z: Optional[float] = None,
        marker_xy: Optional[Tuple[float, float]] = None,
        marker_yaw: Optional[float] = None,
        place_xy: Optional[Tuple[float, float]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        c = self.cfg
        if marker is not None:
            self.marker = marker
        elif c.domain_randomize:
            r = float(self.rng.uniform(*c.radius_range_m))
            # Color-code slim vs standard vs jumbo markers visually!
            col = (0.10, 0.25, 0.62, 1.0) if r < 0.0064 else ((0.14, 0.56, 0.34, 1.0) if r < 0.0080 else (0.72, 0.16, 0.18, 1.0))
            self.marker = MarkerSpec(
                barrel_radius=r,
                length=float(self.rng.uniform(*c.length_range_m)),
                mass=float(self.rng.uniform(*c.mass_range_kg)),
                barrel_friction=float(self.rng.uniform(1.05, 1.95)),
                cap_rgba=col,
            )
        else:
            self.marker = MarkerSpec()

        self.table_z = float(table_z) if table_z is not None else (
            float(self.rng.uniform(*c.table_z_range_m)) if c.domain_randomize else 0.75
        )
        mx, my = marker_xy if marker_xy is not None else (
            (float(self.rng.uniform(*c.marker_x_range_m)), float(self.rng.uniform(*c.marker_y_range_m)))
            if c.domain_randomize
            else (0.32, -0.06)
        )
        self.marker_init_xy = np.array([mx, my], dtype=np.float64)
        self.marker_init_yaw = float(marker_yaw) if marker_yaw is not None else (
            float(self.rng.uniform(*c.marker_yaw_range_rad)) if c.domain_randomize else 0.0
        )
        if place_xy is not None:
            self.place_target_xy = np.array(place_xy, dtype=np.float64)
        elif c.domain_randomize:
            px = float(np.clip(mx + self.rng.uniform(-0.04, 0.04), 0.26, 0.38))
            py = float(np.clip(my + self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.04, 0.07), -0.18, 0.02))
            self.place_target_xy = np.array([px, py], dtype=np.float64)
        else:
            self.place_target_xy = np.array([0.33, -0.13], dtype=np.float64)

        tbl_fric = float(self.rng.uniform(0.32, 0.85)) if c.domain_randomize else 0.55
        mk_xyz = (mx, my, self.table_z + self.marker.barrel_radius + 0.0005)
        xml_str = build_g1_pickup_xml(
            self.g1_xml_path,
            marker=self.marker,
            table_z=self.table_z,
            table_friction=tbl_fric,
            marker_init_xyz=mk_xyz,
            marker_init_yaw=self.marker_init_yaw,
            place_target_xy=(float(self.place_target_xy[0]), float(self.place_target_xy[1])),
        )
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._cu_renderer is not None:
            self._cu_renderer.close()
            self._cu_renderer = None

        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self._cache_ids()

        # Sim2Real actuator PD stiffness, velocity limit & latency randomization
        if c.domain_randomize:
            pd_sc = float(self.rng.uniform(1.0 - c.pd_noise, 1.0 + c.pd_noise))
            for jn in RIGHT_ARM_JOINTS:
                aid = self.act_id[jn]
                j_sc = pd_sc * float(self.rng.uniform(0.90, 1.10))
                self.model.actuator_gainprm[aid, 0] *= j_sc
                self.model.actuator_biasprm[aid, 1] *= j_sc
            self._action_delay = int(self.rng.integers(0, c.action_delay_max + 1))
            self._vel_limit = float(self.rng.uniform(*c.vel_limit_range))
            self.obs_marker_xyz = np.array(mk_xyz) + self.rng.uniform(-c.pos_obs_noise_m, c.pos_obs_noise_m, size=3)
            self.obs_marker_yaw = self.marker_init_yaw + float(self.rng.uniform(-c.yaw_obs_noise_rad, c.yaw_obs_noise_rad))
            self.obs_marker_r = float(np.clip(self.marker.barrel_radius + self.rng.uniform(-c.rad_obs_noise_m, c.rad_obs_noise_m), 0.004, 0.012))
        else:
            self._action_delay = 0
            self._vel_limit = 1.4
            self.obs_marker_xyz = np.array(mk_xyz, dtype=np.float64)
            self.obs_marker_yaw = self.marker_init_yaw
            self.obs_marker_r = self.marker.barrel_radius

        # Initialize G1 in gantry-locked upright waist hovering ~12 cm above the marker!
        pelvis_dz = float(np.clip(self.table_z - 0.76, -0.08, 0.08))
        self.data.qpos[self.pelvis_z_qadr] = pelvis_dz
        self.data.ctrl[self.pelvis_z_aid] = pelvis_dz

        init_q = {
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.02,
            "left_shoulder_pitch_joint": 0.10,
            "left_shoulder_roll_joint": 0.25,
            "left_elbow_joint": 0.70,
            "right_shoulder_pitch_joint": -0.55,
            "right_shoulder_roll_joint": -0.20,
            "right_shoulder_yaw_joint": 0.05,
            "right_elbow_joint": 0.45,
            "right_wrist_roll_joint": -1.25,  # palm facing down toward table
            "right_wrist_pitch_joint": 0.10,
            "right_wrist_yaw_joint": 0.0,
        }
        for jn, v in init_q.items():
            self.data.qpos[self.jnt_qadr[jn]] = v
            self.data.ctrl[self.act_id[jn]] = v

        # Start hand in pre-grasp wide jaw stance with thumb opposed cleanly across from 4 fingers
        self._set_revo2_right((0.12, 0.85, 0.28, 0.28, 0.28, 0.28))
        for jn in RIGHT_REVO2_JOINTS:
            self.data.qpos[self.jnt_qadr[jn]] = self.data.ctrl[self.act_id[jn]]
        mujoco.mj_forward(self.model, self.data)

        # Solve clean starting hover pose 11.5 cm directly above marker!
        p_start = np.array([self.obs_marker_xyz[0], self.obs_marker_xyz[1], self.table_z + 0.115], dtype=np.float64)
        R_start = self._desired_palm_rot(self.obs_marker_yaw, palm_down_blend=1.0)
        q_init_r = self._solve_right_ik(p_start, R_start, n_iters=22, dt=0.25, vel_lim=20.0)
        for jn, v in zip(RIGHT_ARM_JOINTS, q_init_r):
            self.data.qpos[self.jnt_qadr[jn]] = v
            self.data.ctrl[self.act_id[jn]] = v
        mujoco.mj_forward(self.model, self.data)
        self._apply_arm_targets(q_init_r)

        # Settle marker calmly onto table for 15 steps
        for _ in range(15):
            mujoco.mj_step(self.model, self.data)

        self._ctrl_prev = self.data.ctrl.copy()
        self._step_i = 0
        self._ep_return = 0.0
        self._prev_action[:] = 0.0
        self._act_smooth[:] = 0.0
        self._act_queue.clear()
        for _ in range(self._action_delay):
            self._act_queue.append(np.zeros(self.ACT_DIM, dtype=np.float64))
        self._lifted_ok = False
        self._max_lift_h = 0.0
        self._placed_ok = False

        info = {
            "diameter_mm": self.marker.barrel_radius * 2000.0,
            "table_z": self.table_z,
            "marker_yaw_deg": float(np.rad2deg(self.marker_init_yaw)),
        }
        return self._get_obs(), info

    def _set_revo2_right(self, q_norm: Sequence[float]) -> None:
        assert self.data is not None
        for jn, u in zip(RIGHT_REVO2_JOINTS, q_norm):
            lo, hi = self.jnt_rng[jn]
            self.data.ctrl[self.act_id[jn]] = lo + float(np.clip(u, 0.0, 1.0)) * (hi - lo)

    def _get_revo2_q_norm(self) -> np.ndarray:
        assert self.data is not None
        out = np.zeros(6, dtype=np.float64)
        for i, jn in enumerate(RIGHT_REVO2_JOINTS):
            lo, hi = self.jnt_rng[jn]
            out[i] = float(np.clip((self.data.qpos[self.jnt_qadr[jn]] - lo) / max(hi - lo, 1e-6), 0.0, 1.0))
        return out

    def _get_revo2_tactile(self) -> np.ndarray:
        assert self.data is not None
        t = np.array([float(self.data.sensordata[a]) for a in self.touch_adr], dtype=np.float64)
        if self.cfg.domain_randomize and self.cfg.sensor_noise_scale > 0.0:
            t = np.maximum(0.0, t + self.rng.normal(0.0, 0.30 * self.cfg.sensor_noise_scale, size=5))
        return t

    def _desired_palm_rot(self, marker_yaw: float, palm_down_blend: float, d_ori: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute desired rotation matrix R_site [approach(+X), shaft_radial(+Y), jaw_normal(+Z)] in world frame.

        - palm_down_blend = 1.0 (Approach / Scoop / Place):
            +X (jaw bisector) points straight DOWN (-Z) toward tabletop so thumb & 4 fingertips straddle marker evenly!
            +Y (radial thumb-to-pinky) aligns along marker shaft (yaw)!
        - palm_down_blend = 0.0 (Lifted Option B Vertical Fist Writing Grip!):
            +Y (radial thumb-up) points UP (+Z) so marker nib (-Y) points straight DOWN at the whiteboard!
        """
        cy, sy = float(np.cos(marker_yaw)), float(np.sin(marker_yaw))
        x_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        y_down = np.array([-sy, cy, 0.0], dtype=np.float64)
        z_down = np.cross(x_down, y_down)

        # Vertical fist writing grip frame: +Y (thumb) UP (+Z), +X (jaw bisector) forward-left!
        y_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x_up = np.array([0.72, 0.69, 0.0], dtype=np.float64)
        x_up /= np.linalg.norm(x_up)
        z_up = np.cross(x_up, y_up)

        b = float(np.clip(palm_down_blend, 0.0, 1.0))
        x_ax = b * x_down + (1.0 - b) * x_up
        x_ax /= max(np.linalg.norm(x_ax), 1e-8)
        y_ax = b * y_down + (1.0 - b) * y_up
        y_ax = y_ax - np.dot(y_ax, x_ax) * x_ax
        y_ax /= max(np.linalg.norm(y_ax), 1e-8)
        z_ax = np.cross(x_ax, y_ax)
        R = np.column_stack([x_ax, y_ax, z_ax])

        if d_ori is not None and float(np.linalg.norm(d_ori)) > 1e-6:
            rx, ry, rz = float(d_ori[0]), float(d_ori[1]), float(d_ori[2])
            cx_, sx_ = np.cos(rx), np.sin(rx)
            cy_, sy_ = np.cos(ry), np.sin(ry)
            cz_, sz_ = np.cos(rz), np.sin(rz)
            Rx = np.array([[1, 0, 0], [0, cx_, -sx_], [0, sx_, cx_]])
            Ry = np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]])
            Rz = np.array([[cz_, -sz_, 0], [sz_, cz_, 0], [0, 0, 1]])
            R = R @ Rz @ Ry @ Rx
        return R

    def _solve_right_ik(
        self,
        p_target: np.ndarray,
        R_target: np.ndarray,
        n_iters: int = 8,
        dt: float = 0.04,
        vel_lim: Optional[float] = None,
    ) -> np.ndarray:
        """7-DOF waist-locked right-arm DLS IK tracking right_pickup_site 6D pose cleanly."""
        assert self.model is not None and self.data is not None and self.ik_data is not None
        self.ik_data.qpos[:] = self.data.qpos[:]
        self.ik_data.qvel[:] = 0.0
        q_start = np.array([self.data.qpos[self.jnt_qadr[j]] for j in RIGHT_ARM_JOINTS], dtype=np.float64)
        q_cur = q_start.copy()

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        lam = 0.015
        ori_w = 0.14

        for _ in range(n_iters):
            mujoco.mj_kinematics(self.model, self.ik_data)
            mujoco.mj_comPos(self.model, self.ik_data)
            p_cur = self.ik_data.site_xpos[self.pickup_site]
            R_cur = self.ik_data.site_xmat[self.pickup_site].reshape(3, 3)

            e_pos = p_target - p_cur
            en = float(np.linalg.norm(e_pos))
            if en > 0.08:
                e_pos = e_pos * (0.08 / en)
            # 3D SO(3) orientation error vector
            e_ori = 0.5 * (
                np.cross(R_cur[:, 0], R_target[:, 0])
                + np.cross(R_cur[:, 1], R_target[:, 1])
                + np.cross(R_cur[:, 2], R_target[:, 2])
            )

            mujoco.mj_jacSite(self.model, self.ik_data, jacp, jacr, self.pickup_site)
            J = np.vstack([jacp[:, self.r_dofs], ori_w * jacr[:, self.r_dofs]])
            err = np.concatenate([e_pos, ori_w * e_ori])

            A = J.T @ J + (lam ** 2) * np.eye(7)
            dq_task = np.linalg.solve(A, J.T @ err)
            N_proj = np.eye(7) - np.linalg.solve(A, J.T @ J)
            dq = dq_task + 0.08 * (N_proj @ (self.r_q_nom - q_cur))
            mx = float(np.max(np.abs(dq)))
            if mx > 0.25:
                dq *= 0.25 / mx
            q_cur = np.clip(q_cur + dq, self.r_lo + 0.02, self.r_hi - 0.02)
            for jn, val in zip(RIGHT_ARM_JOINTS, q_cur):
                self.ik_data.qpos[self.jnt_qadr[jn]] = val

        vl = self._vel_limit if vel_lim is None else vel_lim
        max_dq = vl * dt
        q_out = q_start + np.clip(q_cur - q_start, -max_dq, max_dq)
        return np.clip(q_out, self.r_lo + 0.02, self.r_hi - 0.02)

    def _apply_arm_targets(self, q_r: np.ndarray) -> None:
        assert self.model is not None and self.data is not None
        for jn, v in zip(RIGHT_ARM_JOINTS, q_r):
            aid = self.act_id[jn]
            lo, hi = self.jnt_rng[jn]
            kp = float(self.model.actuator_gainprm[aid, 0])
            q_cmd = float(v) + (float(self.data.qfrc_bias[self.jnt_dadr[jn]]) / kp if kp > 1.0 else 0.0)
            self.data.ctrl[aid] = float(np.clip(q_cmd, lo, hi))

    def _phase_reference(self, step_i: int) -> Tuple[np.ndarray, float, np.ndarray]:
        """Analytical base phase trajectory (position, palm_down_blend, 6-DOF Revo 2 pre-shape) that RL refines!"""
        phase, frac = self._phase_and_frac(step_i)
        s = frac * frac * (3.0 - 2.0 * frac)
        mx, my = float(self.obs_marker_xyz[0]), float(self.obs_marker_xyz[1])
        r_est = self.obs_marker_r
        z_mk = self.table_z + r_est
        # CAD-optimal Revo 2 minimum pinch gap: fg=0.72 (jumbo) -> 0.79 (slim, 7.1mm gap!), th=0.90->1.00, opp=0.92->1.00!
        thinness = float(np.clip((0.0095 - r_est) / (0.0095 - 0.0048), 0.0, 1.0))
        q_close_f = 0.72 + 0.07 * thinness
        q_close_th = 0.90 + 0.10 * thinness
        q_opp = 0.92 + 0.08 * thinness
        q_pre_t, q_pre_f = 0.32, 0.30
        # Smooth tabletop scoop height & centering across 9.6mm slim -> 19.6mm jumbo Expo:
        z_grasp = self.table_z + r_est + (0.022 - 0.017 * thinness)
        x_bias = -0.020 + 0.014 * thinness
        cy, sy = float(np.cos(self.obs_marker_yaw)), float(np.sin(self.obs_marker_yaw))
        mx_c = mx + cy * x_bias
        my_c = my + sy * x_bias

        if phase == 0:
            # Approach cleanly from +11.5cm down to +2.8cm above grasp height with pre-shaped symmetric jaws!
            z_ref = self.table_z + 0.115 * (1.0 - s) + (z_grasp + 0.028) * s
            p_ref = np.array([mx_c, my_c, z_ref], dtype=np.float64)
            q_hand = np.array([q_pre_t, q_opp, q_pre_f, q_pre_f, q_pre_f, q_pre_f], dtype=np.float64)
            return p_ref, 1.0, q_hand
        elif phase == 1:
            # Scoop & Grasp: descend symmetrically straddling marker, then close thumb & 4 fingers simultaneously!
            a_dn = min(1.0, frac / 0.35)
            z_ref = (z_grasp + 0.028) * (1.0 - a_dn) + z_grasp * a_dn
            p_ref = np.array([mx_c, my_c, z_ref], dtype=np.float64)
            a_c = float(np.clip((frac - 0.30) / 0.45, 0.0, 1.0))
            q_hand = np.array(
                [
                    q_pre_t + a_c * (q_close_th - q_pre_t),
                    q_opp,
                    q_pre_f + a_c * (q_close_f - q_pre_f),
                    q_pre_f + a_c * (q_close_f - q_pre_f),
                    q_pre_f + a_c * (q_close_f - q_pre_f),
                    q_pre_f + a_c * (q_close_f - q_pre_f),
                ],
                dtype=np.float64,
            )
            return p_ref, 1.0, q_hand
        elif phase == 2:
            # Lift +13.5 cm off table & smoothly rotate wrist toward upright writing posture (calm smooth twist!)
            z_ref = z_grasp * (1.0 - s) + (self.table_z + 0.138) * s
            p_ref = np.array([mx_c, my_c, z_ref], dtype=np.float64)
            rot_blend = 1.0 - 0.72 * float(np.clip((frac - 0.38) / 0.62, 0.0, 1.0))
            q_hand = np.array([q_close_th, q_opp, q_close_f, q_close_f, q_close_f, q_close_f], dtype=np.float64)
            return p_ref, rot_blend, q_hand
        else:
            # Place & Release: carry to place_target_xy -> lower calmly -> pause to kill momentum -> open thumb-first -> lift!
            px = float(self.place_target_xy[0]) + cy * x_bias
            py = float(self.place_target_xy[1]) + sy * x_bias
            if frac < 0.30:
                a = frac / 0.30
                a_s = a * a * (3.0 - 2.0 * a)
                p_ref = np.array([mx_c * (1 - a_s) + px * a_s, my_c * (1 - a_s) + py * a_s, self.table_z + 0.138], dtype=np.float64)
                rot_blend = 0.28 + 0.72 * a_s
                q_hand = np.array([q_close_th, q_opp, q_close_f, q_close_f, q_close_f, q_close_f], dtype=np.float64)
            elif frac < 0.58:
                a = (frac - 0.30) / 0.28
                a_s = a * a * (3.0 - 2.0 * a)
                p_ref = np.array([px, py, (self.table_z + 0.138) * (1 - a_s) + (z_grasp + 0.008) * a_s], dtype=np.float64)
                rot_blend = 1.0
                q_hand = np.array([q_close_th, q_opp, q_close_f, q_close_f, q_close_f, q_close_f], dtype=np.float64)
            elif frac < 0.66:
                # Calm 4-tick settle pause right on tabletop before releasing!
                p_ref = np.array([px, py, z_grasp + 0.008], dtype=np.float64)
                rot_blend = 1.0
                q_hand = np.array([q_close_th, q_opp, q_close_f, q_close_f, q_close_f, q_close_f], dtype=np.float64)
            elif frac < 0.82:
                a = (frac - 0.66) / 0.16
                p_ref = np.array([px, py, z_grasp + 0.010], dtype=np.float64)
                rot_blend = 1.0
                a_f = float(np.clip((a - 0.25) / 0.75, 0.0, 1.0))
                q_hand = np.array(
                    [
                        q_close_th * (1.0 - a) + 0.10 * a,
                        q_opp - 0.10 * a,
                        q_close_f * (1.0 - a_f) + 0.20 * a_f,
                        q_close_f * (1.0 - a_f) + 0.20 * a_f,
                        q_close_f * (1.0 - a_f) + 0.20 * a_f,
                        q_close_f * (1.0 - a_f) + 0.20 * a_f,
                    ],
                    dtype=np.float64,
                )
            else:
                a = (frac - 0.82) / 0.18
                p_ref = np.array([px, py, (z_grasp + 0.010) * (1 - a) + (self.table_z + 0.120) * a], dtype=np.float64)
                rot_blend = 1.0
                q_hand = np.array([0.10, 0.80, 0.20, 0.20, 0.20, 0.20], dtype=np.float64)
            return p_ref, rot_blend, q_hand

    def _measure_contacts(self) -> Tuple[float, float, float, float]:
        """Return (thumb_marker_N, fingers_marker_N, palm_marker_N, hand_table_N) from MuJoCo contacts."""
        assert self.model is not None and self.data is not None
        f_th, f_fg, f_pl, f_tbl = 0.0, 0.0, 0.0, 0.0
        cf = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 == self.marker_geom or g2 == self.marker_geom:
                other = g2 if g1 == self.marker_geom else g1
                if other in self.all_hand_geoms:
                    mujoco.mj_contactForce(self.model, self.data, i, cf)
                    fn = float(max(0.0, cf[0]))
                    if other in self.thumb_geoms:
                        f_th += fn
                    elif other in self.finger_geoms:
                        f_fg += fn
                    else:
                        f_pl += fn
            if g1 == self.table_geom or g2 == self.table_geom:
                other = g2 if g1 == self.table_geom else g1
                if other in self.all_hand_geoms:
                    mujoco.mj_contactForce(self.model, self.data, i, cf)
                    f_tbl += float(max(0.0, cf[0]))
        return f_th, f_fg, f_pl, f_tbl

    def _get_obs(self) -> np.ndarray:
        assert self.data is not None
        phase, frac = self._phase_and_frac(self._step_i)
        p_ref, rot_blend, _ = self._phase_reference(self._step_i)
        p_hand = self.data.site_xpos[self.pickup_site].copy()
        R_hand = self.data.site_xmat[self.pickup_site].reshape(3, 3)
        R_des = self._desired_palm_rot(self.obs_marker_yaw, rot_blend)

        # Rotate relative hand->marker vector into marker-yaw frame so policy generalizes across ALL yaws!
        cy, sy = float(np.cos(-self.obs_marker_yaw)), float(np.sin(-self.obs_marker_yaw))
        Rz_inv = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        rel_mk = Rz_inv @ (p_hand - self.obs_marker_xyz)
        rel_ref = Rz_inv @ (p_hand - p_ref)
        ori_err = 0.5 * (
            np.cross(R_hand[:, 0], R_des[:, 0])
            + np.cross(R_hand[:, 1], R_des[:, 1])
            + np.cross(R_hand[:, 2], R_des[:, 2])
        )

        hq = self._get_revo2_q_norm()
        ht = np.clip(self._get_revo2_tactile() / 12.0, 0.0, 3.0)
        q_arm = np.array([self.data.qpos[self.jnt_qadr[j]] for j in RIGHT_ARM_JOINTS], dtype=np.float64)
        dq_arm = np.array([self.data.qvel[self.jnt_dadr[j]] for j in RIGHT_ARM_JOINTS], dtype=np.float64) * 0.4
        if self.cfg.domain_randomize and self.cfg.sensor_noise_scale > 0.0:
            q_arm += self.rng.normal(0.0, 0.003 * self.cfg.sensor_noise_scale, size=7)
            dq_arm += self.rng.normal(0.0, 0.015 * self.cfg.sensor_noise_scale, size=7)

        f_th, f_fg, f_pl, f_tbl = self._measure_contacts()
        wrench_obs = np.clip(np.array([(f_th + f_fg + f_pl) / 10.0, f_tbl / 10.0, float(f_th > 0.3 and f_fg > 0.3)]), 0.0, 3.0)
        if self.cfg.domain_randomize and self.cfg.sensor_noise_scale > 0.0:
            wrench_obs[:2] = np.maximum(0.0, wrench_obs[:2] + self.rng.normal(0.0, 0.04, size=2))

        ph_oh = np.zeros(4, dtype=np.float64)
        ph_oh[phase] = 1.0
        r_norm = (self.obs_marker_r - 0.0073) / 0.0025

        return np.concatenate(
            [
                np.clip(rel_mk * 8.0, -3.0, 3.0),
                np.clip(rel_ref * 12.0, -3.0, 3.0),
                np.clip(ori_err * 2.0, -3.0, 3.0),
                hq,
                ht,
                q_arm,
                np.clip(dq_arm, -3.0, 3.0),
                wrench_obs,
                ph_oh,
                [frac, r_norm],
                self._prev_action,
            ]
        ).astype(np.float32)

    def step(
        self,
        action: np.ndarray,
        on_frame: Optional[Callable[["G1MarkerPickPlaceEnv"], None]] = None,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.model is not None and self.data is not None
        raw_act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self._action_delay > 0:
            self._act_queue.append(raw_act)
            act_del = self._act_queue.popleft()
        else:
            act_del = raw_act
        # Smooth low-pass action filter -> silky real-G1 hand motion & zero high-freq jitter batting markers away!
        self._act_smooth = 0.45 * act_del + 0.55 * self._act_smooth
        act = self._act_smooth

        phase, frac = self._phase_and_frac(self._step_i)
        p_ref, rot_blend, qh_ref = self._phase_reference(self._step_i)

        # Rotate Cartesian residual from marker frame back to world frame
        cy, sy = float(np.cos(self.obs_marker_yaw)), float(np.sin(self.obs_marker_yaw))
        Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        d_local = np.array(
            [act[0] * self.cfg.max_dxyz_m[0], act[1] * self.cfg.max_dxyz_m[1], act[2] * self.cfg.max_dxyz_m[2]],
            dtype=np.float64,
        )
        p_tgt = p_ref + Rz @ d_local
        # Hard tabletop floor guard: never command pickup_site below tabletop!
        p_tgt[2] = max(p_tgt[2], self.table_z + 0.004)
        d_ori = act[3:6] * self.cfg.max_dori_rad
        R_tgt = self._desired_palm_rot(self.obs_marker_yaw, rot_blend, d_ori=d_ori)

        q_r_cmd = self._solve_right_ik(p_tgt, R_tgt, n_iters=6, dt=self.cfg.control_dt)
        self._apply_arm_targets(q_r_cmd)

        # Learned 6-DOF BrainCo Revo 2 adaptive finger residual (keeps thumb opposed >= 0.78 during grasp/lift!)
        df = act[6:10] * self.cfg.max_dfinger
        qh_cmd = qh_ref + np.array([df[0], 0.35 * df[1], df[2], df[2], df[3], df[3]], dtype=np.float64)
        if phase in (1, 2):
            qh_cmd[1] = max(qh_cmd[1], 0.78)
        self._set_revo2_right(np.clip(qh_cmd, 0.0, 1.0))

        # Smooth 500 Hz interpolation across 20 physics substeps (matches real G1 DDS!)
        n_sub = max(1, int(round(self.cfg.control_dt / self.model.opt.timestep)))
        ctrl_end = self.data.ctrl.copy()
        ctrl_start = self._ctrl_prev.copy()
        max_f_th, max_f_fg, max_f_tbl = 0.0, 0.0, 0.0
        for sub_i in range(n_sub):
            a = (sub_i + 1) / float(n_sub)
            self.data.ctrl[:] = (1.0 - a) * ctrl_start + a * ctrl_end
            mujoco.mj_step(self.model, self.data)
            if (sub_i & 3) == 3:
                f_th, f_fg, _, f_tbl = self._measure_contacts()
                max_f_th = max(max_f_th, f_th)
                max_f_fg = max(max_f_fg, f_fg)
                max_f_tbl = max(max_f_tbl, f_tbl)
        self._ctrl_prev = ctrl_end
        if on_frame is not None:
            on_frame(self)

        # Evaluate true physical pick / hold / lift / place outcome
        p_hand = self.data.site_xpos[self.pickup_site].copy()
        p_mk = self.data.site_xpos[self.marker_site].copy()
        mk_vel = float(np.linalg.norm(self.data.qvel[self.marker_dadr : self.marker_dadr + 3]))
        dist_hm = float(np.linalg.norm(p_hand - p_mk))
        mk_lift_h = float(p_mk[2] - (self.table_z + self.marker.barrel_radius))
        self._max_lift_h = max(self._max_lift_h, mk_lift_h)
        has_force_closure = (max_f_th >= 0.45) and (max_f_fg >= 0.45)
        dist_place = float(np.hypot(p_mk[0] - self.place_target_xy[0], p_mk[1] - self.place_target_xy[1]))

        # Smooth shaped reward across all 4 phases (allows gentle silicone tabletop brush; strongly rewards bilateral pinch + lift + calm place!)
        r_tbl_slam = -0.008 * min(40.0, max(0.0, max_f_tbl - 45.0))
        act_diff = raw_act - self._prev_action
        r_smooth = -0.035 * float(np.dot(act_diff, act_diff)) - 0.008 * float(np.dot(raw_act, raw_act))

        if phase == 0:
            # Approach cleanly above marker without knocking it away!
            r_reach = 2.5 * float(np.exp(-((dist_hm / 0.050) ** 2)))
            r_still = -2.5 * max(0.0, float(np.hypot(p_mk[0] - self.marker_init_xy[0], p_mk[1] - self.marker_init_xy[1])) - 0.018)
            step_r = r_reach + r_still
        elif phase == 1:
            # Scoop & Adaptive Grasp: align pocket right onto barrel + achieve bilateral thumb + fingers force closure!
            r_align = 4.0 * float(np.exp(-((dist_hm / 0.032) ** 2)))
            r_touch = (2.2 if max_f_th >= 0.35 else 0.0) + (2.2 if max_f_fg >= 0.35 else 0.0)
            r_closure = 6.5 if has_force_closure else 0.0
            mk_drift = float(np.hypot(p_mk[0] - self.marker_init_xy[0], p_mk[1] - self.marker_init_xy[1]))
            r_knock = -3.0 * max(0.0, mk_drift - 0.045)
            step_r = r_align + r_touch + r_closure + r_knock
        elif phase == 2:
            # Lift & Orient to writing posture: HUGE dense reward for carrying marker cleanly up off the table!
            r_hold = 3.5 * float(np.exp(-((dist_hm / 0.045) ** 2))) + (4.5 if has_force_closure else -0.8)
            r_lift = 14.0 * float(np.clip(mk_lift_h / 0.095, 0.0, 1.3))
            if mk_lift_h >= 0.072 and (dist_hm <= 0.072 or has_force_closure):
                self._lifted_ok = True
                r_lift += 6.0
            step_r = r_hold + r_lift
        else:
            # Place & Release cleanly onto green target zone without dropping from high up or rolling away!
            if frac < 0.62:
                # Carry calmly to drop zone while still holding marker
                r_carry = 3.5 * float(np.exp(-((dist_hm / 0.045) ** 2))) + 5.0 * float(np.exp(-((dist_place / 0.055) ** 2)))
                step_r = r_carry + (3.0 if has_force_closure else -0.8)
            else:
                # Release & lift hand clear while marker stays calmly on the table inside target zone!
                hand_clear = float(np.clip((p_hand[2] - (self.table_z + 0.05)) / 0.05, 0.0, 1.0))
                mk_on_table = 1.0 if (abs(mk_lift_h) < 0.018 and mk_vel < 0.10) else 0.0
                r_rel = 5.5 * float(np.exp(-((dist_place / 0.050) ** 2))) * (0.3 + 0.7 * mk_on_table)
                r_clr = 3.0 * hand_clear * (1.0 if max_f_th < 0.25 and max_f_fg < 0.25 else 0.0)
                if frac >= 0.86 and mk_on_table > 0.5 and dist_place < 0.065 and hand_clear > 0.45 and self._lifted_ok:
                    self._placed_ok = True
                    r_rel += 8.0
                step_r = r_rel + r_clr

        reward = step_r + r_tbl_slam + r_smooth
        self._prev_action = raw_act.copy()
        self._step_i += 1
        terminated = self._step_i >= self._total_steps()
        if terminated:
            if self._lifted_ok:
                reward += 60.0
            if self._placed_ok:
                reward += 70.0
        self._ep_return += reward

        info = {
            "phase": phase,
            "diameter_mm": self.marker.barrel_radius * 2000.0,
            "dist_hm_mm": dist_hm * 1000.0,
            "mk_lift_mm": mk_lift_h * 1000.0,
            "max_lift_mm": self._max_lift_h * 1000.0,
            "lifted_ok": float(self._lifted_ok),
            "placed_ok": float(self._placed_ok),
            "dist_place_mm": dist_place * 1000.0,
            "f_thumb": max_f_th,
            "f_fingers": max_f_fg,
            "f_table": max_f_tbl,
            "ep_return": self._ep_return,
        }
        return self._get_obs(), float(reward), terminated, False, info

    def render(self, camera: str = "observer_cam", width: int = 480, height: int = 360) -> np.ndarray:
        assert self.model is not None and self.data is not None
        if camera == "closeup_cam":
            if self._cu_renderer is None or self._cu_renderer.width != width or self._cu_renderer.height != height:
                if self._cu_renderer is not None:
                    self._cu_renderer.close()
                self._cu_renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._cu_renderer.update_scene(self.data, camera=camera)
            return self._cu_renderer.render().copy()
        if self._renderer is None or self._renderer.width != width or self._renderer.height != height:
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._cu_renderer is not None:
            self._cu_renderer.close()
            self._cu_renderer = None
