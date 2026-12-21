"""Multi-Grasp Any-Size Marker / Pen / Pencil Auto-Pickup RL Env (Burn The Chat v4, Requirements B & D).

Pure contact-friction MuJoCo physics (ZERO weld constraints, ZERO magnetic attachment!):
  - Automatically selects and executes 3 distinct BrainCo Revo 2 grasps by detected barrel diameter:
      * Class 0 (`power_fist`, 14..22 mm thick/jumbo Expo): full 4-finger wrap + opposed thumb lock -> vertical fist grip!
      * Class 1 (`lateral_pinch`, 10..14 mm slim dry-erase): opposed thumb vs index+middle power pinch + ring support!
      * Class 2 (`precision_tripod`, 6.5..10 mm pen / #2 pencil): ring & pinky pre-tucked clear of tabletop so
        thumb + index + middle distal pads scoop thin 7 mm pencils cleanly off ANY flat desk!
  - Full Free-Base 29-DOF Balance (`fix_pelvis_base=False` driven live by `G1DrawWBCController`):
      * Physically squats & bends down on its own two feet to reach low coffee tables (45 cm) up to high counters (100 cm)!
  - Full Sim2Real Domain Randomization: diameter (6.5..22 mm), length (10..18 cm), mass (6..42 g),
    table height (45..100 cm), XY pose, yaw, table/barrel friction, vision obs noise, arm PD & latency!
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

from ..control.wbc_balance import G1DrawWBCController, WBC_DEFAULT_Q, WBC_JOINT_NAMES
from ..sim.configs import GraspStyle, select_grasp_for_diameter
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
class MultiGraspMarkerSpec:
    barrel_radius: float = 0.0085  # 17 mm Expo default; DR covers 3.25 mm (6.5 mm pencil) -> 11.0 mm (22 mm jumbo Expo)
    length: float = 0.135
    mass: float = 0.018
    barrel_friction: float = 1.45
    rgba: Tuple[float, float, float, float] = (0.95, 0.96, 0.98, 1.0)
    cap_rgba: Tuple[float, float, float, float] = (0.10, 0.25, 0.62, 1.0)
    grasp_style: GraspStyle = "power_fist"

    @property
    def diameter_mm(self) -> float:
        return 2000.0 * float(self.barrel_radius)


@dataclass
class MultiGraspPickupConfig:
    control_dt: float = 0.04  # 25 Hz RL control (50 Hz WBC balance underneath!)
    steps_approach: int = 20
    steps_grasp: int = 28
    steps_lift: int = 28
    steps_place: int = 38
    include_place_phase: bool = True
    fix_pelvis_base: bool = False
    wbc_ckpt_path: Optional[str] = None
    domain_randomize: bool = True
    # Full writing-instrument diameter range: 6.5 mm #2 pencil -> 22.0 mm jumbo Expo!
    radius_range_m: Tuple[float, float] = (0.00325, 0.0110)
    length_range_m: Tuple[float, float] = (0.105, 0.175)
    mass_range_kg: Tuple[float, float] = (0.006, 0.042)
    table_z_range_m: Tuple[float, float] = (0.48, 0.96)
    marker_x_range_m: Tuple[float, float] = (0.25, 0.40)
    marker_y_range_m: Tuple[float, float] = (-0.18, 0.02)
    marker_yaw_range_rad: Tuple[float, float] = (-0.65, 0.65)
    pos_obs_noise_m: float = 0.0045
    yaw_obs_noise_rad: float = 0.085
    rad_obs_noise_m: float = 0.0010
    pd_noise: float = 0.22
    action_delay_max: int = 2
    vel_limit_range: Tuple[float, float] = (0.95, 1.75)
    sensor_noise_scale: float = 1.0
    max_dxyz_m: Tuple[float, float, float] = (0.024, 0.024, 0.024)
    max_dori_rad: float = 0.24
    max_dfinger: float = 0.24


def _attach_multigrasp_revo2_right(g1_root: ET.Element, wrist_body: ET.Element, revo2_dir: Path) -> None:
    """Attach official BrainCo Revo 2 right hand with true anatomical finger/palm colliders (NO saddle cheats!)."""
    hand_xml = revo2_dir / "xml" / "revo2_right_hand.xml"
    mesh_dir = (revo2_dir / "meshes" / "revo2_right_hand").resolve()
    hroot = ET.parse(hand_xml).getroot()

    for g in list(wrist_body.findall("geom")):
        if g.attrib.get("mesh", "").endswith("rubber_hand") or "hand_collision" in g.attrib.get("name", ""):
            wrist_body.remove(g)
    w_inert = wrist_body.find("inertial")
    if w_inert is not None and "mass" in w_inert.attrib:
        old_m = float(w_inert.attrib["mass"])
        if old_m > 0.30:
            w_inert.attrib["mass"] = f"{max(0.18, old_m - 0.34):.4f}"

    g1_default = g1_root.find("default")
    h_default = hroot.find("default")
    assert g1_default is not None
    if h_default is not None:
        existing = {d.attrib.get("class") for d in g1_default.iter("default")}
        for child in list(h_default):
            cls_name = child.attrib.get("class")
            if cls_name and cls_name not in existing:
                cc = copy.deepcopy(child)
                for sub in list(cc.findall("default")):
                    if sub.attrib.get("class") == "visual_hand":
                        sub.attrib["class"] = "visual_hand_right"
                jdef = cc.find("joint")
                if jdef is not None:
                    jdef.attrib["damping"] = "0.18"
                    jdef.attrib["armature"] = "0.003"
                    jdef.attrib["frictionloss"] = "0.015"
                g1_default.append(cc)

    g1_asset = g1_root.find("asset")
    h_asset = hroot.find("asset")
    assert g1_asset is not None
    if h_asset is not None:
        ex_m = {m.attrib.get("name") for m in g1_asset.findall("mesh")}
        for m in h_asset.findall("mesh"):
            if m.attrib.get("name") not in ex_m:
                mc = copy.deepcopy(m)
                mc.attrib["file"] = str((mesh_dir / Path(mc.attrib["file"]).name).resolve()).replace("\\", "/")
                g1_asset.append(mc)
        ex_mat = {m.attrib.get("name") for m in g1_asset.findall("material")}
        for mat in h_asset.findall("material"):
            if mat.attrib.get("name") not in ex_mat:
                g1_asset.append(copy.deepcopy(mat))
    if not any(m.attrib.get("name") == "revo2_body_mat" for m in g1_asset.findall("material")):
        ET.SubElement(g1_asset, "material", name="revo2_body_mat", rgba="0.16 0.17 0.20 1", specular="0.3", shininess="0.3")
    if not any(m.attrib.get("name") == "touch" for m in g1_asset.findall("material")):
        ET.SubElement(g1_asset, "material", name="touch", rgba="0.18 0.56 0.86 1", specular="0.2", shininess="0.2")

    h_wb = hroot.find("worldbody")
    assert h_wb is not None
    base_body = copy.deepcopy(h_wb.find("body[@name='right_base_link']"))
    assert base_body is not None
    base_body.attrib["pos"] = "0.0415 -0.003 0"
    base_body.attrib["quat"] = "0.7071068 0 0.7071068 0"
    if base_body.find("inertial") is None:
        base_body.insert(0, ET.Element("inertial", pos="0 0 0.042", mass="0.32", diaginertia="0.00030 0.00028 0.00022"))

    for parent in list(base_body.iter("body")):
        for geom in list(parent.findall("geom")):
            is_vis = (geom.attrib.get("class") == "visual_hand") or (geom.attrib.get("contype") == "0")
            mname = geom.attrib.get("mesh", "")
            if is_vis:
                if geom.attrib.get("class") == "visual_hand":
                    geom.attrib["class"] = "visual_hand_right"
                geom.attrib["group"] = "2"
                geom.attrib["contype"] = "0"
                geom.attrib["conaffinity"] = "0"
                geom.attrib["density"] = "0"
                geom.attrib["material"] = "touch" if "touch" in mname else ("silver" if "proximal" in mname else "revo2_body_mat")
                geom.attrib.pop("rgba", None)
            else:
                parent.remove(geom)

    # Pure anatomical silicone palm & finger capsule colliders (contype=2, conaffinity=4 -> contacts marker & table ONLY!)
    col_kw = dict(
        group="3", contype="2", conaffinity="4",
        friction="2.2 0.05 0.010", condim="4", solref="0.006 1.0", solimp="0.93 0.98 0.0008",
    )
    ET.SubElement(base_body, "geom", name="right_palm_col", type="box", pos="0.002 0.0 0.048", size="0.011 0.030 0.034", **col_kw)

    for jnt in base_body.iter("joint"):
        if "actuatorfrcrange" in jnt.attrib:
            jnt.attrib["actuatorfrcrange"] = "-9.0 9.0"
        jname = jnt.attrib.get("name", "")
        if "distal_joint" in jname and "thumb" not in jname:
            jnt.attrib["range"] = "0 2.15"
        elif "proximal_joint" in jname and "thumb" not in jname:
            jnt.attrib["range"] = "0 1.65"

    th_p = base_body.find(".//body[@name='right_thumb_proximal_link']")
    if th_p is not None:
        ET.SubElement(th_p, "geom", name="right_th_p_col", type="capsule", fromto="0 0.008 0 0 0.044 0", size="0.0075", **col_kw)
    th_d = base_body.find(".//body[@name='right_thumb_distal_link']")
    if th_d is not None:
        ET.SubElement(th_d, "geom", name="right_th_d_col", type="capsule", fromto="0 0.004 0.001 0 0.029 0.001", size="0.0098", **col_kw)

    f_lens = {"index": (0.030, 0.034), "middle": (0.035, 0.038), "ring": (0.033, 0.037), "pinky": (0.027, 0.031)}
    for fname, (lp, ld) in f_lens.items():
        fp = base_body.find(f".//body[@name='right_{fname}_proximal_link']")
        if fp is not None:
            ET.SubElement(fp, "geom", name=f"right_{fname}_p_col", type="capsule", fromto=_fmt([0, 0, 0.006, 0, 0, lp]), size="0.0072", **col_kw)
        fd = base_body.find(f".//body[@name='right_{fname}_distal_link']")
        if fd is not None:
            r_fd = "0.0094" if fname in ("index", "middle") else "0.0082"
            ET.SubElement(fd, "geom", name=f"right_{fname}_d_col", type="capsule", fromto=_fmt([0.002, 0.0, 0.006, 0.013, 0.0, ld]), size=r_fd, **col_kw)

    for s in list(base_body.iter("site")):
        parent_map = {c: p for p in base_body.iter() for c in p}
        if s in parent_map:
            parent_map[s].remove(s)

    # Pickup pocket reference site:
    # col 0 (+X_pk) = [+0.65, 0, +0.76] = palm-finger jaw bisector pointing straight DOWN at tabletop!
    # col 1 (+Y_pk) = [0, 1, 0] = radial axis aligned ALONG the lying marker/pencil barrel!
    # col 2 (+Z_pk) = [-0.76, 0, +0.65] = thumb-vs-fingers opposition axis ACROSS the marker!
    R_pk = np.array([[0.65, 0.0, -0.76], [0.0, 1.0, 0.0], [0.76, 0.0, 0.65]], dtype=np.float64)
    ET.SubElement(
        base_body, "site", name="right_pickup_site",
        pos="0.044 0.012 0.082", quat=_fmt(mat_to_quat_wxyz(R_pk)),
        size="0.004", rgba="0.1 0.9 0.9 0.0",
    )

    tip_targets = {
        "thumb": ("right_thumb_distal_link", "0.0 0.018 0.0"),
        "index": ("right_index_distal_link", "0.008 0.0 0.024"),
        "middle": ("right_middle_distal_link", "0.008 0.0 0.026"),
        "ring": ("right_ring_distal_link", "0.008 0.0 0.025"),
        "pinky": ("right_pinky_distal_link", "0.008 0.0 0.022"),
    }
    for fname, (bname, spos) in tip_targets.items():
        b = base_body.find(f".//body[@name='{bname}']")
        if b is not None:
            ET.SubElement(b, "site", name=f"r_touch_{fname}", type="sphere", pos=spos, size="0.024", rgba="0.2 0.7 1.0 0.0")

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


def build_multigrasp_pickup_xml(
    g1_xml_path: Path,
    marker: MultiGraspMarkerSpec,
    table_z: float,
    table_friction: float = 0.55,
    marker_init_xyz: Tuple[float, float, float] = (0.31, -0.07, 0.76),
    marker_init_yaw: float = 0.0,
    place_target_xy: Tuple[float, float] = (0.34, -0.14),
    fix_pelvis_base: bool = False,
) -> str:
    """Build pure-physics MuJoCo scene: free-base (or fixed) G1 + Revo 2 right hand + solid table + free marker/pen/pencil."""
    tree = ET.parse(g1_xml_path)
    root = tree.getroot()
    root.attrib["model"] = "g1_revo2_multigrasp_pickup"

    compiler = root.find("compiler")
    assert compiler is not None
    mesh_dir = (g1_xml_path.parent / compiler.attrib.get("meshdir", "assets")).resolve()
    compiler.attrib["meshdir"] = str(mesh_dir).replace("\\", "/")

    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib["timestep"] = "0.002"
    option.attrib["iterations"] = "40"
    option.attrib["noslip_iterations"] = "4"
    option.attrib["impratio"] = "5"
    option.attrib["cone"] = "elliptic" if not fix_pelvis_base else "pyramidal"
    option.attrib["jacobian"] = "dense"

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.68 0.68 0.70", ambient="0.34 0.34 0.37", specular="0.15 0.15 0.15")
    ET.SubElement(visual, "rgba", haze="0.12 0.18 0.26 1")
    ET.SubElement(visual, "global", offwidth="960", offheight="720")

    asset = root.find("asset")
    worldbody = root.find("worldbody")
    actuator = root.find("actuator")
    if actuator is None:
        actuator = ET.SubElement(root, "actuator")
    sensor = root.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(root, "sensor")
    assert asset is not None and worldbody is not None

    ET.SubElement(asset, "texture", name="skybox", type="skybox", builtin="gradient", rgb1="0.88 0.91 0.96", rgb2="0.72 0.78 0.86", width="512", height="3072")
    ET.SubElement(asset, "texture", name="groundplane", type="2d", builtin="checker", mark="edge", rgb1="0.86 0.88 0.90", rgb2="0.80 0.82 0.85", markrgb="0.70 0.72 0.75", width="300", height="300")
    ET.SubElement(asset, "material", name="groundplane", texture="groundplane", texuniform="true", texrepeat="5 5", reflectance="0.06")
    ET.SubElement(worldbody, "geom", name="floor", size="0 0 0.05", type="plane", material="groundplane", contype="1", conaffinity="1", friction="0.95 0.005 0.0001")
    ET.SubElement(worldbody, "light", pos="-1.0 -1.2 2.4", dir="0.5 0.5 -1.0", diffuse="0.65 0.65 0.65", castshadow="false")

    pelvis = worldbody.find(".//body[@name='pelvis']")
    assert pelvis is not None
    foot_bodies = {"left_ankle_roll_link", "right_ankle_roll_link"}
    for b in pelvis.iter("body"):
        is_foot = b.attrib.get("name", "") in foot_bodies
        for g in b.findall("geom"):
            cls = g.attrib.get("class", "")
            if cls == "foot_capsule" or (is_foot and cls == "collision"):
                if not fix_pelvis_base:
                    g.attrib["contype"] = "1"
                    g.attrib["conaffinity"] = "1"
                    g.attrib["friction"] = "0.95 0.005 0.0001"
                else:
                    g.attrib["contype"] = "0"
                    g.attrib["conaffinity"] = "0"
            elif cls == "collision":
                g.attrib["contype"] = "0"
                g.attrib["conaffinity"] = "0"
    for g in pelvis.findall("geom"):
        if g.attrib.get("class") == "collision":
            g.attrib["contype"] = "0"
            g.attrib["conaffinity"] = "0"

    # Populate exact mjlab10hz_draw_w50 actuators & armatures
    _w = 10.0 * 2.0 * np.pi
    def _ref(r, g):
        return r[0] * (g[1] * g[2]) ** 2 + r[1] * g[2] ** 2 + r[2]
    _am = {
        "5020": _ref((0.139e-4, 0.017e-4, 0.169e-4), (1, 1 + 46 / 18, 1 + 56 / 16)),
        "7520_14": _ref((0.489e-4, 0.098e-4, 0.533e-4), (1, 4.5, 1 + 48 / 22)),
        "7520_22": _ref((0.489e-4, 0.109e-4, 0.738e-4), (1, 4.5, 5)),
        "4010": _ref((0.068e-4, 0.0, 0.0), (1, 5, 5)),
    }
    def _mp(jn: str):
        if any(k in jn for k in ("waist_pitch", "waist_roll", "ankle_pitch", "ankle_roll")):
            arm, tau = 2.0 * _am["5020"], 50.0
        elif any(k in jn for k in ("wrist_pitch", "wrist_yaw")):
            arm, tau = _am["4010"], 5.0
        elif any(k in jn for k in ("elbow", "shoulder", "wrist_roll")):
            arm, tau = _am["5020"], 25.0
        elif any(k in jn for k in ("hip_pitch", "hip_yaw", "waist_yaw")):
            arm, tau = _am["7520_14"], 88.0
        else:
            arm, tau = _am["7520_22"], 139.0
        kp, kd = arm * (_w ** 2), 4.0 * arm * _w
        if "waist_pitch" in jn or "waist_roll" in jn:
            kp, kd = 50.0, 3.0
        elif "shoulder" in jn or "elbow" in jn:
            kp, kd = 50.0, 1.5
        elif "wrist_roll" in jn:
            kp, kd = 40.0, 1.5
        elif "wrist_pitch" in jn or "wrist_yaw" in jn:
            kp, kd = 20.0, 1.0
        return arm, tau, kp, kd

    if fix_pelvis_base:
        fj = pelvis.find("freejoint")
        if fj is not None:
            pelvis.remove(fj)
        ET.SubElement(pelvis, "joint", name="pelvis_z_wbc", type="slide", axis="0 0 1", range="-0.30 0.12", damping="140")
        ET.SubElement(actuator, "position", name="pelvis_z_wbc", joint="pelvis_z_wbc", kp="18000", kv="900", ctrlrange="-0.28 0.10")

    ex_acts = {a.attrib.get("joint", ""): a for a in actuator.findall("position")}
    for jnt in pelvis.iter("joint"):
        jn = jnt.attrib.get("name", "")
        if not jn or jn.startswith("pelvis_") or jnt.attrib.get("type") == "free":
            continue
        arm, tau, kp, kd = _mp(jn)
        if not fix_pelvis_base:
            jnt.attrib["armature"] = f"{arm:.6f}"
        act = ex_acts.get(jn)
        if act is None:
            act = ET.SubElement(actuator, "position", name=jn, joint=jn)
            ex_acts[jn] = act
        act.attrib.pop("dampratio", None)
        act.attrib["kp"] = f"{kp:.4f}"
        act.attrib["kv"] = f"{kd:.4f}"
        act.attrib["forcerange"] = f"{-tau:.2f} {tau:.2f}"

    right_wrist = worldbody.find(".//body[@name='right_wrist_yaw_link']")
    assert right_wrist is not None
    _attach_multigrasp_revo2_right(root, right_wrist, default_revo2_dir(g1_xml_path))

    # Solid table (contype=4, conaffinity=6 -> collides with fingers (2) & marker (4), NEVER clips G1 feet (1)!)
    tbl_t = 0.018
    ET.SubElement(
        worldbody, "geom", name="table_top_geom", type="box",
        pos=_fmt([0.44, -0.05, table_z - tbl_t]), size="0.26 0.42 0.018",
        rgba="0.86 0.88 0.90 1", contype="4", conaffinity="6",
        friction=f"{table_friction:.3f} 0.008 0.0015", condim="4", solref="0.018 1.25", solimp="0.90 0.96 0.002",
    )
    ET.SubElement(
        worldbody, "geom", name="place_zone_vis", type="box",
        pos=_fmt([place_target_xy[0], place_target_xy[1], table_z + 0.0004]), size="0.030 0.075 0.0004",
        rgba="0.18 0.78 0.42 0.55", contype="0", conaffinity="0",
    )
    for lx in (0.24, 0.64):
        for ly in (-0.38, 0.28):
            ET.SubElement(
                worldbody, "geom", name=f"tleg_{lx:.2f}_{ly:.2f}", type="cylinder",
                fromto=_fmt([lx, ly, 0.0, lx, ly, max(0.02, table_z - 2 * tbl_t)]),
                size="0.016", rgba="0.22 0.24 0.28 1", contype="0", conaffinity="0",
            )

    # Free-body marker / pen / #2 pencil lying flat on tabletop
    r = float(marker.barrel_radius)
    half_l = 0.5 * float(marker.length) - r
    cy, sy = float(np.cos(marker_init_yaw)), float(np.sin(marker_init_yaw))
    R_mk = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    mb = ET.SubElement(worldbody, "body", name="free_marker", pos=_fmt(marker_init_xyz), quat=_fmt(mat_to_quat_wxyz(R_mk)))
    ET.SubElement(mb, "freejoint", name="marker_free")
    I_ax = max(0.5 * marker.mass * r * r, 8e-7)
    I_tr = max((1.0 / 12.0) * marker.mass * (marker.length ** 2), 1.5e-5)
    ET.SubElement(mb, "inertial", pos="0 0 0", mass=f"{marker.mass:.5f}", diaginertia=f"{I_tr:.7f} {I_ax:.7f} {I_tr:.7f}")
    ET.SubElement(
        mb, "geom", name="marker_barrel_col", type="capsule",
        fromto=_fmt([0.0, -half_l, 0.0, 0.0, half_l, 0.0]),
        size=f"{r:.5f}", rgba=_fmt(marker.rgba),
        contype="4", conaffinity="6", friction=f"{marker.barrel_friction:.3f} 0.035 0.008", condim="4",
        solref="0.007 1.0", solimp="0.93 0.98 0.0008",
    )
    ET.SubElement(
        mb, "geom", name="marker_collar_vis", type="capsule",
        fromto=_fmt([0.0, -half_l - 0.002, 0.0, 0.0, -half_l + 0.016, 0.0]),
        size=f"{r * 1.02:.5f}", rgba=_fmt(marker.cap_rgba), contype="0", conaffinity="0",
    )
    ET.SubElement(
        mb, "geom", name="marker_nib_vis", type="capsule",
        fromto=_fmt([0.0, -half_l - 0.010, 0.0, 0.0, -half_l - 0.001, 0.0]),
        size=f"{max(r * 0.48, 0.0020):.5f}", rgba="0.08 0.12 0.25 1", contype="0", conaffinity="0",
    )
    ET.SubElement(mb, "site", name="marker_center", pos="0 0 0", size="0.003", rgba="1 0.8 0 0")
    ET.SubElement(mb, "site", name="marker_nib", pos=_fmt([0.0, -half_l - 0.010, 0.0]), size="0.003", rgba="0.1 0.9 0.3 0")

    obs_eye = [-0.36, -0.84, table_z + 0.36]
    obs_tgt = [0.28, -0.06, table_z + 0.02]
    ET.SubElement(worldbody, "camera", name="observer_cam", pos=_fmt(obs_eye), xyaxes=_lookat_xyaxes(obs_eye, obs_tgt), fovy="46")
    cu_eye = [0.16, -0.42, table_z + 0.13]
    cu_tgt = [marker_init_xyz[0], marker_init_xyz[1], table_z + 0.03]
    ET.SubElement(worldbody, "camera", name="closeup_cam", pos=_fmt(cu_eye), xyaxes=_lookat_xyaxes(cu_eye, cu_tgt), fovy="38")

    for fname in ("thumb", "index", "middle", "ring", "pinky"):
        ET.SubElement(sensor, "touch", name=f"r_touch_{fname}", site=f"r_touch_{fname}")

    kf = root.find("keyframe")
    if kf is not None:
        root.remove(kf)
    return ET.tostring(root, encoding="unicode")


class G1MultiGraspPickupEnv:
    """Any-size marker/pen/#2-pencil multi-grasp pickup RL env with true free-base 29-DOF squatting balance!"""

    ACT_DIM = 10  # [d_across, d_along, dz, droll, dpitch, dyaw, dq_th_fl, dq_th_opp, dq_idx_mid, dq_rng_pnk]

    def __init__(
        self,
        cfg: Optional[MultiGraspPickupConfig] = None,
        seed: int = 42,
        wbc_controller: Optional[G1DrawWBCController] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else MultiGraspPickupConfig()
        self.rng = np.random.default_rng(seed)
        self.g1_xml_path = default_g1_xml_path()
        self.wbc_controller = wbc_controller
        if not self.cfg.fix_pelvis_base and self.wbc_controller is None:
            ckpt = Path(self.cfg.wbc_ckpt_path) if self.cfg.wbc_ckpt_path else None
            self.wbc_controller = G1DrawWBCController(ckpt_path=ckpt, device="cpu")

        self.model: Optional[mujoco.MjModel] = None
        self.data: Optional[mujoco.MjData] = None
        self.ik_data: Optional[mujoco.MjData] = None
        self._renderer: Optional[mujoco.Renderer] = None
        self._cu_renderer: Optional[mujoco.Renderer] = None

        self.marker = MultiGraspMarkerSpec()
        self.table_z = 0.74
        self.marker_init_xy = np.array([0.32, -0.07], dtype=np.float64)
        self.marker_init_yaw = 0.0
        self.place_target_xy = np.array([0.34, -0.14], dtype=np.float64)
        self.obs_marker_xyz = np.zeros(3, dtype=np.float64)
        self.obs_marker_yaw = 0.0
        self.obs_marker_r = 0.0085
        self.grasp_style: GraspStyle = "power_fist"

        self._wbc_q_upper_ref = WBC_DEFAULT_Q[12:29].copy()
        self._wbc_pelvis_z_tgt = 0.74
        self._wbc_torso_pitch_tgt = 0.08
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
        return c.steps_approach + c.steps_grasp + c.steps_lift + (c.steps_place if c.include_place_phase else 0)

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

        self.pelvis_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.pickup_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_pickup_site")
        self.marker_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "marker_center")
        self.marker_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "marker_barrel_col")
        self.table_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top_geom")
        self.marker_qadr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "marker_free")])
        self.marker_dadr = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "marker_free")])
        pz_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_z_wbc")
        pz_aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "pelvis_z_wbc")
        self.pelvis_z_qadr = int(m.jnt_qposadr[pz_jid]) if pz_jid >= 0 else -1
        self.pelvis_z_aid = int(pz_aid) if pz_aid >= 0 else -1

        self.thumb_geoms = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in ("right_th_p_col", "right_th_d_col")}
        self.finger_geoms = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"right_{fn}_{seg}_col")
            for fn in ("index", "middle", "ring", "pinky")
            for seg in ("p", "d")
        }
        self.palm_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "right_palm_col")
        self.all_hand_geoms = self.thumb_geoms | self.finger_geoms | {self.palm_geom}
        self.touch_adr = [int(m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, f"r_touch_{fn}")]) for fn in ("thumb", "index", "middle", "ring", "pinky")]
        self.gyro_adr = -1
        for sname in ("imu_ang_vel", "imu-pelvis-angular-velocity"):
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, sname)
            if sid >= 0:
                self.gyro_adr = int(m.sensor_adr[sid])
                break

    def _apply_wbc(self) -> None:
        if self.cfg.fix_pelvis_base or self.wbc_controller is None:
            return
        assert self.data is not None
        quat = self.data.xquat[self.pelvis_body].copy()
        angvel = self.data.sensordata[self.gyro_adr : self.gyro_adr + 3].copy() if self.gyro_adr >= 0 else self.data.qvel[3:6].copy()
        q29 = np.array([self.data.qpos[self.jnt_qadr[j]] for j in WBC_JOINT_NAMES], dtype=np.float64)
        dq29 = np.array([self.data.qvel[self.jnt_dadr[j]] for j in WBC_JOINT_NAMES], dtype=np.float64)
        tgt29 = self.wbc_controller.step(
            pelvis_quat_wxyz=quat,
            pelvis_angvel_body=angvel,
            q_29=q29,
            dq_29=dq29,
            q_upper_ref_17=self._wbc_q_upper_ref,
            pelvis_z_tgt=self._wbc_pelvis_z_tgt,
            torso_pitch_tgt=self._wbc_torso_pitch_tgt,
            stance_lock=1.0,
        )
        for j_i in range(15):
            jn = WBC_JOINT_NAMES[j_i]
            self.data.ctrl[self.act_id[jn]] = float(tgt29[j_i])

    def _is_fallen(self) -> bool:
        if self.cfg.fix_pelvis_base:
            return False
        assert self.data is not None
        pos = self.data.xpos[self.pelvis_body]
        q = self.data.xquat[self.pelvis_body]
        up_z = 1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2])
        return bool(pos[2] < 0.34 or up_z < 0.50)

    def reset(
        self,
        seed: Optional[int] = None,
        marker: Optional[MultiGraspMarkerSpec] = None,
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
            # Stratified equal sampling across all 3 tool size classes:
            #   1/3 thin pen / #2 pencil (6.5..10 mm -> precision_tripod!)
            #   1/3 slim dry-erase (10..14 mm -> lateral_pinch!)
            #   1/3 thick/jumbo Expo (14..22 mm -> power_fist!)
            cls = int(self.rng.integers(0, 3))
            if cls == 0:
                r = float(self.rng.uniform(0.00325, 0.00495))
                body_col = (0.94, 0.78, 0.22, 1.0)  # classic #2 yellow pencil / thin pen!
                cap_col = (0.88, 0.48, 0.54, 1.0)
            elif cls == 1:
                r = float(self.rng.uniform(0.0050, 0.00695))
                body_col = (0.94, 0.95, 0.97, 1.0)
                cap_col = (0.12, 0.54, 0.34, 1.0)  # slim green dry-erase!
            else:
                r = float(self.rng.uniform(0.0070, 0.0110))
                body_col = (0.96, 0.97, 0.99, 1.0)
                cap_col = (0.10, 0.24, 0.68, 1.0)  # thick blue Expo!
            gs = select_grasp_for_diameter(r * 2000.0)
            self.marker = MultiGraspMarkerSpec(
                barrel_radius=r,
                length=float(self.rng.uniform(*c.length_range_m)),
                mass=float(self.rng.uniform(*c.mass_range_kg)),
                barrel_friction=float(self.rng.uniform(0.95, 1.95)),
                rgba=body_col,
                cap_rgba=cap_col,
                grasp_style=gs,
            )
        else:
            self.marker = MultiGraspMarkerSpec()

        self.table_z = float(table_z) if table_z is not None else (
            float(self.rng.uniform(*c.table_z_range_m)) if c.domain_randomize else 0.74
        )
        mx, my = marker_xy if marker_xy is not None else (
            (float(self.rng.uniform(*c.marker_x_range_m)), float(self.rng.uniform(*c.marker_y_range_m)))
            if c.domain_randomize
            else (0.31, -0.07)
        )
        self.marker_init_xy = np.array([mx, my], dtype=np.float64)
        self.marker_init_yaw = float(marker_yaw) if marker_yaw is not None else (
            float(self.rng.uniform(*c.marker_yaw_range_rad)) if c.domain_randomize else 0.0
        )
        if place_xy is not None:
            self.place_target_xy = np.array(place_xy, dtype=np.float64)
        elif c.domain_randomize:
            px = float(np.clip(mx + self.rng.uniform(-0.04, 0.04), 0.25, 0.39))
            py = float(np.clip(my + self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.04, 0.07), -0.19, 0.02))
            self.place_target_xy = np.array([px, py], dtype=np.float64)
        else:
            self.place_target_xy = np.array([0.33, -0.14], dtype=np.float64)

        tbl_fric = float(self.rng.uniform(0.28, 0.88)) if c.domain_randomize else 0.55
        mk_xyz = (mx, my, self.table_z + self.marker.barrel_radius + 0.0005)
        xml_str = build_multigrasp_pickup_xml(
            self.g1_xml_path,
            marker=self.marker,
            table_z=self.table_z,
            table_friction=tbl_fric,
            marker_init_xyz=mk_xyz,
            marker_init_yaw=self.marker_init_yaw,
            place_target_xy=(float(self.place_target_xy[0]), float(self.place_target_xy[1])),
            fix_pelvis_base=c.fix_pelvis_base,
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

        if c.domain_randomize:
            pd_sc = float(self.rng.uniform(1.0 - c.pd_noise, 1.0 + c.pd_noise))
            for jn in RIGHT_ARM_JOINTS:
                aid = self.act_id[jn]
                j_sc = pd_sc * float(self.rng.uniform(0.88, 1.12))
                self.model.actuator_gainprm[aid, 0] *= j_sc
                self.model.actuator_biasprm[aid, 1] *= j_sc
            self._action_delay = int(self.rng.integers(0, c.action_delay_max + 1))
            self._vel_limit = float(self.rng.uniform(*c.vel_limit_range))
            self.obs_marker_xyz = np.array(mk_xyz) + self.rng.uniform(-c.pos_obs_noise_m, c.pos_obs_noise_m, size=3)
            self.obs_marker_yaw = self.marker_init_yaw + float(self.rng.uniform(-c.yaw_obs_noise_rad, c.yaw_obs_noise_rad))
            self.obs_marker_r = float(np.clip(self.marker.barrel_radius + self.rng.uniform(-c.rad_obs_noise_m, c.rad_obs_noise_m), 0.003, 0.012))
        else:
            self._action_delay = 0
            self._vel_limit = 1.4
            self.obs_marker_xyz = np.array(mk_xyz, dtype=np.float64)
            self.obs_marker_yaw = self.marker_init_yaw
            self.obs_marker_r = self.marker.barrel_radius

        # Automatically select grasp style from noisy vision diameter observation (100% real-robot realistic!)
        self.grasp_style = select_grasp_for_diameter(self.obs_marker_r * 2000.0)

        # Compute optimal knee-first squat stance for ANY table height (48 cm coffee table -> 96 cm counter!)
        self._wbc_pelvis_z_tgt = float(np.clip(self.table_z - 0.08, 0.48, 0.76))
        self._wbc_torso_pitch_tgt = float(np.clip(0.04 + 0.50 * max(0.0, 0.64 - self.table_z), 0.02, 0.26))

        if not c.fix_pelvis_base and self.wbc_controller is not None:
            # Pre-compensate rearward knee-squat hip shift (keep knees clear of table front edge at low table_z!)
            sq_back = float(np.clip((0.74 - self._wbc_pelvis_z_tgt) * 0.36, 0.0, 0.09))
            x_sp = float(mx - (0.34 - sq_back))
            y_sp = float(my + 0.07)
            self.data.qpos[0:3] = np.array([x_sp, y_sp, 0.755], dtype=np.float64)
            self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            for jn, qv in zip(WBC_JOINT_NAMES, WBC_DEFAULT_Q):
                self.data.qpos[self.jnt_qadr[jn]] = float(qv)
                self.data.ctrl[self.act_id[jn]] = float(qv)
            self._wbc_q_upper_ref[:] = WBC_DEFAULT_Q[12:29]
            self._wbc_q_upper_ref[3:10] = np.array([-0.15, 0.28, 0.0, 0.95, 0.0, 0.0, 0.0])
            # Start right arm HIGH & CLEAR above tabletop (NEVER trapped underneath table_top_geom!)
            r_high = np.array([-1.28, -0.22, 0.05, 0.62, -1.25, 0.12, 0.0], dtype=np.float64)
            self._wbc_q_upper_ref[10:17] = r_high
            for jn, val in zip(LEFT_ARM_JOINTS, self._wbc_q_upper_ref[3:10]):
                self.data.qpos[self.jnt_qadr[jn]] = float(val)
                self.data.ctrl[self.act_id[jn]] = float(val)
            for jn, val in zip(RIGHT_ARM_JOINTS, r_high):
                self.data.qpos[self.jnt_qadr[jn]] = float(val)
                self.data.ctrl[self.act_id[jn]] = float(val)
            self.wbc_controller.reset(pelvis_z_init=0.75, torso_pitch_init=0.0)
        else:
            pelvis_dz = float(np.clip(self.table_z - 0.76, -0.26, 0.10))
            if self.pelvis_z_qadr >= 0:
                self.data.qpos[self.pelvis_z_qadr] = pelvis_dz
                self.data.ctrl[self.pelvis_z_aid] = pelvis_dz
            init_q = {
                "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.06,
                "left_shoulder_pitch_joint": 0.10, "left_shoulder_roll_joint": 0.25, "left_elbow_joint": 0.70,
                "right_shoulder_pitch_joint": -1.25, "right_shoulder_roll_joint": -0.20, "right_shoulder_yaw_joint": 0.05,
                "right_elbow_joint": 0.60, "right_wrist_roll_joint": -1.25, "right_wrist_pitch_joint": 0.12, "right_wrist_yaw_joint": 0.0,
            }
            for jn, v in init_q.items():
                self.data.qpos[self.jnt_qadr[jn]] = v
                self.data.ctrl[self.act_id[jn]] = v

        self._q_r_cmd_state = np.array([self.data.qpos[self.jnt_qadr[j]] for j in RIGHT_ARM_JOINTS], dtype=np.float64)

        # Pre-shape Revo 2 hand cleanly for the selected grasp class!
        q_pre = self._pre_grasp_hand_q()
        self._set_revo2_right(q_pre)
        for jn in RIGHT_REVO2_JOINTS:
            self.data.qpos[self.jnt_qadr[jn]] = self.data.ctrl[self.act_id[jn]]
        mujoco.mj_forward(self.model, self.data)

        # Settle knee-first squat cleanly FIRST (35 ticks with arm raised), then glide calmly to hover above marker!
        p_hover = np.array([self.obs_marker_xyz[0], self.obs_marker_xyz[1], self.table_z + 0.115], dtype=np.float64)
        R_hover = self._desired_palm_rot(self.obs_marker_yaw, palm_down_blend=1.0)
        if not c.fix_pelvis_base and self.wbc_controller is not None:
            for _ in range(38):
                self._apply_wbc()
                for _ in range(10):
                    mujoco.mj_step(self.model, self.data)
            self._q_r_cmd_state = np.array([self.data.qpos[self.jnt_qadr[j]] for j in RIGHT_ARM_JOINTS], dtype=np.float64)
            for _ in range(28):
                q_r = self._solve_right_ik(p_hover, R_hover, n_iters=6, dt=0.02, vel_lim=2.0)
                self._apply_arm_targets(q_r)
                self._apply_wbc()
                for _ in range(10):
                    mujoco.mj_step(self.model, self.data)
        else:
            q_init_r = self._solve_right_ik(p_hover, R_hover, n_iters=22, dt=0.25, vel_lim=20.0)
            for jn, v in zip(RIGHT_ARM_JOINTS, q_init_r):
                self.data.qpos[self.jnt_qadr[jn]] = v
                self.data.ctrl[self.act_id[jn]] = v
            mujoco.mj_forward(self.model, self.data)
            self._apply_arm_targets(q_init_r)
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
            "diameter_mm": self.marker.diameter_mm,
            "grasp_style": self.grasp_style,
            "table_z": self.table_z,
            "marker_yaw_deg": float(np.rad2deg(self.marker_init_yaw)),
        }
        return self._get_obs(), info

    def _pre_grasp_hand_q(self) -> np.ndarray:
        """Distinct pre-grasp hand posture per grasp class (CRITICAL: tucks ring/pinky for thin pencils!)."""
        if self.grasp_style == "power_fist":
            # Wide 4-finger open jaw for thick/jumbo Expo (14..22 mm)
            return np.array([0.16, 0.88, 0.24, 0.24, 0.24, 0.24], dtype=np.float64)
        if self.grasp_style == "lateral_pinch":
            # Pre-shaped thumb + index/middle jaw, pinky semi-tucked for 10..14 mm slim marker
            return np.array([0.22, 0.92, 0.28, 0.28, 0.45, 0.72], dtype=np.float64)
        # precision_tripod (6.5..10 mm pen / #2 pencil): ring & pinky TUCKED CLEAR of tabletop!
        return np.array([0.28, 0.96, 0.30, 0.32, 0.88, 0.94], dtype=np.float64)

    def _close_grasp_hand_q(self) -> np.ndarray:
        """Distinct closed grasp posture per grasp class & detected diameter.

        NOTE on official BrainCo Revo 2 kinematics: index/middle tips meet the opposed thumb pad
        at q_fg in [0.50..0.64] (curl > 0.80 folds fingertips past thumb into palm!).
        """
        d = self.obs_marker_r * 2000.0
        if self.grasp_style == "power_fist":
            t = float(np.clip((21.5 - d) / 7.5, 0.0, 1.0))
            f = 0.62 + 0.10 * t
            return np.array([0.84 + 0.08 * t, 0.92 + 0.06 * t, f, f + 0.02, f + 0.03, f + 0.03], dtype=np.float64)
        if self.grasp_style == "lateral_pinch":
            t = float(np.clip((14.0 - d) / 4.0, 0.0, 1.0))
            return np.array([0.86 + 0.06 * t, 0.95 + 0.04 * t, 0.60 + 0.06 * t, 0.62 + 0.06 * t, 0.72, 0.78], dtype=np.float64)
        # precision_tripod: thumb(0.86..0.92) meets index/middle(0.54..0.60) at -2..-12mm pad overlap! Ring/pinky tucked!
        t = float(np.clip((10.0 - d) / 3.5, 0.0, 1.0))
        return np.array([0.86 + 0.06 * t, 0.96, 0.54 + 0.06 * t, 0.56 + 0.06 * t, 0.92, 0.96], dtype=np.float64)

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
        cy, sy = float(np.cos(marker_yaw)), float(np.sin(marker_yaw))
        x_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        y_down = np.array([-sy, cy, 0.0], dtype=np.float64)

        # Target lifted writing orientation depends on grasp style:
        #   - power_fist: vertical fist (thumb +Y straight UP!)
        #   - precision_tripod / lateral_pinch: angled 42 deg writing posture!
        if self.grasp_style == "power_fist":
            y_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            x_up = np.array([0.72, 0.69, 0.0], dtype=np.float64)
        else:
            y_up = np.array([-0.25, 0.35, 0.90], dtype=np.float64)
            x_up = np.array([0.68, 0.52, -0.52], dtype=np.float64)
        x_up /= np.linalg.norm(x_up)
        y_up /= np.linalg.norm(y_up)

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
        assert self.model is not None and self.data is not None and self.ik_data is not None
        self.ik_data.qpos[:] = self.data.qpos[:]
        self.ik_data.qvel[:] = 0.0
        q_start = np.array([self.data.qpos[self.jnt_qadr[j]] for j in RIGHT_ARM_JOINTS], dtype=np.float64)
        q_cur = q_start.copy()

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        lam, ori_w = 0.016, 0.14

        for _ in range(n_iters):
            mujoco.mj_kinematics(self.model, self.ik_data)
            mujoco.mj_comPos(self.model, self.ik_data)
            p_cur = self.ik_data.site_xpos[self.pickup_site]
            R_cur = self.ik_data.site_xmat[self.pickup_site].reshape(3, 3)

            e_pos = p_target - p_cur
            en = float(np.linalg.norm(e_pos))
            if en > 0.08:
                e_pos = e_pos * (0.08 / en)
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
        q_prev = getattr(self, "_q_r_cmd_state", q_start)
        q_slew = q_prev + np.clip(q_cur - q_prev, -max_dq, max_dq)
        q_out = np.clip(q_slew, q_start - 0.16, q_start + 0.16)
        q_out = np.clip(q_out, self.r_lo + 0.02, self.r_hi - 0.02)
        self._q_r_cmd_state = q_out.copy()
        return q_out

    def _apply_arm_targets(self, q_r: np.ndarray) -> None:
        assert self.model is not None and self.data is not None
        for idx, (jn, v) in enumerate(zip(RIGHT_ARM_JOINTS, q_r)):
            aid = self.act_id[jn]
            lo, hi = self.jnt_rng[jn]
            kp = float(self.model.actuator_gainprm[aid, 0])
            q_cmd = float(v) + (float(self.data.qfrc_bias[self.jnt_dadr[jn]]) / kp if kp > 1.0 else 0.0)
            qc = float(np.clip(q_cmd, lo, hi))
            self.data.ctrl[aid] = qc
            self._wbc_q_upper_ref[10 + idx] = qc

    def _phase_reference(self, step_i: int) -> Tuple[np.ndarray, float, np.ndarray]:
        phase, frac = self._phase_and_frac(step_i)
        s = frac * frac * (3.0 - 2.0 * frac)
        mx, my = float(self.obs_marker_xyz[0]), float(self.obs_marker_xyz[1])
        r_est = self.obs_marker_r
        q_pre = self._pre_grasp_hand_q()
        q_cls = self._close_grasp_hand_q()

        # Grasp-style-specific pocket height & centering across 6.5 mm #2 pencil -> 22 mm jumbo Expo!
        # Measured fingertip midpoint sits at x_bias ~ +0.008 m, z_grasp ~ table_z + r_est + [0.006..0.001]!
        if self.grasp_style == "power_fist":
            z_grasp = self.table_z + r_est + 0.008
            x_bias = 0.004
        elif self.grasp_style == "lateral_pinch":
            z_grasp = self.table_z + r_est + 0.004
            x_bias = 0.006
        else:
            # Precision tripod: fingertips scoop cleanly around 6.5..10 mm pencil shaft!
            z_grasp = self.table_z + r_est + 0.008
            x_bias = 0.006

        cy, sy = float(np.cos(self.obs_marker_yaw)), float(np.sin(self.obs_marker_yaw))
        mx_c = mx + cy * x_bias
        my_c = my + sy * x_bias

        if phase == 0:
            z_ref = (self.table_z + 0.115) * (1.0 - s) + (z_grasp + 0.024) * s
            return np.array([mx_c, my_c, z_ref], dtype=np.float64), 1.0, q_pre
        elif phase == 1:
            a_dn = min(1.0, frac / 0.35)
            z_ref = (z_grasp + 0.024) * (1.0 - a_dn) + z_grasp * a_dn
            a_c = float(np.clip((frac - 0.30) / 0.45, 0.0, 1.0))
            return np.array([mx_c, my_c, z_ref], dtype=np.float64), 1.0, (1.0 - a_c) * q_pre + a_c * q_cls
        elif phase == 2:
            z_ref = z_grasp * (1.0 - s) + (self.table_z + 0.135) * s
            rot_blend = 1.0 - 0.78 * float(np.clip((frac - 0.35) / 0.65, 0.0, 1.0))
            return np.array([mx_c, my_c, z_ref], dtype=np.float64), rot_blend, q_cls
        else:
            px = float(self.place_target_xy[0]) + cy * x_bias
            py = float(self.place_target_xy[1]) + sy * x_bias
            if frac < 0.30:
                a = frac / 0.30
                a_s = a * a * (3.0 - 2.0 * a)
                return np.array([mx_c * (1 - a_s) + px * a_s, my_c * (1 - a_s) + py * a_s, self.table_z + 0.135]), 0.22 + 0.78 * a_s, q_cls
            elif frac < 0.58:
                a = (frac - 0.30) / 0.28
                a_s = a * a * (3.0 - 2.0 * a)
                return np.array([px, py, (self.table_z + 0.135) * (1 - a_s) + (z_grasp + 0.006) * a_s]), 1.0, q_cls
            elif frac < 0.66:
                return np.array([px, py, z_grasp + 0.006]), 1.0, q_cls
            elif frac < 0.82:
                a = (frac - 0.66) / 0.16
                return np.array([px, py, z_grasp + 0.009]), 1.0, (1.0 - a) * q_cls + a * q_pre
            else:
                a = (frac - 0.82) / 0.18
                return np.array([px, py, (z_grasp + 0.009) * (1 - a) + (self.table_z + 0.120) * a]), 1.0, q_pre

    def _measure_contacts(self) -> Tuple[float, float, float, float]:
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
        wrench = np.clip(np.array([(f_th + f_fg + f_pl) / 10.0, f_tbl / 10.0, float(f_th > 0.3 and f_fg > 0.3)]), 0.0, 3.0)
        ph_oh = np.zeros(4, dtype=np.float64)
        ph_oh[phase] = 1.0
        gs_oh = np.array([
            1.0 if self.grasp_style == "power_fist" else 0.0,
            1.0 if self.grasp_style == "lateral_pinch" else 0.0,
            1.0 if self.grasp_style == "precision_tripod" else 0.0,
        ], dtype=np.float64)
        r_norm = (self.obs_marker_r - 0.0070) / 0.0035
        return np.concatenate([
            np.clip(rel_mk * 8.0, -3.0, 3.0),
            np.clip(rel_ref * 12.0, -3.0, 3.0),
            np.clip(ori_err * 2.0, -3.0, 3.0),
            hq,
            ht,
            q_arm,
            np.clip(dq_arm, -3.0, 3.0),
            wrench,
            ph_oh,
            gs_oh,
            [frac, r_norm, (self.table_z - 0.72) / 0.25],
            self._prev_action,
        ]).astype(np.float32)

    def step(
        self,
        action: np.ndarray,
        on_frame: Optional[Callable[["G1MultiGraspPickupEnv"], None]] = None,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.model is not None and self.data is not None
        raw_act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self._action_delay > 0:
            self._act_queue.append(raw_act)
            act_del = self._act_queue.popleft()
        else:
            act_del = raw_act
        self._act_smooth = 0.48 * act_del + 0.52 * self._act_smooth
        act = self._act_smooth

        phase, frac = self._phase_and_frac(self._step_i)
        p_ref, rot_blend, qh_ref = self._phase_reference(self._step_i)

        cy, sy = float(np.cos(self.obs_marker_yaw)), float(np.sin(self.obs_marker_yaw))
        Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        d_local = np.array([act[0] * self.cfg.max_dxyz_m[0], act[1] * self.cfg.max_dxyz_m[1], act[2] * self.cfg.max_dxyz_m[2]])
        p_tgt = p_ref + Rz @ d_local
        p_tgt[2] = max(p_tgt[2], self.table_z + 0.002)
        R_tgt = self._desired_palm_rot(self.obs_marker_yaw, rot_blend, d_ori=act[3:6] * self.cfg.max_dori_rad)

        q_r_cmd = self._solve_right_ik(p_tgt, R_tgt, n_iters=6, dt=self.cfg.control_dt)
        self._apply_arm_targets(q_r_cmd)

        df = act[6:10] * self.cfg.max_dfinger
        if self.grasp_style == "precision_tripod":
            # Keep ring & pinky tucked cleanly clear of tabletop during thin pen/pencil pickup!
            qh_cmd = qh_ref + np.array([df[0], 0.25 * df[1], df[2], df[2], 0.25 * df[3], 0.25 * df[3]])
            qh_cmd[4] = max(qh_cmd[4], 0.84)
            qh_cmd[5] = max(qh_cmd[5], 0.90)
        else:
            qh_cmd = qh_ref + np.array([df[0], 0.30 * df[1], df[2], df[2], df[3], df[3]])
        if phase in (1, 2):
            qh_cmd[1] = max(qh_cmd[1], 0.80)
        self._set_revo2_right(np.clip(qh_cmd, 0.0, 1.0))

        # Step two 50 Hz WBC balance ticks per 25 Hz pickup RL tick (10 substeps each = 40 ms total!)
        max_f_th, max_f_fg, max_f_tbl = 0.0, 0.0, 0.0
        for wbc_sub in range(2):
            self._apply_wbc()
            ctrl_end = self.data.ctrl.copy()
            ctrl_start = self._ctrl_prev.copy()
            for sub_i in range(10):
                a = (sub_i + 1) / 10.0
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

        p_hand = self.data.site_xpos[self.pickup_site].copy()
        p_mk = self.data.site_xpos[self.marker_site].copy()
        mk_vel = float(np.linalg.norm(self.data.qvel[self.marker_dadr : self.marker_dadr + 3]))
        dist_hm = float(np.linalg.norm(p_hand - p_mk))
        mk_lift_h = float(p_mk[2] - (self.table_z + self.marker.barrel_radius))
        self._max_lift_h = max(self._max_lift_h, mk_lift_h)
        has_closure = (max_f_th >= 0.40) and (max_f_fg >= 0.40)
        dist_place = float(np.hypot(p_mk[0] - self.place_target_xy[0], p_mk[1] - self.place_target_xy[1]))

        r_tbl_slam = -0.008 * min(40.0, max(0.0, max_f_tbl - 40.0))
        act_d = raw_act - self._prev_action
        r_smooth = -0.035 * float(np.dot(act_d, act_d)) - 0.008 * float(np.dot(raw_act, raw_act))

        if phase == 0:
            step_r = 2.6 * float(np.exp(-((dist_hm / 0.048) ** 2))) - 2.5 * max(0.0, float(np.hypot(p_mk[0] - self.marker_init_xy[0], p_mk[1] - self.marker_init_xy[1])) - 0.016)
        elif phase == 1:
            r_align = 4.2 * float(np.exp(-((dist_hm / 0.030) ** 2)))
            r_touch = (2.4 if max_f_th >= 0.30 else 0.0) + (2.4 if max_f_fg >= 0.30 else 0.0)
            r_cl = 7.0 if has_closure else 0.0
            mk_drift = float(np.hypot(p_mk[0] - self.marker_init_xy[0], p_mk[1] - self.marker_init_xy[1]))
            step_r = r_align + r_touch + r_cl - 3.2 * max(0.0, mk_drift - 0.040)
        elif phase == 2:
            r_hold = 3.8 * float(np.exp(-((dist_hm / 0.042) ** 2))) + (5.0 if has_closure else -0.8)
            r_lift = 15.0 * float(np.clip(mk_lift_h / 0.090, 0.0, 1.3))
            if mk_lift_h >= 0.068 and (dist_hm <= 0.072 or has_closure):
                self._lifted_ok = True
                r_lift += 6.5
            step_r = r_hold + r_lift
        else:
            if frac < 0.62:
                step_r = 3.5 * float(np.exp(-((dist_hm / 0.045) ** 2))) + 5.2 * float(np.exp(-((dist_place / 0.052) ** 2))) + (3.2 if has_closure else -0.8)
            else:
                hand_clr = float(np.clip((p_hand[2] - (self.table_z + 0.048)) / 0.05, 0.0, 1.0))
                mk_on_tbl = 1.0 if (abs(mk_lift_h) < 0.018 and mk_vel < 0.12) else 0.0
                r_rel = 5.8 * float(np.exp(-((dist_place / 0.048) ** 2))) * (0.3 + 0.7 * mk_on_tbl)
                r_clr = 3.2 * hand_clr * (1.0 if max_f_th < 0.25 and max_f_fg < 0.25 else 0.0)
                if frac >= 0.84 and mk_on_tbl > 0.5 and dist_place < 0.065 and hand_clr > 0.42 and self._lifted_ok:
                    self._placed_ok = True
                    r_rel += 9.0
                step_r = r_rel + r_clr

        fallen = self._is_fallen()
        reward = step_r + r_tbl_slam + r_smooth - (50.0 if fallen else 0.0)
        self._prev_action = raw_act.copy()
        self._step_i += 1
        terminated = bool(fallen or (self._step_i >= self._total_steps()))
        if terminated and not fallen:
            if self._lifted_ok:
                reward += 65.0
            if self._placed_ok:
                reward += 75.0
        self._ep_return += reward

        info = {
            "phase": phase,
            "diameter_mm": self.marker.diameter_mm,
            "grasp_style": self.grasp_style,
            "dist_hm_mm": dist_hm * 1000.0,
            "mk_lift_mm": mk_lift_h * 1000.0,
            "max_lift_mm": self._max_lift_h * 1000.0,
            "lifted_ok": float(self._lifted_ok),
            "placed_ok": float(self._placed_ok),
            "dist_place_mm": dist_place * 1000.0,
            "fallen": float(fallen),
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
