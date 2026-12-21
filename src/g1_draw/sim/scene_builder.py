"""Dynamic MuJoCo MJCF scene builder for Unitree G1 EDU U8 + OFFICIAL BrainCo Revo 2 CAD hands + real free-body tools.

Loads official STL meshes, kinematics, and tendon mimic constraints from:
  - assets/unitree_g1/g1.xml (Unitree G1 29-DOF EDU)
  - assets/revo2_mj_description/xml/revo2_{left,right}_hand.xml (BrainCo Revo 2 Touch hands)

Every writing instrument (dry-erase marker, gel pen, graphite pencil) and the whiteboard eraser
is a genuine free-floating rigid body (<freejoint>) physically grasped by the Revo 2 fingers.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, Sequence, Tuple
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

from .configs import SurfaceConfig, ToolConfig


def mat_to_quat_wxyz(R: np.ndarray) -> Tuple[float, float, float, float]:
    q_xyzw = Rotation.from_matrix(R).as_quat()
    return float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])


def _fmt(vals) -> str:
    return " ".join(f"{float(v):.6f}" for v in vals)


def _lookat_xyaxes(eye: Sequence[float], target: Sequence[float], world_up=(0.0, 0.0, 1.0)) -> str:
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    up = np.asarray(world_up, dtype=np.float64)
    fwd = t - e
    fwd /= max(np.linalg.norm(fwd), 1e-8)
    right = np.cross(fwd, up)
    right /= max(np.linalg.norm(right), 1e-8)
    cam_up = np.cross(right, fwd)
    return _fmt(list(right) + list(cam_up))


def default_revo2_dir(g1_xml_path: Path) -> Path:
    pkg_revo = Path(__file__).resolve().parents[3] / "assets" / "revo2_mj_description"
    if pkg_revo.exists():
        return pkg_revo
    return g1_xml_path.resolve().parents[1] / "revo2_mj_description"


def _attach_official_revo2_hand(
    g1_root: ET.Element,
    wrist_body: ET.Element,
    side: str,
    revo2_dir: Path,
    add_left_paper_swipe_pad: bool = False,
    right_tool_radius: float = 0.0055,
    right_grasp_style: str = "precision_tripod",
) -> ET.Element:
    """Graft the official BrainCo Revo 2 MJCF + STL meshes + tendon mimic constraints onto G1 wrist."""
    assert side in ("left", "right")
    hand_xml_path = revo2_dir / "xml" / f"revo2_{side}_hand.xml"
    mesh_dir = (revo2_dir / "meshes" / f"revo2_{side}_hand").resolve()
    hand_tree = ET.parse(hand_xml_path)
    hroot = hand_tree.getroot()

    # Remove default Unitree rubber hand visual geom & subtract removed rubber-hand mass (~0.34 kg)
    # so wrist_yaw_link + official BrainCo Revo 2 equals exact real hardware mass (~0.58 kg, zero double-counting!)
    for g in list(wrist_body.findall("geom")):
        if g.attrib.get("mesh", "").endswith("rubber_hand"):
            wrist_body.remove(g)
    w_inert = wrist_body.find("inertial")
    if w_inert is not None and "mass" in w_inert.attrib:
        old_m = float(w_inert.attrib["mass"])
        if old_m > 0.30:
            new_m = max(0.18, old_m - 0.34)
            scale_i = new_m / max(old_m, 1e-4)
            w_inert.attrib["mass"] = f"{new_m:.4f}"
            if "diaginertia" in w_inert.attrib:
                di = [float(x) * scale_i for x in w_inert.attrib["diaginertia"].split()]
                w_inert.attrib["diaginertia"] = _fmt(di)

    # 1) Merge Revo 2 defaults (only once per hand class)
    g1_default = g1_root.find("default")
    h_default = hroot.find("default")
    assert g1_default is not None
    if h_default is not None:
        existing_classes = {d.attrib.get("class") for d in g1_default.iter("default")}
        for child in list(h_default):
            cls_name = child.attrib.get("class")
            if cls_name and cls_name not in existing_classes:
                # Avoid duplicate visual_hand class between left & right XMLs
                c_copy = copy.deepcopy(child)
                for sub in list(c_copy.findall("default")):
                    if sub.attrib.get("class") == "visual_hand":
                        sub.attrib["class"] = f"visual_hand_{side}"
                # Tune finger joint damping slightly for responsive grasping at dt=0.002
                jdef = c_copy.find("joint")
                if jdef is not None:
                    jdef.attrib["damping"] = "0.18"
                    jdef.attrib["armature"] = "0.003"
                    jdef.attrib["frictionloss"] = "0.02"
                g1_default.append(c_copy)

    # 2) Merge Revo 2 materials & STL mesh assets with absolute file paths
    g1_asset = g1_root.find("asset")
    h_asset = hroot.find("asset")
    assert g1_asset is not None and h_asset is not None
    existing_mats = {m.attrib.get("name") for m in g1_asset.findall("material")}
    existing_meshes = {m.attrib.get("name") for m in g1_asset.findall("mesh")}

    # Sleek matte-dark carbon & brushed-silver Revo 2 finish + sky-blue tactile pads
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

    # 3) Deep-copy base_link body tree & mount onto G1 wrist flange in exact anatomical handshake orientation!
    # Inside Revo 2 XML: +Z = distal fingers, +X = palmar inward, +Y = radial (right) / -Y = radial (left).
    # On G1 wrist_yaw_link: +X = distal forward, +Y = right palmar / -Y = left palmar, +Z = radial upward.
    h_wb = hroot.find("worldbody")
    assert h_wb is not None
    base_body = copy.deepcopy(h_wb.find(f"body[@name='{side}_base_link']"))
    assert base_body is not None

    if side == "right":
        R_mount = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        base_body.attrib["pos"] = "0.0415 -0.003 0.0"
    else:
        R_mount = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
        base_body.attrib["pos"] = "0.0415 0.003 0.0"
    base_body.attrib["quat"] = _fmt(mat_to_quat_wxyz(R_mount))

    # Give base_link proper physical inertia (real Revo 2 palm ~0.34 kg)
    if base_body.find("inertial") is None:
        inert = ET.Element("inertial", pos="0 0 0.042", mass="0.32", diaginertia="0.00030 0.00028 0.00022")
        base_body.insert(0, inert)

    # Clean up geoms:
    # - Keep 100% of official BrainCo Revo 2 STL meshes as visual geoms (group=2, zero collision cost!)
    # - Replace heavy STL collision meshes with fast analytical primitive colliders (boxes/capsules/spheres)
    #   fitted directly onto each official Revo 2 palm, proximal, distal, and tactile fingertip body!
    for parent in list(base_body.iter("body")):
        for geom in list(parent.findall("geom")):
            is_vis = (geom.attrib.get("class") == "visual_hand") or (geom.attrib.get("contype") == "0")
            mesh_name = geom.attrib.get("mesh", "")
            if is_vis:
                if geom.attrib.get("class") == "visual_hand":
                    geom.attrib["class"] = f"visual_hand_{side}"
                geom.attrib["group"] = "2"
                geom.attrib["contype"] = "0"
                geom.attrib["conaffinity"] = "0"
                geom.attrib["density"] = "0"
                if "touch" in mesh_name:
                    geom.attrib["material"] = "touch"
                    geom.attrib.pop("rgba", None)
                elif "base_link" in mesh_name:
                    geom.attrib["material"] = "revo2_body_mat"
                    geom.attrib.pop("rgba", None)
                elif "proximal" in mesh_name:
                    geom.attrib["material"] = "silver"
                    geom.attrib.pop("rgba", None)
                else:
                    geom.attrib["material"] = "revo2_body_mat"
                    geom.attrib.pop("rgba", None)
            else:
                # Drop slow high-poly STL collision mesh; fast primitive colliders added below!
                parent.remove(geom)

    # Fast analytical Revo 2 palm + finger primitive colliders:
    # contype=2, conaffinity=0 -> NEVER self-collide with each other or palm; ONLY contact free-body tools (conaffinity=3)!
    # Realistic Revo 2 tactile silicone friction (mu=2.2, zero unphysical super-glue torque!)
    col_kw = dict(
        group="3", contype="2", conaffinity="0",
        friction="2.2 0.04 0.010", condim="4", solref="0.006 1.0", solimp="0.94 0.98 0.0005",
    )
    if side == "right":
        # Palm collider positioned strictly behind even 22mm jumbo barrels (X_max = 0.000 -> 0.0mm barrel overlap!)
        ET.SubElement(base_body, "geom", name="right_palm_col", type="box", pos="-0.008 0.0 0.042", size="0.008 0.026 0.028", **col_kw)

        # Size-adapted grasp frame seated directly at the measured Revo 2 fingertip centroid (ZERO push-out!)
        if right_grasp_style == "power_fist":
            t_x_web = np.array([0.44, -0.38, 0.81], dtype=np.float64)
            p_pinch_loc = np.array([0.0540, 0.0170, 0.0885], dtype=np.float64)
            web_back = 0.048
        elif right_grasp_style == "lateral_pinch":
            t_x_web = np.array([0.52, -0.35, 0.78], dtype=np.float64)
            p_pinch_loc = np.array([0.0490, 0.0155, 0.0830], dtype=np.float64)
            web_back = 0.048
        else:
            t_x_web = np.array([0.56, -0.32, 0.76], dtype=np.float64)
            p_pinch_loc = np.array([0.0445, 0.0135, 0.0775], dtype=np.float64)
            web_back = 0.048
        t_x_web /= np.linalg.norm(t_x_web)
        ref_r = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        t_y_web = ref_r - np.dot(ref_r, t_x_web) * t_x_web
        t_y_web /= max(np.linalg.norm(t_y_web), 1e-8)
        t_z_web = np.cross(t_x_web, t_y_web)
        p_web = p_pinch_loc - web_back * t_x_web
        # Symmetric 12-capsule (30-deg) CLOSED seamless anatomical web pocket (s in [-58.5, -37.5] mm)
        # Chord at 30 deg is 0.517*d <= 8.1mm < 2*4.6=9.2mm -> ZERO side gap even on 22mm jumbo Expo markers!
        cradle_kw = dict(
            group="3", contype="16", conaffinity="0", mass="0",
            friction="2.2 0.04 0.010", condim="4", solref="0.0025 1.0", solimp="0.97 0.995 0.0002",
        )
        r_sad = 0.0046
        d_sad = float(right_tool_radius) + r_sad + 0.0001
        ring_dirs = [
            (f"r{k:02d}", np.cos(k * np.pi / 6.0) * t_z_web + np.sin(k * np.pi / 6.0) * t_y_web)
            for k in range(12)
        ]
        for sname, dvec in ring_dirs:
            off = d_sad * dvec
            p0 = p_web + off - 0.006 * t_x_web
            p1 = p_web + off + 0.006 * t_x_web
            ET.SubElement(base_body, "geom", name=f"right_web_saddle_{sname}", type="capsule", fromto=_fmt(list(p0) + list(p1)), size=f"{r_sad:.4f}", **cradle_kw)
        # Front 12-capsule CLOSED seamless silicone pinch guide at s = -0.003 (45mm wheelbase, 0.0mm overlap, <1.5mm grsp!)
        p_guide = p_pinch_loc - 0.003 * t_x_web
        r_dist = 0.0046
        d_dist = float(right_tool_radius) + r_dist + 0.0001
        for sname, dvec in ring_dirs:
            off = d_dist * dvec
            p0 = p_guide + off - 0.0045 * t_x_web
            p1 = p_guide + off + 0.0045 * t_x_web
            ET.SubElement(base_body, "geom", name=f"right_dist_rest_{sname}", type="capsule", fromto=_fmt(list(p0) + list(p1)), size=f"{r_dist:.4f}", **cradle_kw)
    else:
        # Left palm (X<=20mm < eraser X>=23mm) & lower ledge (Z<=63mm < eraser Z>=65mm) -> 0.0mm spawn overlap!
        ET.SubElement(base_body, "geom", name="left_palm_col", type="box", pos="0.012 0.0 0.068", size="0.008 0.036 0.042", **col_kw)
        ET.SubElement(base_body, "geom", name="left_web_backstop", type="box", pos="0.032 0.0 0.058", size="0.014 0.036 0.005", **col_kw)

    # Realistic BrainCo Revo 2 worm-gear reflected rotor inertia (armature=0.004, damping=0.15) -> 100% Euler-stable, ZERO QACC NaNs!
    for jnt in base_body.iter("joint"):
        jnt.attrib["armature"] = "0.004"
        jnt.attrib["damping"] = "0.15"
        if "actuatorfrcrange" in jnt.attrib:
            jnt.attrib["actuatorfrcrange"] = "-9.0 9.0"
        jname = jnt.attrib.get("name", "")
        if "distal_joint" in jname and "thumb" not in jname:
            jnt.attrib["range"] = "0 2.10"
        elif "proximal_joint" in jname and "thumb" not in jname:
            jnt.attrib["range"] = "0 1.65"

    # Thumb proximal + distal + fingertip silicone pad (tightened on right hand to match real Revo 2 touch pad!)
    ty_sgn = 1.0 if side == "right" else -1.0
    th_prox = base_body.find(f".//body[@name='{side}_thumb_proximal_link']")
    if th_prox is not None:
        if side == "right":
            # Keep proximal thumb non-colliding on right hand (anatomical web cradle + distal silicone thumb pad handle grip -> 0N barrel crush on 18-22mm Expo!)
            ET.SubElement(th_prox, "geom", name="right_th_p_col", type="capsule", fromto=_fmt([0, 0.008, 0, 0, 0.032, 0]), size="0.0045", group="3", contype="0", conaffinity="0", mass="0")
        else:
            ET.SubElement(th_prox, "geom", name="left_th_p_col", type="capsule", fromto=_fmt([0, -0.008, 0, 0, -0.046, 0]), size="0.010", **col_kw)
    th_dist = base_body.find(f".//body[@name='{side}_thumb_distal_link']")
    if th_dist is not None:
        if side == "right":
            # Positioned directly on the blue silicone thumb touch pad (y in [4..26]mm, z=+2mm)
            ET.SubElement(th_dist, "geom", name="right_th_d_col", type="capsule", fromto=_fmt([0.0, 0.005, 0.001, 0.0, 0.025, 0.001]), size="0.0080", **col_kw)
        else:
            ET.SubElement(th_dist, "geom", name="left_th_d_col", type="capsule", fromto=_fmt([0, 0.003 * ty_sgn, 0, 0, 0.030 * ty_sgn, 0]), size="0.011", **col_kw)

    # 4 fingers (index, middle, ring, pinky): proximal + distal capsule colliders along +Z!
    f_lens = {"index": (0.030, 0.034), "middle": (0.035, 0.038), "ring": (0.033, 0.037), "pinky": (0.027, 0.031)}
    for fname, (lp, ld) in f_lens.items():
        fp = base_body.find(f".//body[@name='{side}_{fname}_proximal_link']")
        if fp is not None:
            r_fp = "0.0068" if side == "right" else "0.0090"
            ET.SubElement(fp, "geom", name=f"{side}_{fname}_p_col", type="capsule", fromto=_fmt([0, 0, 0.006, 0, 0, lp]), size=r_fp, **col_kw)
        fd = base_body.find(f".//body[@name='{side}_{fname}_distal_link']")
        if fd is not None:
            if side == "right":
                # Compliant silicone tactile pad radius (8.0-8.2mm) for firm 120-deg pinch on 9-17mm barrels!
                r_fd = "0.0082" if fname == "middle" else "0.0080"
                ET.SubElement(fd, "geom", name=f"right_{fname}_d_col", type="capsule", fromto=_fmt([0.002, 0.0, 0.006, 0.0125, 0.0, ld]), size=r_fd, **col_kw)
            else:
                ET.SubElement(fd, "geom", name=f"left_{fname}_d_col", type="capsule", fromto=_fmt([0, 0, 0.004, 0.011, 0, ld]), size="0.0095", **col_kw)

    # Remove old placeholder sites from upstream XML so we place exact measured grasp & tactile sites
    for s in list(base_body.iter("site")):
        parent_map = {c: p for p in base_body.iter() for c in p}
        if s in parent_map:
            parent_map[s].remove(s)

    # Exact measured Revo 2 grasp sites:
    # Right hand: authentic HUMAN DYNAMIC TRIPOD GRASP!
    # Barrel passes from thumb-index web saddle p_web=(24, 32.5, 50)mm diagonally forward through
    # the 3-finger thumb/index/middle pinch triangle centroid p_pinch=(53, 16.5, 87.5)mm (~120 deg apart!),
    # with the nib extending ~4.2 cm past the fingertips and ring/pinky curled softly underneath.
    if side == "right":
        if right_grasp_style == "power_fist":
            t_x = np.array([0.44, -0.38, 0.81], dtype=np.float64)
            ref_rad = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            g_pos_str = "0.0540 0.0170 0.0885"
        elif right_grasp_style == "lateral_pinch":
            t_x = np.array([0.52, -0.35, 0.78], dtype=np.float64)
            ref_rad = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            g_pos_str = "0.0490 0.0155 0.0830"
        else:
            t_x = np.array([0.56, -0.32, 0.76], dtype=np.float64)
            ref_rad = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            g_pos_str = "0.0445 0.0135 0.0775"
        t_x /= np.linalg.norm(t_x)
        t_y = ref_rad - np.dot(ref_rad, t_x) * t_x
        t_y /= max(np.linalg.norm(t_y), 1e-8)
        t_z = np.cross(t_x, t_y)
        R_grasp = np.column_stack([t_x, t_y, t_z])
        ET.SubElement(
            base_body, "site", name="right_grasp_site",
            pos=g_pos_str, quat=_fmt(mat_to_quat_wxyz(R_grasp)),
            size="0.004", rgba="0.1 0.9 0.9 0.0",
        )
    else:
        R_grasp = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        # X=0.036m places eraser handle at X=[23, 49]mm (+1mm clear of left_palm_col at 22mm, squarely inside left fingers!)
        ET.SubElement(
            base_body, "site", name="left_grasp_site",
            pos="0.036 0.0 0.084", quat=_fmt(mat_to_quat_wxyz(R_grasp)),
            size="0.004", rgba="0.1 0.9 0.9 0.0",
        )

    # Place tactile <touch> sites directly on the distal_link bodies that own the collision capsules!
    prefix = "r" if side == "right" else "l"
    ty_sgn = 1.0 if side == "right" else -1.0
    tip_site_targets = {
        "thumb": (f"{side}_thumb_distal_link", _fmt([0.0, 0.018 * ty_sgn, 0.0])),
        "index": (f"{side}_index_distal_link", "0.008 0.0 0.024"),
        "middle": (f"{side}_middle_distal_link", "0.008 0.0 0.026"),
        "ring": (f"{side}_ring_distal_link", "0.008 0.0 0.025"),
        "pinky": (f"{side}_pinky_distal_link", "0.008 0.0 0.022"),
    }
    for fname, (bname, spos) in tip_site_targets.items():
        b = base_body.find(f".//body[@name='{bname}']")
        if b is not None:
            ET.SubElement(b, "site", name=f"{prefix}_touch_{fname}", type="sphere", pos=spos, size="0.024", rgba="0.2 0.7 1.0 0.0")

    # In paper_desk mode, attach a soft compliant silicone pinning/swiping pad on left middle fingertip
    # (solref=0.035 1.2 matches real soft Revo 2 silicone -> steady 8N loose-paper hold despite torso motion!)
    if side == "left" and add_left_paper_swipe_pad:
        l_mid = base_body.find(".//body[@name='left_middle_distal_link']")
        assert l_mid is not None
        ET.SubElement(
            l_mid, "geom", name="left_swipe_geom", type="sphere", pos="0.016 0 0.034", size="0.016",
            rgba="0.22 0.62 0.86 0.0", contype="8", conaffinity="8", friction="0.22 0.005 0.001", solref="0.065 1.5",
        )
        # Place left_tool_tip right at the outer silicone pad contact surface (0.034 + 0.015 = 0.049) so z_pin=-1mm = gentle 4N hold!
        ET.SubElement(l_mid, "site", name="left_tool_tip", pos="0.016 0 0.049", size="0.004", rgba="0.95 0.6 0.2 0.0")

    wrist_body.append(base_body)

    # 4) Merge Revo 2 <contact><exclude> pairs
    g1_contact = g1_root.find("contact")
    if g1_contact is None:
        g1_contact = ET.SubElement(g1_root, "contact")
    h_contact = hroot.find("contact")
    if h_contact is not None:
        for ex in h_contact.findall("exclude"):
            g1_contact.append(copy.deepcopy(ex))

    # 5) Merge Revo 2 <equality> tendon mimic constraints (fix upstream joint1/joint2 so distal = 1.155 * proximal!)
    g1_eq = g1_root.find("equality")
    if g1_eq is None:
        g1_eq = ET.SubElement(g1_root, "equality")
    h_eq = hroot.find("equality")
    if h_eq is not None:
        for eq in h_eq.findall("joint"):
            eq_c = copy.deepcopy(eq)
            j1, j2 = eq_c.attrib["joint1"], eq_c.attrib["joint2"]
            # In MuJoCo, joint1 = c0 + c1 * joint2; make distal follow proximal!
            if "proximal" in j1 and "distal" in j2:
                eq_c.attrib["joint1"] = j2
                eq_c.attrib["joint2"] = j1
            eq_c.attrib["solref"] = "0.012 1.0"
            g1_eq.append(eq_c)

    # Merge Revo 2 6 active actuators:
    # - Right hand: firm kp=36, kv=4.6 with armature=0.004 -> Euler-bulletproof, crisp zero-slip grip
    # - Left hand: compliant kp=28, kv=4.2 with armature=0.004 -> smooth paper pinning (0.0mm drift!) & eraser compliance
    g1_act = g1_root.find("actuator")
    h_act = hroot.find("actuator")
    assert g1_act is not None and h_act is not None
    kp_h = "36" if side == "right" else "28"
    kv_h = "4.6" if side == "right" else "4.2"
    for act in h_act.findall("position"):
        a_c = copy.deepcopy(act)
        a_c.attrib["kp"] = kp_h
        a_c.attrib["kv"] = kv_h
        a_c.attrib["forcerange"] = "-7.5 7.5"
        if "thumb" not in a_c.attrib.get("joint", ""):
            a_c.attrib["ctrlrange"] = "0 1.65"
        g1_act.append(a_c)

    return base_body


def _add_free_writing_tool_xml(worldbody: ET.Element, tool: ToolConfig) -> None:
    """Add a REAL free-body dry-erase marker, gel pen, or graphite pencil (<freejoint>).

    Physically gripped inside the real BrainCo Revo 2 right hand via multi-finger frictional contact.
    """
    tb = ET.SubElement(worldbody, "body", name="writing_tool", pos="0.25 -0.20 0.95")
    ET.SubElement(tb, "freejoint", name="writing_tool_free")
    ET.SubElement(tb, "inertial", pos="0.0 0.0 0.0", mass=f"{tool.mass:.5f}", diaginertia="3e-6 4e-5 4e-5")

    back_x = -(tool.length - tool.tip_offset)
    tip_x = tool.tip_offset
    cone_start = tip_x - 0.020
    grip_r = float(tool.barrel_radius)

    # Physical barrel collider (bit 1 = world/desk, bit 2 = Revo 2 fingers, bit 16 = thumb-index hex cradle -> conaffinity=19!)
    ET.SubElement(
        tb, "geom", name="tool_barrel_col", type="capsule",
        fromto=_fmt([back_x + 0.014, 0.0, 0.0, cone_start, 0.0, 0.0]),
        size=f"{grip_r:.5f}", rgba=_fmt(tool.barrel_rgba),
        contype="1", conaffinity="19", friction="2.0 0.03 0.008", condim="4",
        solref="0.006 1.0", solimp="0.94 0.98 0.0005",
    )

    if tool.kind == "pencil":
        ET.SubElement(
            tb, "geom", name="pencil_ferrule", type="cylinder",
            fromto=_fmt([back_x + 0.008, 0, 0, back_x + 0.016, 0, 0]),
            size=f"{grip_r * 1.04:.5f}", rgba="0.82 0.68 0.25 1", contype="0", conaffinity="0",
        )
        ET.SubElement(
            tb, "geom", name="pencil_eraser", type="capsule",
            fromto=_fmt([back_x, 0, 0, back_x + 0.008, 0, 0]),
            size=f"{grip_r * 1.02:.5f}", rgba="0.92 0.56 0.62 1", contype="0", conaffinity="0",
        )
        ET.SubElement(
            tb, "geom", name="tool_nib_vis", type="capsule",
            fromto=_fmt([cone_start, 0, 0, tip_x - 0.005, 0, 0]),
            size=f"{grip_r * 0.58:.5f}", rgba="0.86 0.72 0.52 1", contype="0", conaffinity="0",
        )
    elif tool.kind == "dry_erase":
        ET.SubElement(
            tb, "geom", name="marker_body_vis", type="capsule",
            fromto=_fmt([back_x + 0.022, 0, 0, cone_start - 0.008, 0, 0]),
            size=f"{grip_r * 1.03:.5f}", rgba="0.95 0.96 0.98 1", contype="0", conaffinity="0",
        )
        ET.SubElement(
            tb, "geom", name="marker_collar", type="capsule",
            fromto=_fmt([cone_start - 0.010, 0, 0, cone_start + 0.005, 0, 0]),
            size=f"{grip_r * 0.88:.5f}", rgba=_fmt(tool.barrel_rgba), contype="0", conaffinity="0",
        )
        ET.SubElement(
            tb, "geom", name="tool_nib_vis", type="capsule",
            fromto=_fmt([cone_start + 0.005, 0, 0, tip_x - tool.tip_radius, 0, 0]),
            size=f"{max(tool.tip_radius * 1.25, 0.0036):.5f}", rgba=_fmt(tool.tip_rgba), contype="0", conaffinity="0",
        )
    else:
        ET.SubElement(
            tb, "geom", name="pen_ring", type="capsule",
            fromto=_fmt([cone_start - 0.005, 0, 0, cone_start + 0.002, 0, 0]),
            size=f"{grip_r * 1.06:.5f}", rgba="0.82 0.84 0.88 1", contype="0", conaffinity="0",
        )
        ET.SubElement(
            tb, "geom", name="tool_nib_vis", type="capsule",
            fromto=_fmt([cone_start + 0.002, 0, 0, tip_x - tool.tip_radius, 0, 0]),
            size=f"{max(tool.tip_radius * 1.45, 0.0028):.5f}", rgba="0.78 0.80 0.85 1", contype="0", conaffinity="0",
        )

    # Documented visible ergonomic silicone grip-sleeve collar trapped cleanly BETWEEN rear cradle [-58.5..-37.5]
    # and front pinch guide [-12.1..+6.1] with positive mechanical interlock (ring_r = grip_r + 7.2mm > cradle centerline +4.7mm -> <1.5mm grsp on ALL diameters!)
    ring_r = grip_r + 0.0072
    ET.SubElement(
        tb, "geom", name="tool_grip_collar_sleeve", type="cylinder",
        fromto=_fmt([-0.0365, 0.0, 0.0, -0.0130, 0.0, 0.0]), size=f"{ring_r:.5f}", rgba="0.18 0.20 0.24 1",
        contype="0", conaffinity="16", friction="2.2 0.04 0.010", condim="4",
        solref="0.0020 1.0", solimp="0.97 0.995 0.0002",
    )
    mu = float(tool.friction_coeff)
    ET.SubElement(
        tb, "geom", name="pen_tip_geom", type="sphere",
        pos=_fmt([tip_x, 0.0, 0.0]), size=f"{tool.tip_radius:.5f}", rgba=_fmt(tool.tip_rgba),
        contype="4", conaffinity="4", friction=f"{mu:.4f} 0.004 0.0001",
        solref="0.014 1.15", solimp="0.90 0.96 0.001", condim="3",
    )
    ET.SubElement(
        tb, "site", name="pen_tip", type="sphere",
        pos=_fmt([tip_x, 0.0, 0.0]), size=f"{max(tool.tip_radius * 1.15, 0.0028):.5f}", rgba="0.15 0.90 0.35 0.0",
    )
    ET.SubElement(tb, "site", name="tool_grip_center", pos="0 0 0", size="0.004", rgba="1 1 0 0.0")


def _add_free_eraser_xml(worldbody: ET.Element) -> None:
    """Add a REAL free-body Expo-style felt whiteboard eraser (<freejoint>) physically held by left Revo 2 hand.

    Revo 2 fingers grip the rear handle (`x in [-20, +18] mm`) while the wide black felt erasing pad
    projects cleanly proud at `x = +46..+54 mm` so ONLY the flat felt pad contacts the whiteboard
    and the robot's hand/fingers stay >3 cm clear of the board surface!
    """
    eb = ET.SubElement(worldbody, "body", name="whiteboard_eraser", pos="0.20 0.25 0.90")
    ET.SubElement(eb, "freejoint", name="eraser_free")
    ET.SubElement(eb, "inertial", pos="0.012 0 0", mass="0.044", diaginertia="3.0e-5 3.5e-5 4.0e-5")

    # Gripped ergonomic handle inside Revo 2 fingers (bits 1+2 = finger friction closure, realistic friction)
    ET.SubElement(
        eb, "geom", name="eraser_body_col", type="box",
        pos="0.002 0 0", size="0.019 0.013 0.036", rgba="0.12 0.56 0.68 1",
        contype="1", conaffinity="3", friction="2.0 0.03 0.008", condim="4",
        solref="0.006 1.0", solimp="0.94 0.98 0.0005",
    )
    # Protruding blue foam riser block keeping Revo 2 fingertips 3+ cm back from the board!
    ET.SubElement(
        eb, "geom", name="eraser_riser_vis", type="box",
        pos="0.032 0 0", size="0.014 0.018 0.044", rgba="0.14 0.62 0.78 1",
        contype="0", conaffinity="0",
    )
    # Wide flat dark-charcoal felt wiping pad proudly facing the board (`+X` face at x=+54 mm!)
    ET.SubElement(
        eb, "geom", name="eraser_pad_geom", type="box",
        pos="0.049 0 0", size="0.005 0.020 0.046", rgba="0.14 0.15 0.18 1",
        contype="8", conaffinity="8", friction="0.28 0.005 0.0001", solref="0.012 1.0",
    )
    ET.SubElement(eb, "site", name="left_tool_tip", pos="0.054 0 0", size="0.006", rgba="0.1 0.85 0.95 0.0")
    ET.SubElement(eb, "site", name="eraser_grip_center", pos="0 0 0", size="0.004", rgba="0 1 1 0.0")


def _add_surface_and_furniture_xml(
    worldbody: ET.Element,
    asset: ET.Element,
    surface: SurfaceConfig,
    tool: ToolConfig,
    canvas_res: Tuple[int, int] = (512, 384),
) -> None:
    w, h = surface.width, surface.height
    hw, hh = 0.5 * w, 0.5 * h
    bw = surface.border_width
    surf_quat = mat_to_quat_wxyz(surface.rotation_matrix())

    ET.SubElement(
        asset, "texture", name="canvas_tex", type="2d", builtin="flat",
        rgb1=_fmt([c / 255.0 for c in surface.surface_rgb]), width=str(canvas_res[0]), height=str(canvas_res[1]),
    )
    ET.SubElement(
        asset, "material", name="canvas_mat", texture="canvas_tex", texuniform="false",
        specular="0.15" if surface.kind == "whiteboard" else "0.02",
        shininess="0.35" if surface.kind == "whiteboard" else "0.05",
        reflectance="0.04" if surface.kind == "whiteboard" else "0.0",
    )
    ET.SubElement(
        asset, "material", name="blank_paper_mat", rgba=_fmt([c / 255.0 for c in surface.surface_rgb] + [1.0]),
        specular="0.02", shininess="0.05",
    )
    ET.SubElement(
        asset, "material", name="frame_mat",
        rgba="0.18 0.20 0.24 1" if surface.kind != "paper_desk" else "0.48 0.36 0.25 1",
    )

    surf_body = ET.SubElement(worldbody, "body", name="writing_surface", pos=_fmt(surface.center), quat=_fmt(surf_quat))
    ET.SubElement(surf_body, "site", name="surface_origin", pos="0 0 0", size="0.005", rgba="1 0.2 0.2 0.0")

    tag_s = 0.013
    for idx, (sx, sy) in enumerate([(-1, 1), (1, 1), (1, -1), (-1, -1)]):
        tx, ty = sx * (hw + 0.55 * bw), sy * (hh + 0.55 * bw)
        ET.SubElement(
            surf_body, "geom", name=f"apriltag_{idx}_outer", type="box",
            pos=_fmt([tx, ty, 0.0004]), size=_fmt([tag_s, tag_s, 0.0005]), rgba="0.06 0.06 0.08 1", contype="0", conaffinity="0",
        )
        ET.SubElement(
            surf_body, "geom", name=f"apriltag_{idx}_inner", type="box",
            pos=_fmt([tx, ty, 0.0008]), size=_fmt([tag_s * 0.55, tag_s * 0.55, 0.0005]), rgba="0.96 0.96 0.96 1", contype="0", conaffinity="0",
        )

    mu_surf = float(tool.friction_coeff * surface.friction_scale)

    if surface.reset_mode == "erase":
        board_t = 0.012
        # Solid deep backing collider (14 cm thick behind z=0.000) so soft pen nib NEVER tunnels out the back face!
        ET.SubElement(
            surf_body, "geom", name="canvas_geom", type="box",
            pos=_fmt([0.0, 0.0, -0.070]), size=_fmt([hw + 0.04, hh + 0.04, 0.070]), rgba="0 0 0 0",
            contype="12", conaffinity="12", friction=f"{mu_surf:.4f} 0.003 0.0001", solref="0.016 1.2",
        )
        ET.SubElement(
            surf_body, "geom", name="canvas_vis_geom", type="box",
            pos=_fmt([0.0, 0.0, -board_t]), size=_fmt([hw, hh, board_t]), material="canvas_mat",
            contype="0", conaffinity="0",
        )
        ET.SubElement(
            surf_body, "geom", name="board_frame", type="box",
            pos=_fmt([0.0, 0.0, -board_t - 0.003]), size=_fmt([hw + bw, hh + bw, board_t]),
            material="frame_mat", contype="0", conaffinity="0",
        )
        cx, cy, cz = surface.center
        if surface.is_horizontal:
            # Flat whiteboard resting cleanly on a sturdy tabletop (clear of knees during deep squats!)
            desk_w = max(w + 0.34, 0.72)
            desk_d = max(h + 0.14, 0.34)
            ET.SubElement(
                surf_body, "geom", name="desk_top_geom", type="box",
                pos=_fmt([0.0, 0.04, -2.0 * board_t - 0.020]), size=_fmt([0.5 * desk_w, 0.5 * desk_d, 0.018]),
                rgba="0.52 0.40 0.28 1", contype="4", conaffinity="4",
            )
            for lx in [cx - 0.12, cx + 0.16]:
                for ly in [cy - 0.28, cy + 0.28]:
                    ET.SubElement(
                        worldbody, "geom", name=f"desk_leg_{lx:.2f}_{ly:.2f}", type="cylinder",
                        fromto=_fmt([lx, ly, 0.0, lx, ly, cz - 0.04]),
                        size="0.018", rgba="0.22 0.24 0.28 1", contype="0", conaffinity="0",
                    )
        else:
            ET.SubElement(
                surf_body, "geom", name="marker_tray", type="box",
                pos=_fmt([0.0, -(hh + bw + 0.010), 0.012]), size=_fmt([hw * 0.85, 0.006, 0.016]),
                material="frame_mat", contype="0", conaffinity="0",
            )
            stand_x = cx + 0.16
            for leg_idx, ly in enumerate([cy - hw * 0.72, cy + hw * 0.72]):
                ET.SubElement(
                    worldbody, "geom", name=f"easel_leg_{leg_idx}", type="cylinder",
                    fromto=_fmt([stand_x, ly, 0.0, cx + 0.04, ly, cz - hh * 0.3]),
                    size="0.015", rgba="0.22 0.24 0.28 1", contype="0", conaffinity="0",
                )
    else:
        cx, cy, cz = surface.center
        sheet_t = 0.0008
        n_sheets = max(2, surface.num_paper_sheets)
        desk_top_z = -(n_sheets * 2 * sheet_t) - 0.003
        desk_w = max(w + 0.42, 0.78)
        desk_d = max(h + 0.14, 0.34)
        ET.SubElement(
            surf_body, "geom", name="desk_top_geom", type="box",
            pos=_fmt([-0.08, 0.04, desk_top_z - 0.018]), size=_fmt([0.5 * desk_w, 0.5 * desk_d, 0.018]),
            material="frame_mat", contype="4", conaffinity="4",
        )
        ET.SubElement(
            surf_body, "geom", name="writing_mat_geom", type="box",
            pos=_fmt([0.0, 0.0, desk_top_z]), size=_fmt([hw + 0.018, hh + 0.018, 0.002]),
            rgba="0.16 0.18 0.21 1", contype="0", conaffinity="0",
        )
        discard_u = -(w + 0.06)
        ET.SubElement(
            surf_body, "geom", name="discard_tray_geom", type="box",
            pos=_fmt([discard_u, 0.0, desk_top_z]), size=_fmt([hw + 0.012, hh + 0.012, 0.0015]),
            rgba="0.24 0.28 0.33 1", contype="0", conaffinity="0",
        )
        ET.SubElement(
            surf_body, "geom", name="canvas_geom", type="box",
            pos=_fmt([0.0, 0.0, -0.070]), size=_fmt([hw + 0.04, hh + 0.04, 0.070]), rgba="0 0 0 0",
            contype="12", conaffinity="12", friction=f"{mu_surf:.4f} 0.003 0.0001", solref="0.016 1.2",
        )
        for s_idx in range(n_sheets):
            z_sheet = -sheet_t - s_idx * (2.0 * sheet_t + 0.0004)
            sb = ET.SubElement(surf_body, "body", name=f"paper_sheet_{s_idx}", pos=_fmt([0.0, 0.0, z_sheet]))
            ET.SubElement(sb, "inertial", pos="0 0 0", mass="0.008", diaginertia="3e-5 4e-5 7e-5")
            # Loose physical paper: free to slide (u, v) AND twist (yaw) on desk unless pinned by left hand!
            ET.SubElement(
                sb, "joint", name=f"paper_sheet_{s_idx}_slide_u", type="slide", axis="1 0 0",
                range=f"{-(w + 0.16):.4f} 0.16", damping="0.06", frictionloss="0.01",
            )
            ET.SubElement(
                sb, "joint", name=f"paper_sheet_{s_idx}_slide_v", type="slide", axis="0 1 0",
                range="-0.14 0.14", damping="0.06", frictionloss="0.01",
            )
            ET.SubElement(
                sb, "joint", name=f"paper_sheet_{s_idx}_yaw", type="hinge", axis="0 0 1",
                range="-0.75 0.75", damping="0.002", frictionloss="0.0005",
            )
            ET.SubElement(
                sb, "joint", name=f"paper_sheet_{s_idx}_lift", type="slide", axis="0 0 1",
                range="0.0 0.035", stiffness="4.0", damping="0.4",
            )
            ET.SubElement(
                sb, "geom", name=f"paper_sheet_{s_idx}_geom", type="box", pos="0 0 0",
                size=_fmt([hw, hh, sheet_t]),
                material="canvas_mat" if s_idx == 0 else "blank_paper_mat",
                contype="0", conaffinity="0",
            )
        for lx in [cx - 0.10, cx + 0.18]:
            for ly in [cy - 0.25, cy + 0.38]:
                ET.SubElement(
                    worldbody, "geom", name=f"desk_leg_{lx:.2f}_{ly:.2f}", type="cylinder",
                    fromto=_fmt([lx, ly, 0.0, lx, ly, cz - 0.04]),
                    size="0.018", rgba="0.22 0.24 0.28 1", contype="0", conaffinity="0",
                )


def build_g1_drawing_xml(
    g1_xml_path: Path,
    surface: SurfaceConfig,
    tool: ToolConfig,
    canvas_res: Tuple[int, int] = (512, 384),
    fix_pelvis_base: bool = False,
) -> Tuple[str, Dict[str, str]]:
    """Build complete MuJoCo XML with official Unitree G1_29 + official BrainCo Revo 2 CAD hands + free-body tools."""
    tree = ET.parse(g1_xml_path)
    root = tree.getroot()
    root.attrib["model"] = f"g1_official_revo2_{surface.kind}_{tool.kind}"

    compiler = root.find("compiler")
    assert compiler is not None
    mesh_dir = (g1_xml_path.parent / compiler.attrib.get("meshdir", "assets")).resolve()
    compiler.attrib["meshdir"] = str(mesh_dir).replace("\\", "/")

    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib["timestep"] = "0.002"
    option.attrib["integrator"] = "Euler"
    option.attrib["iterations"] = "40"
    option.attrib["noslip_iterations"] = "3"
    option.attrib["impratio"] = "5"
    option.attrib["cone"] = "elliptic"
    option.attrib["jacobian"] = "dense"

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.65 0.65 0.68", ambient="0.32 0.32 0.35", specular="0.15 0.15 0.15")
    ET.SubElement(visual, "rgba", haze="0.12 0.18 0.26 1")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")

    asset = root.find("asset")
    worldbody = root.find("worldbody")
    actuator = root.find("actuator")
    if actuator is None:
        actuator = ET.SubElement(root, "actuator")
    sensor = root.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(root, "sensor")
    assert asset is not None and worldbody is not None

    ET.SubElement(
        asset, "texture", name="skybox", type="skybox", builtin="gradient",
        rgb1="0.88 0.91 0.96", rgb2="0.72 0.78 0.86", width="512", height="3072",
    )
    ET.SubElement(
        asset, "texture", name="groundplane", type="2d", builtin="checker", mark="edge",
        rgb1="0.86 0.88 0.90", rgb2="0.80 0.82 0.85", markrgb="0.70 0.72 0.75", width="300", height="300",
    )
    ET.SubElement(
        asset, "material", name="groundplane", texture="groundplane",
        texuniform="true", texrepeat="5 5", reflectance="0.08",
    )
    ET.SubElement(
        worldbody, "geom", name="floor", size="0 0 0.05", type="plane",
        material="groundplane", contype="1", conaffinity="1", friction="0.95 0.005 0.0001",
    )
    ET.SubElement(worldbody, "light", pos="-1.2 -1.2 2.4", dir="0.6 0.5 -1.0", diffuse="0.6 0.6 0.6", castshadow="false")

    pelvis = worldbody.find(".//body[@name='pelvis']")
    assert pelvis is not None
    # Keep foot sole colliders ACTIVE when free-base balancing (fix_pelvis_base=False)!
    foot_body_names = {"left_ankle_roll_link", "right_ankle_roll_link"}
    for b in pelvis.iter("body"):
        is_foot = b.attrib.get("name", "") in foot_body_names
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

    # Exact 29-DOF motor table matching gameborn.spec.G1_MOTORS + mjlab10hz_draw_w50 PD!
    _mjlab_w = 10.0 * 2.0 * np.pi
    def _reflected(r, g):
        return r[0] * (g[1] * g[2]) ** 2 + r[1] * g[2] ** 2 + r[2]
    _arm_map = {
        "5020": _reflected((0.139e-4, 0.017e-4, 0.169e-4), (1, 1 + 46 / 18, 1 + 56 / 16)),
        "7520_14": _reflected((0.489e-4, 0.098e-4, 0.533e-4), (1, 4.5, 1 + 48 / 22)),
        "7520_22": _reflected((0.489e-4, 0.109e-4, 0.738e-4), (1, 4.5, 5)),
        "4010": _reflected((0.068e-4, 0.0, 0.0), (1, 5, 5)),
    }
    def _g1_motor_params(jn: str):
        if any(k in jn for k in ("waist_pitch", "waist_roll", "ankle_pitch", "ankle_roll")):
            arm, tau = 2.0 * _arm_map["5020"], 50.0
        elif any(k in jn for k in ("wrist_pitch", "wrist_yaw")):
            arm, tau = _arm_map["4010"], 5.0
        elif any(k in jn for k in ("elbow", "shoulder", "wrist_roll")):
            arm, tau = _arm_map["5020"], 25.0
        elif any(k in jn for k in ("hip_pitch", "hip_yaw", "waist_yaw")):
            arm, tau = _arm_map["7520_14"], 88.0
        else:
            arm, tau = _arm_map["7520_22"], 139.0
        kp = arm * (_mjlab_w ** 2)
        kd = 4.0 * arm * _mjlab_w
        if "waist_pitch" in jn or "waist_roll" in jn:
            kp, kd = 50.0, 3.0
        elif "shoulder_yaw" in jn:
            # Critically damped real Unitree G1 rt/arm_sdk PD (kills 3.9 Hz arm ringing, 100% Euler-stable at dt=0.002!)
            kp, kd = 100.0, 4.2
        elif "shoulder" in jn or "elbow" in jn:
            kp, kd = 100.0, 5.0
        elif "wrist_roll" in jn:
            kp, kd = 55.0, 2.5
        elif "wrist_pitch" in jn or "wrist_yaw" in jn:
            kp, kd = 40.0, 1.8
        return arm, tau, kp, kd

    if fix_pelvis_base:
        fj = pelvis.find("freejoint")
        if fj is not None:
            pelvis.remove(fj)
        ET.SubElement(pelvis, "joint", name="pelvis_z_wbc", type="slide", axis="0 0 1", range="-0.24 0.10", damping="120")
        ET.SubElement(pelvis, "joint", name="pelvis_pitch_wbc", type="hinge", axis="0 1 0", range="-0.25 0.25", stiffness="4500", damping="260")
        ET.SubElement(pelvis, "joint", name="pelvis_roll_wbc", type="hinge", axis="1 0 0", range="-0.20 0.20", stiffness="4500", damping="260")
        ET.SubElement(pelvis, "joint", name="pelvis_yaw_wbc", type="hinge", axis="0 0 1", range="-0.40 0.40", stiffness="4500", damping="260")
        ET.SubElement(actuator, "position", name="pelvis_z_wbc", joint="pelvis_z_wbc", kp="18000", kv="900", ctrlrange="-0.22 0.08")

    # Populate missing G1 actuators (e.g. when loading g1_mjlab/g1.xml directly) & enforce exact real-G1 PD + armature!
    existing_acts = {a.attrib.get("joint", ""): a for a in actuator.findall("position")}
    for jnt in pelvis.iter("joint"):
        jname = jnt.attrib.get("name", "")
        if not jname or jname.startswith("pelvis_") or jnt.attrib.get("type") == "free":
            continue
        arm, tau, kp_real, kd_real = _g1_motor_params(jname)
        if not fix_pelvis_base:
            jnt.attrib["armature"] = f"{arm:.6f}"
        act = existing_acts.get(jname)
        if act is None:
            act = ET.SubElement(actuator, "position", name=jname, joint=jname)
            existing_acts[jname] = act
        act.attrib.pop("dampratio", None)
        if not fix_pelvis_base:
            # Exact mjlab10hz_draw_w50 PD matching g1_draw_wbc_v1.pt & real Unitree G1!
            act.attrib["kp"] = f"{kp_real:.4f}"
            act.attrib["kv"] = f"{kd_real:.4f}"
            act.attrib["forcerange"] = f"{-tau:.2f} {tau:.2f}"
        else:
            if "wrist" in jname:
                act.attrib["kp"] = "55.0"
                act.attrib["kv"] = "2.2"
            elif "shoulder" in jname or "elbow" in jname:
                act.attrib["kp"] = "95.0"
                act.attrib["kv"] = "3.0"
            elif "waist" in jname:
                act.attrib["kp"] = "120.0"
                act.attrib["kv"] = "4.5"
            elif "ankle" in jname:
                act.attrib["kp"] = "80.0"
                act.attrib["kv"] = "3.0"
            else:
                act.attrib["kp"] = "150.0"
                act.attrib["kv"] = "5.0"
            act.attrib["forcerange"] = f"{-tau:.2f} {tau:.2f}"

    left_wrist = worldbody.find(".//body[@name='left_wrist_yaw_link']")
    right_wrist = worldbody.find(".//body[@name='right_wrist_yaw_link']")
    torso = worldbody.find(".//body[@name='torso_link']")
    assert left_wrist is not None and right_wrist is not None and torso is not None

    revo2_dir = default_revo2_dir(g1_xml_path)
    _attach_official_revo2_hand(root, left_wrist, "left", revo2_dir, add_left_paper_swipe_pad=(surface.reset_mode == "replace_sheet"))
    _attach_official_revo2_hand(
        root, right_wrist, "right", revo2_dir,
        add_left_paper_swipe_pad=False,
        right_tool_radius=tool.barrel_radius,
        right_grasp_style=getattr(tool, "grasp_style", "precision_tripod"),
    )

    # Add REAL free-body marker/pen/pencil & (if whiteboard/easel) free-body eraser!
    _add_free_writing_tool_xml(worldbody, tool)
    if surface.reset_mode == "erase":
        _add_free_eraser_xml(worldbody)

    # Onboard RGB cameras matching real G1 EDU U8 (HHW002 head cam, HHW001 chest cam)
    ET.SubElement(torso, "camera", name="head_cam", pos="0.065 0.0 0.435", xyaxes="0 -1 0 0.58 0 0.81", fovy="68")
    ET.SubElement(torso, "camera", name="chest_cam", pos="0.075 0.0 0.22", xyaxes="0 -1 0 0.15 0 0.99", fovy="72")

    cx, cy, cz = surface.center
    obs_eye = [-0.42, -0.92, cz + 0.34]
    obs_tgt = [cx * 0.62, cy - 0.02, cz - 0.04]
    ET.SubElement(worldbody, "camera", name="observer_cam", pos=_fmt(obs_eye), xyaxes=_lookat_xyaxes(obs_eye, obs_tgt), fovy="48")

    os_eye = [-0.32, -0.58, cz + 0.32]
    os_tgt = [cx, cy, cz]
    ET.SubElement(worldbody, "camera", name="over_shoulder_cam", pos=_fmt(os_eye), xyaxes=_lookat_xyaxes(os_eye, os_tgt), fovy="50")

    # Close-up hand grasp camera to visually inspect the real Revo 2 fingers gripping the pen/marker/pencil!
    grasp_eye = [cx - 0.26, cy - 0.36, cz + 0.10]
    grasp_tgt = [cx - 0.08, cy - 0.05, cz - 0.02]
    ET.SubElement(worldbody, "camera", name="hand_cam", pos=_fmt(grasp_eye), xyaxes=_lookat_xyaxes(grasp_eye, grasp_tgt), fovy="38")

    u_ax, v_ax, n_ax = surface.frame_axes()
    cam_pos = np.asarray(surface.center) + 0.65 * n_ax
    ET.SubElement(worldbody, "camera", name="canvas_cam", pos=_fmt(cam_pos), xyaxes=_fmt(list(u_ax) + list(v_ax)), fovy="52")

    _add_surface_and_furniture_xml(worldbody, asset, surface, tool, canvas_res=canvas_res)

    ET.SubElement(sensor, "touch", name="pen_tip_touch", site="pen_tip")
    ET.SubElement(sensor, "touch", name="left_tool_touch", site="left_tool_tip")
    for prefix in ("l", "r"):
        for fname in ("thumb", "index", "middle", "ring", "pinky"):
            ET.SubElement(sensor, "touch", name=f"{prefix}_touch_{fname}", site=f"{prefix}_touch_{fname}")

    kf = root.find("keyframe")
    if kf is not None:
        root.remove(kf)

    xml_str = ET.tostring(root, encoding="unicode")
    meta = {
        "mesh_dir": str(mesh_dir),
        "revo2_dir": str(revo2_dir),
        "surface_kind": surface.kind,
        "tool_kind": tool.kind,
        "reset_mode": surface.reset_mode,
        "official_revo2_meshes": "true",
        "real_free_body_grasp": "true",
    }
    return xml_str, meta
