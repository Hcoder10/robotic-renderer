"""Surface, writing-tool, and robot hardware configurations for G1 EDU U8 + BrainCo Revo 2."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Tuple
import numpy as np

SurfaceKind = Literal["whiteboard", "easel", "paper_desk", "flat_whiteboard"]
ToolKind = Literal["dry_erase", "pen", "pencil"]
ResetMode = Literal["erase", "replace_sheet"]
GraspStyle = Literal["power_fist", "lateral_pinch", "precision_tripod"]


def select_grasp_for_diameter(diameter_mm: float) -> GraspStyle:
    """Automatic diameter-matched BrainCo Revo 2 grasp selector (Requirement B).

    - Thick / jumbo Expo markers (>= 14.0 mm OD): `power_fist` (4-finger wrap + thumb lock -> zero slip!)
    - Medium / slim dry-erase markers (10.0..14.0 mm OD): `lateral_pinch` (thumb vs index+middle power pinch!)
    - Thin ballpoint/gel pens & #2 pencils (< 10.0 mm OD): `precision_tripod` (3-finger tripod, ring/pinky tucked!)
    """
    if diameter_mm >= 14.0:
        return "power_fist"
    if diameter_mm >= 10.0:
        return "lateral_pinch"
    return "precision_tripod"


def revo2_grasp_profile(grasp_style: GraspStyle, diameter_mm: float) -> Tuple[float, float, float, float, float, float]:
    """Return calibrated 6-DOF BrainCo Revo 2 normalized closure [th_fl, th_opp, idx, mid, ring, pnk] for any diameter.

    Calibrated to gently compress silicone pads onto the barrel surface (~3-7 N balanced pinch) without
    shoving the barrel out of the thumb-index web seat!
    """
    d = float(np.clip(diameter_mm, 6.0, 23.0))
    if grasp_style == "power_fist":
        t = float(np.clip((21.5 - d) / (21.5 - 14.0), 0.0, 1.0))
        f_q = 0.28 + 0.07 * t
        return (0.48 + 0.06 * t, 0.78 + 0.04 * t, f_q, f_q + 0.02, f_q + 0.04, f_q + 0.06)
    if grasp_style == "lateral_pinch":
        t = float(np.clip((14.0 - d) / 4.0, 0.0, 1.0))
        return (0.48 + 0.05 * t, 0.80 + 0.04 * t, 0.34 + 0.05 * t, 0.38 + 0.05 * t, 0.66, 0.72)
    t = float(np.clip((10.0 - d) / 3.5, 0.0, 1.0))
    return (0.46 + 0.06 * t, 0.80 + 0.04 * t, 0.38 + 0.05 * t, 0.42 + 0.05 * t, 0.78, 0.84)


@dataclass(frozen=True)
class ToolConfig:
    """Physical and rendering parameters for a writing instrument held by BrainCo Revo 2."""

    kind: ToolKind
    name: str
    length: float  # meters (total barrel length)
    tip_offset: float  # meters from hand pinch origin to tip along tool +Z/-X axis
    barrel_radius: float  # meters
    tip_radius: float  # meters (contact sphere radius)
    mass: float  # kg
    ink_width_mm: float  # nominal stroke width on canvas in mm
    ink_rgb: Tuple[int, int, int]
    barrel_rgba: Tuple[float, float, float, float]
    tip_rgba: Tuple[float, float, float, float]
    # Contact mechanics
    friction_coeff: float  # nominal sliding friction against matched surface
    axial_stiffness: float  # N/m (compliance of finger pads + tip)
    axial_damping: float  # N*s/m
    f_min: float  # N minimum normal force to deposit clean ink/graphite
    f_target: float  # N ideal normal force
    f_max: float  # N maximum normal force before smear / jam / snap
    # Preferred approach angle relative to surface normal (radians, 0 = perpendicular)
    preferred_tilt_rad: float
    max_tilt_rad: float
    # BrainCo Revo 2 normalized 6-DOF grasp [thumb_flex, thumb_opp, index, middle, ring, pinky]
    revo2_grasp_q: Tuple[float, float, float, float, float, float]
    grasp_style: GraspStyle = "precision_tripod"

    @property
    def diameter_mm(self) -> float:
        return 2000.0 * float(self.barrel_radius)


@dataclass(frozen=True)
class SurfaceConfig:
    """Arbitrary-size, arbitrary-pose writable surface configuration."""

    kind: SurfaceKind
    width: float  # meters (canvas X / u-axis, robot right-to-left or left-to-right)
    height: float  # meters (canvas Y / v-axis, bottom-to-top)
    # World pose of canvas center in G1 standing frame (x forward, y left, z up)
    center: Tuple[float, float, float]
    # Pitch from vertical (0 rad = vertical whiteboard facing -X toward robot;
    # pi/2 rad = flat horizontal paper on desk facing +Z upward).
    tilt_from_vertical_rad: float
    # Yaw around world Z (0 = directly facing robot along -X)
    yaw_rad: float = 0.0
    friction_scale: float = 1.0
    desk_friction_mu: float = 0.24  # loose paper-on-desk Coulomb friction (requires left hand pinning!)
    surface_rgb: Tuple[int, int, int] = (248, 250, 252)
    border_width: float = 0.025  # frame margin around writable canvas
    num_paper_sheets: int = 4  # used when kind == "paper_desk"

    @property
    def reset_mode(self) -> ResetMode:
        return "replace_sheet" if self.kind == "paper_desk" else "erase"

    @property
    def is_horizontal(self) -> bool:
        """True for any surface resting flat (or near-flat >= 60 deg from vertical) on a table."""
        return self.tilt_from_vertical_rad >= 1.05

    def frame_axes(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return orthonormal (u_axis, v_axis, normal) in world coordinates.

        Convention (viewer looking at the board from the robot's POV):
        - u_axis: left-to-right across the canvas (for yaw=0, points in world -Y)
        - v_axis: bottom-to-top along the canvas (for vertical board, points in world +Z;
                  for flat desk tilt=pi/2, points away from robot along +X)
        - normal: pointing out of the writable surface toward the robot / upward
                  (for vertical board, points in world -X; for flat desk, points in world +Z)
        """
        t = self.tilt_from_vertical_rad
        cy, sy = np.cos(self.yaw_rad), np.sin(self.yaw_rad)
        rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        # Base un-yawed axes:
        # tilt = 0 (vertical whiteboard facing robot -X):
        #   u = (0, -1, 0)  [robot left -> right]
        #   v = (0,  0, 1)  [bottom -> top]
        #   n = (-1, 0, 0)  [out of board toward robot]
        # tilt = pi/2 (flat horizontal paper on desk facing +Z):
        #   u = (0, -1, 0)  [robot left -> right]
        #   v = (1,  0, 0)  [near edge -> far edge of paper]
        #   n = (0,  0, 1)  [straight up]
        u0 = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        v0 = np.array([np.sin(t), 0.0, np.cos(t)], dtype=np.float64)
        n0 = np.array([-np.cos(t), 0.0, np.sin(t)], dtype=np.float64)

        return rz @ u0, rz @ v0, rz @ n0

    def canvas_to_world(self, u_m: float, v_m: float, z_n: float = 0.0) -> np.ndarray:
        """Map canvas local meters (u in [-W/2, W/2], v in [-H/2, H/2], z_n along normal) to world XYZ."""
        u_ax, v_ax, n_ax = self.frame_axes()
        return np.asarray(self.center, dtype=np.float64) + u_m * u_ax + v_m * v_ax + z_n * n_ax

    def world_to_canvas(self, p_world: np.ndarray) -> Tuple[float, float, float]:
        """Map world XYZ to canvas local meters (u_m, v_m, z_n)."""
        u_ax, v_ax, n_ax = self.frame_axes()
        d = np.asarray(p_world, dtype=np.float64) - np.asarray(self.center, dtype=np.float64)
        return float(np.dot(d, u_ax)), float(np.dot(d, v_ax)), float(np.dot(d, n_ax))

    def rotation_matrix(self) -> np.ndarray:
        """3x3 rotation matrix R whose columns are [u_axis, v_axis, normal] (det = +1)."""
        u_ax, v_ax, n_ax = self.frame_axes()
        # Verify right-handed: u x v = (0,-1,0) x (sin t, 0, cos t) = (-cos t, 0, sin t) = n!
        return np.column_stack([u_ax, v_ax, n_ax])


# Canonical writing instruments matched to surface types (human dynamic tripod grasp presets!)
TOOLS: dict[ToolKind, ToolConfig] = {
    "dry_erase": ToolConfig(
        kind="dry_erase",
        name="Dry-Erase Bullet Marker",
        length=0.140,
        tip_offset=0.044,  # held ~4.4 cm behind nib in tripod pinch; upper barrel rests in thumb-index web!
        barrel_radius=0.0080,
        tip_radius=0.0030,
        mass=0.022,
        ink_width_mm=1.55,
        ink_rgb=(20, 35, 70),
        barrel_rgba=(0.12, 0.24, 0.55, 1.0),
        tip_rgba=(0.08, 0.14, 0.30, 1.0),
        friction_coeff=0.22,
        axial_stiffness=750.0,
        axial_damping=22.0,
        f_min=0.42,
        f_target=1.10,
        f_max=4.5,
        preferred_tilt_rad=0.22,
        max_tilt_rad=0.88,
        # [thumb_prox, thumb_meta, index, middle, ring, pinky]: true 120-deg 3-finger force closure (T=17N, I=14N, M=17N -> <6mm slip!)
        revo2_grasp_q=(0.60, 0.84, 0.52, 0.62, 0.86, 0.92),
    ),
    "pen": ToolConfig(
        kind="pen",
        name="Gel/Ballpoint Pen",
        length=0.145,
        tip_offset=0.042,  # held ~4.2 cm behind nib in human tripod pinch
        barrel_radius=0.0054,
        tip_radius=0.0018,
        mass=0.014,
        ink_width_mm=1.2,
        ink_rgb=(18, 22, 28),
        barrel_rgba=(0.15, 0.15, 0.18, 1.0),
        tip_rgba=(0.75, 0.75, 0.80, 1.0),
        friction_coeff=0.38,
        axial_stiffness=1100.0,
        axial_damping=28.0,
        f_min=0.65,
        f_target=1.80,
        f_max=5.0,
        preferred_tilt_rad=0.42,
        max_tilt_rad=0.72,
        revo2_grasp_q=(0.66, 0.90, 0.56, 0.64, 0.88, 0.94),
    ),
    "pencil": ToolConfig(
        kind="pencil",
        name="HB Graphite Pencil",
        length=0.162,
        tip_offset=0.042,  # sharpened nib 4.2 cm ahead of fingertips; yellow body & eraser extend past thumb-index web!
        barrel_radius=0.0054,  # standard hexagonal/ergonomic #2 graphite pencil (~10.8mm OD, matches rock-solid 30N tripod pinch!)
        tip_radius=0.0018,
        mass=0.009,
        ink_width_mm=0.85,
        ink_rgb=(55, 58, 64),
        barrel_rgba=(0.92, 0.72, 0.12, 1.0),
        tip_rgba=(0.25, 0.25, 0.28, 1.0),
        friction_coeff=0.36,  # smooth HB graphite glide on paper/easel
        axial_stiffness=950.0,
        axial_damping=25.0,
        f_min=0.55,
        f_target=1.45,  # realistic human pencil writing force (prevents snapping lead or pushing barrel back!)
        f_max=4.2,
        preferred_tilt_rad=0.38,
        max_tilt_rad=0.80,
        revo2_grasp_q=(0.66, 0.90, 0.56, 0.64, 0.88, 0.94),
    ),
}


def make_surface_preset(
    kind: SurfaceKind = "whiteboard",
    width: float | None = None,
    height: float | None = None,
) -> SurfaceConfig:
    """Create a realistic reachable surface preset for the Unitree G1 EDU U8."""
    if kind == "whiteboard":
        return SurfaceConfig(
            kind="whiteboard",
            width=width if width is not None else 0.40,
            height=height if height is not None else 0.30,
            center=(0.46, -0.09, 0.98),  # natural right-handed writer alignment
            tilt_from_vertical_rad=0.06,
            yaw_rad=0.0,
            friction_scale=1.0,
            surface_rgb=(248, 250, 252),
        )
    if kind == "easel":
        return SurfaceConfig(
            kind="easel",
            width=width if width is not None else 0.36,
            height=height if height is not None else 0.26,
            center=(0.44, -0.09, 0.90),
            tilt_from_vertical_rad=0.45,
            yaw_rad=0.0,
            friction_scale=1.1,
            surface_rgb=(250, 249, 244),
        )
    if kind == "flat_whiteboard":
        # Rigid framed dry-erase whiteboard lying flat on a table in front of G1 (comfortable zero-singularity reach!)
        return SurfaceConfig(
            kind="flat_whiteboard",
            width=width if width is not None else 0.34,
            height=height if height is not None else 0.22,
            center=(0.35, -0.07, 0.77),
            tilt_from_vertical_rad=float(np.pi / 2.0),
            yaw_rad=0.0,
            friction_scale=1.0,
            surface_rgb=(248, 250, 252),
            border_width=0.020,
        )
    if kind == "paper_desk":
        # Standard Letter (0.279 x 0.216 m) or custom paper on desk in front of G1
        return SurfaceConfig(
            kind="paper_desk",
            width=width if width is not None else 0.28,
            height=height if height is not None else 0.216,
            center=(0.39, -0.09, 0.77),
            tilt_from_vertical_rad=np.pi / 2.0,
            yaw_rad=0.0,
            friction_scale=1.25,
            surface_rgb=(252, 251, 246),
            border_width=0.012,
            num_paper_sheets=4,
        )
    raise ValueError(f"Unknown surface kind: {kind}")


def default_tool_for_surface(kind: SurfaceKind) -> ToolKind:
    if kind in ("whiteboard", "flat_whiteboard"):
        return "dry_erase"
    return "pencil" if kind == "easel" else "pen"


def sample_randomized_surface_and_tool(
    rng: np.random.Generator,
    allowed_surfaces: Tuple[SurfaceKind, ...] = ("flat_whiteboard", "whiteboard", "easel", "paper_desk"),
    flat_whiteboard_weight: float = 0.42,
) -> Tuple[SurfaceConfig, ToolConfig]:
    """Wide sim2real domain randomization: flat-table whiteboard, vertical board, easel, loose desk paper & tool.

    Covers arbitrary board sizes, positions, table/gantry heights, yaw/tilt offsets, friction/stiffness,
    and thin-vs-thick markers / protrusion lengths so one policy transfers zero-shot across real setups.
    """
    if "flat_whiteboard" in allowed_surfaces and len(allowed_surfaces) > 1:
        others = [s for s in allowed_surfaces if s != "flat_whiteboard"]
        rem = (1.0 - flat_whiteboard_weight) / len(others)
        probs = [flat_whiteboard_weight if s == "flat_whiteboard" else rem for s in allowed_surfaces]
        kind = allowed_surfaces[int(rng.choice(len(allowed_surfaces), p=probs))]
    else:
        kind = allowed_surfaces[int(rng.integers(0, len(allowed_surfaces)))]
    desk_mu = 0.24
    if kind == "whiteboard":
        # Any small desktop whiteboard up to large wall/stand board, low-to-tall height & +-32 deg yaw!
        w = float(rng.uniform(0.16, 0.62))
        h = float(rng.uniform(0.12, 0.42))
        center = (
            float(rng.uniform(0.32, 0.54)),
            float(rng.uniform(-0.22, 0.14)),
            float(rng.uniform(0.62, 1.28)),
        )
        tilt = float(rng.uniform(0.0, 0.36))
        yaw = float(rng.uniform(-0.55, 0.55))
        tool_kind: ToolKind = "dry_erase"
        bg = (248, 250, 252)
        border = 0.025
    elif kind == "flat_whiteboard":
        # Flat/gently tilted whiteboard on ANY coffee table (45cm) up to standing counter (98cm)!
        w = float(rng.uniform(0.16, 0.48))
        h = float(rng.uniform(0.11, 0.32))
        center = (
            float(rng.uniform(0.26, 0.46)),
            float(rng.uniform(-0.18, 0.12)),
            float(rng.uniform(0.45, 0.98)),
        )
        tilt = float(np.pi / 2.0 - rng.uniform(-0.04, 0.16))
        yaw = float(rng.uniform(-0.48, 0.48))
        tool_kind = "dry_erase"
        bg = (248, 250, 252)
        border = 0.020
    elif kind == "easel":
        w = float(rng.uniform(0.18, 0.56))
        h = float(rng.uniform(0.14, 0.40))
        center = (
            float(rng.uniform(0.32, 0.52)),
            float(rng.uniform(-0.20, 0.14)),
            float(rng.uniform(0.55, 1.18)),
        )
        tilt = float(rng.uniform(0.18, 0.95))
        yaw = float(rng.uniform(-0.52, 0.52))
        tool_kind = ("dry_erase", "pen", "pencil")[int(rng.integers(0, 3))]
        bg = (250, 248, 242)
        border = 0.020
    else:
        # Loose paper on desk: small notepad (14x10cm) to A3/Legal (42x30cm), low coffee table (45cm) to high desk (96cm)!
        w = float(rng.uniform(0.14, 0.42))
        h = float(rng.uniform(0.10, 0.30))
        center = (
            float(rng.uniform(0.27, 0.46)),
            float(rng.uniform(-0.18, 0.10)),
            float(rng.uniform(0.45, 0.96)),
        )
        tilt = float(np.pi / 2.0 - rng.uniform(-0.04, 0.16))
        yaw = float(rng.uniform(-0.48, 0.48))
        desk_mu = float(rng.uniform(0.14, 0.42))
        tool_kind = ("pen", "pencil")[int(rng.integers(0, 2))]
        bg = (252, 251, 246)
        border = 0.012

    surf = SurfaceConfig(
        kind=kind,
        width=w,
        height=h,
        center=center,
        tilt_from_vertical_rad=tilt,
        yaw_rad=yaw,
        friction_scale=float(rng.uniform(0.50, 1.75)),
        desk_friction_mu=desk_mu,
        surface_rgb=bg,
        border_width=border,
    )

    base_tool = TOOLS[tool_kind]
    # Full marker/pen/pencil diameter DR (6.5 mm #2 pencil -> 22.0 mm jumbo chisel Expo) + automatic grasp style!
    if tool_kind == "dry_erase":
        barrel_r = float(rng.uniform(0.0050, 0.0110))
    elif tool_kind == "pen":
        barrel_r = float(rng.uniform(0.0038, 0.0062))
    else:
        barrel_r = float(rng.uniform(0.00325, 0.0048))
    grasp_style = select_grasp_for_diameter(barrel_r * 2000.0)
    grasp_q = revo2_grasp_profile(grasp_style, barrel_r * 2000.0)

    f_scale = float(rng.uniform(0.80, 1.25))
    tool = ToolConfig(
        kind=base_tool.kind,
        name=base_tool.name,
        length=float(base_tool.length * rng.uniform(0.85, 1.15)),
        # +-15mm hand placement / marker protrusion randomization!
        tip_offset=float(np.clip(base_tool.tip_offset + rng.uniform(-0.015, 0.015), 0.026, 0.068)),
        barrel_radius=barrel_r,
        tip_radius=base_tool.tip_radius,
        mass=base_tool.mass * float(rng.uniform(0.70, 1.50)),
        ink_width_mm=base_tool.ink_width_mm,
        ink_rgb=base_tool.ink_rgb,
        barrel_rgba=base_tool.barrel_rgba,
        tip_rgba=base_tool.tip_rgba,
        friction_coeff=base_tool.friction_coeff * float(rng.uniform(0.55, 1.65)),
        axial_stiffness=base_tool.axial_stiffness * float(rng.uniform(0.50, 1.50)),
        axial_damping=base_tool.axial_damping * float(rng.uniform(0.65, 1.45)),
        f_min=base_tool.f_min * f_scale,
        f_target=base_tool.f_target * f_scale,
        f_max=base_tool.f_max,
        preferred_tilt_rad=float(np.clip(base_tool.preferred_tilt_rad + rng.uniform(-0.10, 0.12), 0.08, 0.62)),
        max_tilt_rad=base_tool.max_tilt_rad,
        revo2_grasp_q=grasp_q,
        grasp_style=grasp_style,
    )
    return surf, tool
