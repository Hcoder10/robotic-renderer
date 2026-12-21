"""RGB AprilTag board pose/size calibration & 10 Hz ink visual-servo tracker for G1 HHW002 head camera.

Works with Unitree G1 EDU U8's Abham 1080p UVC head camera (HHW002, no RealSense depth required!):
  1. Detects 4 printed AprilTag 36h11 corner tags (IDs 0=TL, 1=TR, 2=BR, 3=BL) placed on ANY
     arbitrary whiteboard, slanted easel, or loose paper desk mat.
  2. Estimates full 6-DOF surface pose (center, u_axis, v_axis, normal) AND physical dimensions
     (width_m, height_m) in the G1 pelvis frame via per-tag PnP + plane SVD.
  3. Runs a 10 Hz bird's-eye rectified ink-centroid visual-servo estimator that tracks newly
     deposited marker/pen/pencil ink vs. FK nib position — identical to the sim2real training
     loop in `G1PrecisionDrawEnv` (eliminating multi-stroke in-hand flex drift without any depth camera!).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple
import cv2
import numpy as np

from ..sim.configs import SurfaceConfig, SurfaceKind


@dataclass
class SurfacePoseEstimate:
    """Calibrated 3D writing surface pose & size in G1 pelvis frame + rectified RGB homography."""

    center_pelvis: np.ndarray  # (3,) meters in G1 pelvis frame (x forward, y left, z up)
    u_axis: np.ndarray  # (3,) unit left-to-right across board
    v_axis: np.ndarray  # (3,) unit bottom-to-top along board
    normal: np.ndarray  # (3,) unit outward normal toward robot / upward
    width_m: float
    height_m: float
    homography_img_to_canvas: np.ndarray  # (3, 3) maps camera px -> rectified canvas px
    canvas_res: Tuple[int, int]  # (W_px, H_px)
    reproj_err_mm: float = 0.0

    def to_surface_config(self, kind: SurfaceKind = "whiteboard") -> SurfaceConfig:
        """Convert live camera-estimated plane into a SurfaceConfig usable by IK/RL/corpus planners."""
        n = self.normal / max(np.linalg.norm(self.normal), 1e-8)
        # Pitch from vertical: vertical board n=(-1,0,0) -> tilt=0; flat desk n=(0,0,1) -> tilt=pi/2
        tilt = float(np.arcsin(np.clip(n[2], 0.0, 1.0)))
        # Yaw around world Z from u_axis (nominal yaw=0 has u=(0,-1,0))
        yaw = float(np.arctan2(self.u_axis[0], -self.u_axis[1]))
        return SurfaceConfig(
            kind=kind,
            width=float(np.clip(self.width_m, 0.16, 0.65)),
            height=float(np.clip(self.height_m, 0.14, 0.48)),
            center=(
                float(self.center_pelvis[0]),
                float(self.center_pelvis[1]),
                float(self.center_pelvis[2]),
            ),
            tilt_from_vertical_rad=tilt,
            yaw_rad=yaw,
        )


def default_hhw002_intrinsics(width: int = 1280, height: int = 720) -> Tuple[np.ndarray, np.ndarray]:
    """Approximate pinhole intrinsics for G1 EDU U8's Abham UVC head camera (HHW002, ~78 deg HFOV)."""
    fx = 0.78 * width
    fy = fx
    cx, cy = 0.5 * width, 0.5 * height
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)
    return K, dist


def default_head_cam_extrinsic_torso() -> np.ndarray:
    """Nominal 4x4 transform T_torso_cam for HHW002 head camera looking ~38 deg downward at hands.

    Camera optical frame: +X right, +Y down, +Z forward along optical axis.
    G1 torso frame:       +X forward, +Y left, +Z up.
    Override with a calibrated JSON file on PC2 (`--cam-extrinsic`) for sub-cm initial placement
    (the 3-point tactile touch-off routine removes any remaining plane depth/tilt offset to <0.5mm!).
    """
    pitch_down = np.deg2rad(38.0)
    # Optical +Z pitched downward from torso +X; +X -> -Y (right); +Y -> down-back
    z_cam = np.array([np.cos(pitch_down), 0.0, -np.sin(pitch_down)], dtype=np.float64)
    x_cam = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    y_cam = np.cross(z_cam, x_cam)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.column_stack([x_cam, y_cam, z_cam])
    T[:3, 3] = np.array([0.065, 0.0, 0.435], dtype=np.float64)  # ~43.5cm above torso waist joint
    return T


def _waist_fk_pelvis_to_torso(q_waist_yaw: float, q_waist_roll: float, q_waist_pitch: float) -> np.ndarray:
    """Exact G1_29 pelvis -> torso_link 4x4 rigid transform from rt/lowstate waist joints (12, 13, 14)."""
    cy, sy = np.cos(q_waist_yaw), np.sin(q_waist_yaw)
    cr, sr = np.cos(q_waist_roll), np.sin(q_waist_roll)
    cp, sp = np.cos(q_waist_pitch), np.sin(q_waist_pitch)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rz @ Rx @ Ry
    # G1_29 pelvis -> waist_pitch offset along +Z (~0.044 m)
    T[:3, 3] = np.array([0.0, 0.0, 0.044], dtype=np.float64)
    return T


class AprilTagBoardCalibrator:
    """Detects 4 AprilTag 36h11 corner markers (IDs 0..3) and recovers arbitrary board size + 6-DOF pose."""

    CORNER_IDS = (0, 1, 2, 3)  # 0=Top-Left, 1=Top-Right, 2=Bottom-Right, 3=Bottom-Left

    def __init__(
        self,
        tag_size_m: float = 0.026,
        margin_inset_m: float = 0.020,
        K: Optional[np.ndarray] = None,
        dist: Optional[np.ndarray] = None,
        T_torso_cam: Optional[np.ndarray] = None,
        canvas_res: Tuple[int, int] = (512, 384),
    ) -> None:
        self.tag_size_m = float(tag_size_m)
        self.margin_inset_m = float(margin_inset_m)
        self.K, self.dist = (K, dist) if (K is not None and dist is not None) else default_hhw002_intrinsics()
        self.T_torso_cam = T_torso_cam if T_torso_cam is not None else default_head_cam_extrinsic_torso()
        self.canvas_res = canvas_res

        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detector = cv2.aruco.ArucoDetector(aruco_dict, params)

    def detect_surface(
        self,
        bgr_frame: np.ndarray,
        waist_q: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Optional[SurfacePoseEstimate]:
        """Detect corner AprilTags (0, 1, 2, 3) in one RGB frame and return SurfacePoseEstimate or None."""
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY) if bgr_frame.ndim == 3 else bgr_frame
        corners, ids, _ = self._detector.detectMarkers(gray)
        if ids is None:
            return None

        found: Dict[int, np.ndarray] = {}
        for c, tid in zip(corners, ids.flatten()):
            tid_i = int(tid)
            if tid_i in self.CORNER_IDS:
                found[tid_i] = c.reshape(4, 2).astype(np.float64)
        if len(found) < 4:
            return None

        # Per-tag 3D center via IPPE_SQUARE solvePnP using known physical tag edge length
        hs = 0.5 * self.tag_size_m
        obj_pts = np.array([[-hs, hs, 0.0], [hs, hs, 0.0], [hs, -hs, 0.0], [-hs, -hs, 0.0]], dtype=np.float64)
        T_pelvis_cam = _waist_fk_pelvis_to_torso(*waist_q) @ self.T_torso_cam

        centers_pelvis: Dict[int, np.ndarray] = {}
        centers_px: Dict[int, np.ndarray] = {}
        for tid in self.CORNER_IDS:
            img_pts = found[tid]
            ok, rvec, tvec = cv2.solvePnP(
                obj_pts, img_pts, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
            )
            if not ok:
                return None
            p_cam = tvec.reshape(3)
            p_pelvis = (T_pelvis_cam[:3, :3] @ p_cam) + T_pelvis_cam[:3, 3]
            centers_pelvis[tid] = p_pelvis
            centers_px[tid] = np.mean(img_pts, axis=0)

        p_tl, p_tr, p_br, p_bl = centers_pelvis[0], centers_pelvis[1], centers_pelvis[2], centers_pelvis[3]
        center = 0.25 * (p_tl + p_tr + p_br + p_bl)

        u_raw = 0.5 * ((p_tr - p_tl) + (p_br - p_bl))
        v_raw = 0.5 * ((p_tl - p_bl) + (p_tr - p_br))
        span_w = float(np.linalg.norm(u_raw))
        span_h = float(np.linalg.norm(v_raw))
        if span_w < 0.12 or span_h < 0.10:
            return None

        u_ax = u_raw / span_w
        v_ax = v_raw - np.dot(v_raw, u_ax) * u_ax
        v_ax /= max(np.linalg.norm(v_ax), 1e-8)
        n_ax = np.cross(u_ax, v_ax)
        n_ax /= max(np.linalg.norm(n_ax), 1e-8)
        # Ensure normal faces toward robot (-X) or upward (+Z)
        cam_origin = T_pelvis_cam[:3, 3]
        if float(np.dot(n_ax, cam_origin - center)) < 0.0:
            n_ax = -n_ax
            v_ax = np.cross(n_ax, u_ax)

        # Plane fit residual across the 4 corners
        resid_mm = float(max(abs(np.dot(p - center, n_ax)) for p in (p_tl, p_tr, p_br, p_bl)) * 1000.0)

        # Homography from raw camera image pixels -> flat rectified canvas pixels (TL, TR, BR, BL)
        w_px, h_px = self.canvas_res
        src_quad = np.array([centers_px[0], centers_px[1], centers_px[2], centers_px[3]], dtype=np.float32)
        dst_quad = np.array([[0, 0], [w_px - 1, 0], [w_px - 1, h_px - 1], [0, h_px - 1]], dtype=np.float32)
        H, _ = cv2.findHomography(src_quad, dst_quad, method=0)
        if H is None:
            return None

        # Writable interior width/height subtracts outer tag border margin
        writable_w = max(0.14, span_w - 2.0 * self.margin_inset_m)
        writable_h = max(0.12, span_h - 2.0 * self.margin_inset_m)

        return SurfacePoseEstimate(
            center_pelvis=center,
            u_axis=u_ax,
            v_axis=v_ax,
            normal=n_ax,
            width_m=writable_w,
            height_m=writable_h,
            homography_img_to_canvas=H,
            canvas_res=self.canvas_res,
            reproj_err_mm=resid_mm,
        )


class InkVisualServoTracker:
    """10 Hz rectified RGB ink-centroid tracker matching G1PrecisionDrawEnv's visual-servo bias estimator.

    Compares the live rectified head-camera canvas against a rolling clean background snapshot inside a
    ±24 mm ROI around the current FK nib prediction `(u_fk, v_fk)` to measure true ink deposition offset
    `(du_vis, dv_vis)` caused by marker flex or slight in-hand rotation.
    """

    def __init__(
        self,
        pose: SurfacePoseEstimate,
        ema_alpha: float = 0.35,
        roi_radius_m: float = 0.024,
        diff_thresh: int = 28,
        max_bias_m: float = 0.025,
    ) -> None:
        self.pose = pose
        self.ema_alpha = float(ema_alpha)
        self.roi_radius_m = float(roi_radius_m)
        self.diff_thresh = int(diff_thresh)
        self.max_bias_m = float(max_bias_m)
        self.vis_uv_bias = np.zeros(2, dtype=np.float64)
        self._bg_gray: Optional[np.ndarray] = None
        self._prev_gray: Optional[np.ndarray] = None

    def rectify(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Warp raw HHW002 RGB frame into top-down rectified canvas view."""
        return cv2.warpPerspective(bgr_frame, self.pose.homography_img_to_canvas, self.pose.canvas_res)

    def reset_background(self, bgr_frame: np.ndarray) -> None:
        """Capture clean board background snapshot right before a drawing screen starts."""
        rect = self.rectify(bgr_frame)
        gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY) if rect.ndim == 3 else rect
        self._bg_gray = cv2.GaussianBlur(gray, (5, 5), 0)
        self._prev_gray = self._bg_gray.copy()
        self.vis_uv_bias[:] = 0.0

    def _m_to_px(self, u_m: float, v_m: float) -> Tuple[int, int]:
        w_px, h_px = self.pose.canvas_res
        px = int(np.clip(round(((u_m / max(self.pose.width_m, 1e-4)) + 0.5) * (w_px - 1)), 0, w_px - 1))
        py = int(np.clip(round((0.5 - (v_m / max(self.pose.height_m, 1e-4))) * (h_px - 1)), 0, h_px - 1))
        return px, py

    def _px_to_m(self, px: float, py: float) -> Tuple[float, float]:
        w_px, h_px = self.pose.canvas_res
        u_m = ((px / max(w_px - 1, 1)) - 0.5) * self.pose.width_m
        v_m = (0.5 - (py / max(h_px - 1, 1))) * self.pose.height_m
        return float(u_m), float(v_m)

    def update(self, bgr_frame: np.ndarray, fk_u_m: float, fk_v_m: float, pen_down: bool) -> np.ndarray:
        """Update and return 2D visual-servo offset `vis_uv_bias = [du_m, dv_m]` at ~10 Hz."""
        rect = self.rectify(bgr_frame)
        gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY) if rect.ndim == 3 else rect
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        if self._bg_gray is None or self._prev_gray is None:
            self._bg_gray = blur.copy()
            self._prev_gray = blur.copy()
            return self.vis_uv_bias.copy()

        if pen_down:
            # Newly darkened ink pixels relative to previous 10 Hz frame (filters out hand/marker shadow via ROI!)
            delta_dark = cv2.subtract(self._prev_gray, blur)
            cx, cy = self._m_to_px(fk_u_m + self.vis_uv_bias[0], fk_v_m + self.vis_uv_bias[1])
            px_per_m = 0.5 * (
                self.pose.canvas_res[0] / max(self.pose.width_m, 1e-4)
                + self.pose.canvas_res[1] / max(self.pose.height_m, 1e-4)
            )
            r_px = max(8, int(round(self.roi_radius_m * px_per_m)))
            w_px, h_px = self.pose.canvas_res
            x0, x1 = max(0, cx - r_px), min(w_px, cx + r_px + 1)
            y0, y1 = max(0, cy - r_px), min(h_px, cy + r_px + 1)

            roi = delta_dark[y0:y1, x0:x1]
            ys, xs = np.where(roi >= self.diff_thresh)
            # Only trust compact freshly-drawn ink patch (6..600 px; rejects large hand occlusions!)
            if 6 <= len(xs) <= 600:
                ink_px = float(x0 + np.mean(xs))
                ink_py = float(y0 + np.mean(ys))
                ink_u, ink_v = self._px_to_m(ink_px, ink_py)
                obs_bias = np.array([ink_u - fk_u_m, ink_v - fk_v_m], dtype=np.float64)
                if float(np.linalg.norm(obs_bias)) <= self.max_bias_m:
                    self.vis_uv_bias = np.clip(
                        (1.0 - self.ema_alpha) * self.vis_uv_bias + self.ema_alpha * obs_bias,
                        -self.max_bias_m,
                        self.max_bias_m,
                    )

        self._prev_gray = blur
        return self.vis_uv_bias.copy()


def generate_printable_apriltag_sheet(out_png: Path, tag_size_px: int = 320) -> Path:
    """Save a crisp printable PNG containing the 4 AprilTag 36h11 corner markers (IDs 0, 1, 2, 3).

    Print at 100% scale (~26 mm per tag), cut out, and tape onto the 4 corners of ANY whiteboard,
    easel, or paper writing mat so G1's HHW002 head camera auto-detects board size, angle & height!
    """
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    pad = 80
    cell = tag_size_px + 2 * pad
    sheet = np.full((cell * 2 + 80, cell * 2, 3), 255, dtype=np.uint8)
    labels = ["ID 0: TOP-LEFT", "ID 1: TOP-RIGHT", "ID 3: BOTTOM-LEFT", "ID 2: BOTTOM-RIGHT"]
    ids_grid = [0, 1, 3, 2]
    for idx, (tid, lbl) in enumerate(zip(ids_grid, labels)):
        r, c = divmod(idx, 2)
        tag = cv2.aruco.generateImageMarker(aruco_dict, tid, tag_size_px)
        y0 = 60 + r * cell + pad
        x0 = c * cell + pad
        sheet[y0 : y0 + tag_size_px, x0 : x0 + tag_size_px] = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)
        cv2.putText(sheet, lbl, (x0, y0 - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(
        sheet,
        "Burn The Chat G1 - Tape onto 4 board corners (26mm tags)",
        (40, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.74,
        (20, 40, 140),
        2,
        cv2.LINE_AA,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), sheet)
    return out_png
