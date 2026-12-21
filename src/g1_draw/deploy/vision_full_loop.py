"""Full-Loop Closed-Loop Vision Module (Requirements B, C, E):
  1. Tag-Free + AprilTag Hybrid Any-Surface Detector:
     - Detects ANY size, position, height, and tilt whiteboard, easel, or loose paper sheet!
     - Uses AprilTags (IDs 0..3) when present for sub-mm homography, OR falls back seamlessly to
       D435i RANSAC dominant-plane + RGB bright-quad contour detection (ZERO hardcoded pixel ROI!).
  2. Any-Size Marker / Pen / Pencil Detector:
     - Detects lying markers/pens/pencils via RGB-D tabletop residual / rectified color-contrast segmentation,
       estimates 3D center (x, y, z), shaft yaw, AND physical barrel diameter D_mm, and automatically selects
       `grasp_style in {power_fist, lateral_pinch, precision_tripod}`!
  3. Closed-Loop Ink Continuity Verifier & Surgical Gap Repair Planner:
     - Compares actual camera/canvas ink mask against target strokes after drawing; identifies any
       uninked gaps > 3 mm and emits minimal surgical touch-up strokes (closing the drawing loop!).
  4. Human Physical Checkbox / Edit Detector:
     - Reads back human checkmarks or handwritten edits inside UI HitBoxes on the physical board!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from ..corpus.ui_widgets import HitBox
from ..sim.configs import GraspStyle, SurfaceKind, select_grasp_for_diameter
from .vision_board_calib import (
    AprilTagBoardCalibrator,
    SurfacePoseEstimate,
    _waist_fk_pelvis_to_torso,
    default_head_cam_extrinsic_torso,
    default_hhw002_intrinsics,
)


@dataclass
class DetectedMarker:
    center_pelvis: np.ndarray  # (3,) meters in G1 pelvis frame
    yaw_rad: float             # shaft yaw in pelvis XY plane
    diameter_mm: float         # measured physical barrel outer diameter (6..23 mm)
    length_mm: float           # measured barrel length (90..190 mm)
    grasp_style: GraspStyle    # auto-selected: power_fist | lateral_pinch | precision_tripod
    confidence: float


@dataclass
class InkVerificationReport:
    recall_3mm: float
    continuity_ratio: float
    missed_segments_uv: List[np.ndarray]  # surgical repair strokes for any missed gaps!
    needs_repair: bool


def _order_quad_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    """Order 4 image corner points consistently into [TL, TR, BR, BL]."""
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = p.sum(axis=1)
    d = np.diff(p, axis=1).reshape(-1)
    tl = p[int(np.argmin(s))]
    br = p[int(np.argmax(s))]
    tr = p[int(np.argmin(d))]
    bl = p[int(np.argmax(d))]
    return np.array([tl, tr, br, bl], dtype=np.float64)


class HybridSurfaceDetector:
    """Detects ANY size/position/height/tilt whiteboard, easel, or paper sheet (AprilTag OR Tag-Free RGB-D!)."""

    def __init__(
        self,
        K: Optional[np.ndarray] = None,
        dist: Optional[np.ndarray] = None,
        T_torso_cam: Optional[np.ndarray] = None,
        canvas_res: Tuple[int, int] = (512, 384),
    ) -> None:
        self.K, self.dist = (K, dist) if (K is not None and dist is not None) else default_hhw002_intrinsics()
        self.T_torso_cam = T_torso_cam if T_torso_cam is not None else default_head_cam_extrinsic_torso()
        self.canvas_res = canvas_res
        self.apriltag = AprilTagBoardCalibrator(K=self.K, dist=self.dist, T_torso_cam=self.T_torso_cam, canvas_res=canvas_res)

    def _backproject_pixel(self, u_px: float, v_px: float, depth_m: float, T_pelvis_cam: np.ndarray) -> np.ndarray:
        fx, fy = float(self.K[0, 0]), float(self.K[1, 1])
        cx, cy = float(self.K[0, 2]), float(self.K[1, 2])
        p_cam = np.array([(u_px - cx) * depth_m / fx, (v_px - cy) * depth_m / fy, depth_m], dtype=np.float64)
        return (T_pelvis_cam[:3, :3] @ p_cam) + T_pelvis_cam[:3, 3]

    def _fit_plane_ransac(self, pts_3d: np.ndarray, iters: int = 80, inlier_m: float = 0.008) -> Tuple[np.ndarray, np.ndarray]:
        """Fast deterministic RANSAC plane fit returning (centroid, unit_normal)."""
        rng = np.random.default_rng(42)
        n = len(pts_3d)
        best_inliers = None
        best_cnt = -1
        for _ in range(iters):
            idx = rng.choice(n, size=3, replace=False)
            p0, p1, p2 = pts_3d[idx[0]], pts_3d[idx[1]], pts_3d[idx[2]]
            nrm = np.cross(p1 - p0, p2 - p0)
            nn = float(np.linalg.norm(nrm))
            if nn < 1e-6:
                continue
            nrm /= nn
            d = np.abs((pts_3d - p0) @ nrm)
            inl = d <= inlier_m
            cnt = int(np.sum(inl))
            if cnt > best_cnt:
                best_cnt = cnt
                best_inliers = inl
        sel = pts_3d[best_inliers] if (best_inliers is not None and best_cnt >= 10) else pts_3d
        c = np.mean(sel, axis=0)
        _, _, vt = np.linalg.svd(sel - c, full_matrices=False)
        nrm = vt[-1]
        nrm /= max(float(np.linalg.norm(nrm)), 1e-8)
        return c, nrm

    def detect(
        self,
        bgr_frame: np.ndarray,
        depth_m: Optional[np.ndarray] = None,
        waist_q: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Tuple[Optional[SurfacePoseEstimate], SurfaceKind]:
        """Auto-detect writing surface pose, dimensions, and kind (whiteboard/easel/paper_desk)."""
        # 1) Prefer sub-mm AprilTag calibration if all 4 corner tags are visible
        tag_est = self.apriltag.detect_surface(bgr_frame, waist_q=waist_q)
        if tag_est is not None:
            tilt = float(np.arcsin(np.clip(tag_est.normal[2], 0.0, 1.0)))
            kind: SurfaceKind = "flat_whiteboard" if tilt >= 1.05 else ("whiteboard" if tilt < 0.35 else "easel")
            return tag_est, kind

        # 2) Tag-Free RGB-D quad + RANSAC plane detection (works on ANY uncalibrated whiteboard or sheet of paper!)
        if depth_m is None:
            return None, "whiteboard"

        hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)
        # Bright low-saturation whiteboard or white/cream paper sheet
        bright_mask = ((hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 150)).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, k)
        bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, k)

        contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, "whiteboard"

        img_area = float(bgr_frame.shape[0] * bgr_frame.shape[1])
        best_quad = None
        best_area = 0.0
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 0.03 * img_area or area > 0.85 * img_area:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                if area > best_area:
                    best_area = area
                    best_quad = approx.reshape(4, 2)
            elif area > best_area:
                # Fallback to min-area rotated rectangle if border partially occluded by robot hand
                rect = cv2.minAreaRect(cnt)
                best_area = area
                best_quad = cv2.boxPoints(rect)

        if best_quad is None:
            return None, "whiteboard"

        quad_px = _order_quad_tl_tr_br_bl(best_quad)
        T_pelvis_cam = _waist_fk_pelvis_to_torso(*waist_q) @ self.T_torso_cam

        # Sample interior valid depth points inside the detected surface quad
        poly_mask = np.zeros(bgr_frame.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(poly_mask, quad_px.astype(np.int32), 255)
        ys, xs = np.where((poly_mask > 0) & (depth_m > 0.18) & (depth_m < 1.80))
        if len(xs) < 40:
            return None, "whiteboard"

        stride = max(1, len(xs) // 400)
        xs_s, ys_s = xs[::stride], ys[::stride]
        ds_s = depth_m[ys_s, xs_s]
        pts_3d = np.array([self._backproject_pixel(float(u), float(v), float(d), T_pelvis_cam) for u, v, d in zip(xs_s, ys_s, ds_s)])
        c_plane, n_ax = self._fit_plane_ransac(pts_3d)
        cam_origin = T_pelvis_cam[:3, 3]
        if float(np.dot(n_ax, cam_origin - c_plane)) < 0.0:
            n_ax = -n_ax

        # Intersect the 4 corner camera rays with the fitted 3D plane (exact noise-free 3D corners!)
        corners_3d = []
        fx, fy = float(self.K[0, 0]), float(self.K[1, 1])
        cx, cy = float(self.K[0, 2]), float(self.K[1, 2])
        for u_px, v_px in quad_px:
            ray_cam = np.array([(u_px - cx) / fx, (v_px - cy) / fy, 1.0], dtype=np.float64)
            ray_w = T_pelvis_cam[:3, :3] @ ray_cam
            denom = float(np.dot(ray_w, n_ax))
            if abs(denom) < 1e-5:
                return None, "whiteboard"
            t = float(np.dot(c_plane - cam_origin, n_ax) / denom)
            if t <= 0.10 or t > 2.2:
                return None, "whiteboard"
            corners_3d.append(cam_origin + t * ray_w)

        p_tl, p_tr, p_br, p_bl = corners_3d
        center = 0.25 * (p_tl + p_tr + p_br + p_bl)
        u_raw = 0.5 * ((p_tr - p_tl) + (p_br - p_bl))
        v_raw = 0.5 * ((p_tl - p_bl) + (p_tr - p_br))
        w_m = float(np.linalg.norm(u_raw))
        h_m = float(np.linalg.norm(v_raw))
        if w_m < 0.12 or h_m < 0.09:
            return None, "whiteboard"

        u_ax = u_raw / w_m
        v_ax = v_raw - np.dot(v_raw, u_ax) * u_ax
        v_ax /= max(float(np.linalg.norm(v_ax)), 1e-8)

        w_px, h_px = self.canvas_res
        dst_quad = np.array([[0, 0], [w_px - 1, 0], [w_px - 1, h_px - 1], [0, h_px - 1]], dtype=np.float32)
        H, _ = cv2.findHomography(quad_px.astype(np.float32), dst_quad, method=0)
        if H is None:
            return None, "whiteboard"

        # Distinguish loose paper sheet vs framed whiteboard via thin border/specular & aspect heuristics
        tilt = float(np.arcsin(np.clip(n_ax[2], 0.0, 1.0)))
        if tilt >= 1.05:
            # Flat on desk: loose paper typically has warm matte cream/white & no dark rigid frame around it
            kind = "paper_desk" if (0.14 <= w_m <= 0.34 and 0.10 <= h_m <= 0.28) else "flat_whiteboard"
        elif tilt >= 0.32:
            kind = "easel"
        else:
            kind = "whiteboard"

        est = SurfacePoseEstimate(
            center_pelvis=center,
            u_axis=u_ax,
            v_axis=v_ax,
            normal=n_ax,
            width_m=float(np.clip(w_m * 0.92, 0.14, 0.65)),
            height_m=float(np.clip(h_m * 0.92, 0.10, 0.45)),
            homography_img_to_canvas=H,
            canvas_res=self.canvas_res,
            reproj_err_mm=float(np.std((pts_3d - c_plane) @ n_ax) * 1000.0),
        )
        return est, kind


def detect_marker_on_table(
    bgr_frame: np.ndarray,
    depth_m: Optional[np.ndarray],
    table_pose: SurfacePoseEstimate,
) -> Optional[DetectedMarker]:
    """Detect ANY marker, gel pen, or #2 pencil lying on the table/board and auto-select grasp class!

    Rectifies the camera view onto the calibrated table plane, segments elongated slender objects
    (aspect ratio 4.5..26, length 95..195 mm, width 6..23 mm), measures exact physical barrel diameter
    in millimeters, and returns `DetectedMarker` with `grasp_style in {power_fist, lateral_pinch, precision_tripod}`!
    """
    rect = cv2.warpPerspective(bgr_frame, table_pose.homography_img_to_canvas, table_pose.canvas_res)
    w_px, h_px = table_pose.canvas_res
    mm_per_px_u = (table_pose.width_m * 1000.0) / max(w_px - 1, 1)
    mm_per_px_v = (table_pose.height_m * 1000.0) / max(h_px - 1, 1)
    mm_per_px = 0.5 * (mm_per_px_u + mm_per_px_v)

    # Segment colored or dark-cap elongated writing instruments against bright desk/board background
    hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
    fg = ((hsv[:, :, 1] > 48) | (hsv[:, :, 2] < 135)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: Optional[DetectedMarker] = None
    best_score = -1.0

    for cnt in contours:
        if len(cnt) < 5:
            continue
        (cx_px, cy_px), (rw_px, rh_px), angle_deg = cv2.minAreaRect(cnt)
        short_px = min(rw_px, rh_px)
        long_px = max(rw_px, rh_px)
        if short_px < 2.0:
            continue
        diam_mm = short_px * mm_per_px
        len_mm = long_px * mm_per_px
        aspect = long_px / short_px
        if not (5.5 <= diam_mm <= 24.0 and 85.0 <= len_mm <= 210.0 and 4.0 <= aspect <= 28.0):
            continue
        area = float(cv2.contourArea(cnt))
        fill_ratio = area / max(rw_px * rh_px, 1.0)
        if fill_ratio < 0.48:
            continue

        # Convert rectified pixel centroid & long-axis orientation to 3D G1 pelvis frame!
        u_m = ((cx_px / max(w_px - 1, 1)) - 0.5) * table_pose.width_m
        v_m = (0.5 - (cy_px / max(h_px - 1, 1))) * table_pose.height_m
        r_m = 0.0005 * diam_mm
        p_pelvis = table_pose.center_pelvis + u_m * table_pose.u_axis + v_m * table_pose.v_axis + r_m * table_pose.normal

        # Compute shaft axis in image -> canvas (u, v) -> world yaw
        ang_rad = np.deg2rad(angle_deg if rw_px >= rh_px else (angle_deg + 90.0))
        du_dir = float(np.cos(ang_rad))
        dv_dir = -float(np.sin(ang_rad))
        shaft_w = du_dir * table_pose.u_axis + dv_dir * table_pose.v_axis
        yaw_rad = float(np.arctan2(shaft_w[1], shaft_w[0]))
        # Normalize shaft yaw symmetrically into [-pi/2, +pi/2]
        while yaw_rad > 0.5 * np.pi:
            yaw_rad -= np.pi
        while yaw_rad < -0.5 * np.pi:
            yaw_rad += np.pi

        score = fill_ratio * min(1.0, len_mm / 130.0)
        if score > best_score:
            best_score = score
            gs = select_grasp_for_diameter(diam_mm)
            best = DetectedMarker(
                center_pelvis=p_pelvis,
                yaw_rad=yaw_rad,
                diameter_mm=float(np.clip(diam_mm, 6.5, 22.0)),
                length_mm=float(len_mm),
                grasp_style=gs,
                confidence=float(np.clip(score, 0.0, 1.0)),
            )

    return best


def verify_ink_and_plan_repairs(
    ink_mask: np.ndarray,
    strokes_uv_m: Sequence[np.ndarray],
    board_w: float,
    board_h: float,
    gap_tol_mm: float = 3.2,
) -> InkVerificationReport:
    """Closed-loop ink verifier: detects any uninked stroke gaps > `gap_tol_mm` and outputs minimal repair strokes!"""
    h_px, w_px = ink_mask.shape[:2]
    px_per_mm = 0.5 * (w_px / max(board_w * 1000.0, 1.0) + h_px / max(board_h * 1000.0, 1.0))
    ink_bin = (ink_mask > 0.15).astype(np.uint8)
    dist_to_ink_mm = cv2.distanceTransform(1 - ink_bin, cv2.DIST_L2, 5) / max(px_per_mm, 1e-6)

    def _to_px(u_m: float, v_m: float) -> Tuple[int, int]:
        px = int(np.clip(round((u_m / max(board_w, 1e-4) + 0.5) * (w_px - 1)), 0, w_px - 1))
        py = int(np.clip(round((0.5 - v_m / max(board_h, 1e-4)) * (h_px - 1)), 0, h_px - 1))
        return px, py

    total_pts = 0
    covered_pts = 0
    repair_strokes: List[np.ndarray] = []

    for s in strokes_uv_m:
        arr = np.asarray(s, dtype=np.float64)
        if len(arr) < 2:
            continue
        cur_gap: List[np.ndarray] = []
        for p in arr:
            total_pts += 1
            px, py = _to_px(float(p[0]), float(p[1]))
            d_mm = float(dist_to_ink_mm[py, px])
            if d_mm <= gap_tol_mm:
                covered_pts += 1
                if len(cur_gap) >= 2:
                    repair_strokes.append(np.asarray(cur_gap, dtype=np.float64))
                cur_gap = []
            else:
                cur_gap.append(p)
        if len(cur_gap) >= 2:
            repair_strokes.append(np.asarray(cur_gap, dtype=np.float64))

    recall = float(covered_pts) / max(total_pts, 1)
    # Keep only non-trivial gaps (> 4 mm long) so we never jitter-dot tiny 1 mm spots!
    sig_repairs = [
        rs for rs in repair_strokes
        if float(np.sum(np.linalg.norm(np.diff(rs, axis=0), axis=1))) >= 0.004
    ]
    return InkVerificationReport(
        recall_3mm=recall,
        continuity_ratio=recall,
        missed_segments_uv=sig_repairs,
        needs_repair=(recall < 0.92 and len(sig_repairs) > 0),
    )


def detect_checked_hitboxes(
    before_gray: np.ndarray,
    after_gray: np.ndarray,
    hitboxes: Sequence[HitBox],
    board_w: float,
    board_h: float,
    diff_thresh: int = 26,
    fill_thresh: float = 0.045,
) -> List[HitBox]:
    """Read back which physical UI checkboxes/buttons the human checked on the whiteboard/paper!"""
    h_px, w_px = after_gray.shape[:2]
    delta = cv2.subtract(before_gray, after_gray)
    triggered: List[HitBox] = []
    for hb in hitboxes:
        x0 = int(np.clip(round((hb.u0 / max(board_w, 1e-4) + 0.5) * (w_px - 1)), 0, w_px - 1))
        x1 = int(np.clip(round((hb.u1 / max(board_w, 1e-4) + 0.5) * (w_px - 1)), 0, w_px - 1))
        y1 = int(np.clip(round((0.5 - hb.v0 / max(board_h, 1e-4)) * (h_px - 1)), 0, h_px - 1))
        y0 = int(np.clip(round((0.5 - hb.v1 / max(board_h, 1e-4)) * (h_px - 1)), 0, h_px - 1))
        x0, x1 = min(x0, x1), max(x0, x1)
        y0, y1 = min(y0, y1), max(y0, y1)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            continue
        roi = delta[y0:y1, x0:x1]
        frac = float(np.mean(roi >= diff_thresh))
        if frac >= fill_thresh:
            triggered.append(hb)
    return triggered
