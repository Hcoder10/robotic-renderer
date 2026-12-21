"""Physically grounded virtual ink / graphite canvas with precision evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import cv2
import numpy as np

from .configs import SurfaceConfig, ToolConfig


@dataclass
class InkMetrics:
    """Quantitative drawing precision metrics comparing physical G1 ink vs. target strokes."""

    chamfer_mm: float
    mean_ink_to_target_mm: float
    mean_target_to_ink_mm: float
    target_recall_3mm: float
    ink_precision_3mm: float
    iou: float
    smudge_ratio: float
    force_in_band_ratio: float
    total_ink_pixels: int
    total_target_pixels: int
    target_recall_1_5mm: float = 0.0
    ink_precision_1_5mm: float = 0.0
    stroke_continuity: float = 1.0       # fraction of pen-down samples depositing unbroken ink
    mid_stroke_drops: int = 0            # unintended contact-loss breaks mid-stroke (dotting count!)
    dot_fragmentation: float = 1.0       # connected ink components / expected target components (1.0 = zero dotting!)


class InkCanvas:
    """2D physical ink surface supporting pressure-gated deposition, erasing, and precision scoring."""

    def __init__(
        self,
        surface: SurfaceConfig,
        resolution_px: Tuple[int, int] = (512, 384),
    ) -> None:
        self.surface = surface
        self.res_w, self.res_h = int(resolution_px[0]), int(resolution_px[1])
        self.bg_rgb = np.array(surface.surface_rgb, dtype=np.uint8)
        self.rgb = np.empty((self.res_h, self.res_w, 3), dtype=np.uint8)
        self.ink_mask = np.zeros((self.res_h, self.res_w), dtype=np.float32)  # [0, 1] ink opacity
        self.smudge_mask = np.zeros((self.res_h, self.res_w), dtype=np.float32)  # unwanted pen-up ink
        self.target_mask = np.zeros((self.res_h, self.res_w), dtype=np.uint8)
        self._last_pt: Optional[Tuple[int, int]] = None
        self._low_force_streak: int = 0
        self._force_samples: List[bool] = []
        self._pen_down_total: int = 0
        self._pen_down_inked: int = 0
        self._was_inking_in_stroke: bool = False
        self._mid_stroke_drops: int = 0
        self.dirty = True
        self.clear()

    def clear(self) -> None:
        """Reset canvas to clean blank surface (whiteboard or fresh sheet of paper)."""
        self.rgb[:, :] = self.bg_rgb
        self.ink_mask.fill(0.0)
        self.smudge_mask.fill(0.0)
        self._last_pt = None
        self._low_force_streak = 0
        self._force_samples.clear()
        self._pen_down_total = 0
        self._pen_down_inked = 0
        self._was_inking_in_stroke = False
        self._mid_stroke_drops = 0
        self.dirty = True

    def meters_to_subpx(self, u_m: float, v_m: float, shift: int = 4) -> Tuple[int, int]:
        """Convert canvas meters to fixed-point sub-pixel coords (1/16 px) for smooth anti-aliased rendering."""
        scale = float(1 << shift)
        u_norm = (u_m / self.surface.width) + 0.5
        v_norm = 0.5 - (v_m / self.surface.height)
        px = int(np.clip(round(u_norm * (self.res_w - 1) * scale), 0, (self.res_w - 1) * (1 << shift)))
        py = int(np.clip(round(v_norm * (self.res_h - 1) * scale), 0, (self.res_h - 1) * (1 << shift)))
        return px, py

    def meters_to_px(self, u_m: float, v_m: float) -> Tuple[int, int]:
        """Convert canvas meters (u in [-W/2, W/2], v in [-H/2, H/2]) to image pixels (col, row)."""
        u_norm = (u_m / self.surface.width) + 0.5
        v_norm = 0.5 - (v_m / self.surface.height)  # top of board = row 0
        px = int(np.clip(round(u_norm * (self.res_w - 1)), 0, self.res_w - 1))
        py = int(np.clip(round(v_norm * (self.res_h - 1)), 0, self.res_h - 1))
        return px, py

    def px_per_mm(self) -> float:
        px_u = self.res_w / (self.surface.width * 1000.0)
        px_v = self.res_h / (self.surface.height * 1000.0)
        return 0.5 * (px_u + px_v)

    def in_bounds(self, u_m: float, v_m: float) -> bool:
        return abs(u_m) <= 0.5 * self.surface.width and abs(v_m) <= 0.5 * self.surface.height

    def break_stroke(self, hard: bool = False) -> None:
        """End current continuous stroke segment (debounced 4 samples on 250Hz pen-down contact ripple; hard on lift)."""
        if hard:
            self._last_pt = None
            self._low_force_streak = 0
            self._was_inking_in_stroke = False
            return
        self._pen_down_total += 1
        self._low_force_streak += 1
        if self._low_force_streak == 4 and self._was_inking_in_stroke:
            # Genuine unintended mid-stroke contact drop -> counts as dotting break!
            self._mid_stroke_drops += 1
            self._was_inking_in_stroke = False
        if self._low_force_streak >= 4:
            self._last_pt = None

    def deposit(
        self,
        u_m: float,
        v_m: float,
        normal_force: float,
        tilt_rad: float,
        tool: ToolConfig,
        intended_pen_down: bool,
        color_override: Optional[Tuple[int, int, int]] = None,
    ) -> Tuple[bool, float]:
        """Physically deposit ink/graphite if force and angle allow transfer.

        Returns:
            (did_deposit, quality) where quality in [0, 1] reflects ideal pressure & angle.
        """
        if not self.in_bounds(u_m, v_m) or normal_force < tool.f_min or tilt_rad > tool.max_tilt_rad:
            self.break_stroke(hard=(not intended_pen_down))
            if intended_pen_down:
                self._force_samples.append(False)
            return False, 0.0

        # Smooth pressure transfer curve
        in_band = (tool.f_min <= normal_force <= tool.f_max) and (tilt_rad <= tool.max_tilt_rad)
        if intended_pen_down:
            self._force_samples.append(in_band)
            self._pen_down_total += 1
            self._pen_down_inked += 1
            self._was_inking_in_stroke = True

        # Rich uniform physical pigment saturation once above f_min (monotonic coverage -> zero blobs AND zero grey speckles!)
        opacity = float(np.clip(0.80 + 0.20 * (normal_force - tool.f_min) / max(0.75 * tool.f_target - tool.f_min, 0.20), 0.80, 1.0))
        excess = min(1.0, max(0.0, (normal_force - tool.f_max) / max(tool.f_max, 1.0)))
        width_mm = tool.ink_width_mm * (1.0 + 0.45 * excess)
        thickness_px = max(1, int(round(width_mm * self.px_per_mm())))

        # Sub-pixel anti-aliased physical ink rendering (1/16 px exact contact coords -> zero integer-grid stippling!)
        pt = self.meters_to_subpx(u_m, v_m, shift=4)
        prev = self._last_pt if self._last_pt is not None else pt
        # Guard against huge jump artifacts (allow smooth bridging across brief 250Hz contact ripples up to ~12mm)
        max_jump_sub = 0.045 * max(self.res_w, self.res_h) * 16.0
        if (pt[0] - prev[0]) ** 2 + (pt[1] - prev[1]) ** 2 > max_jump_sub ** 2:
            prev = pt

        ink_rgb = color_override if color_override is not None else tool.ink_rgb
        # Fast local-ROI monotonic sub-pixel anti-aliased rendering (10x faster at 1024x768, ZERO AA-fringe bloat!)
        pad = thickness_px + 4
        x0 = max(0, min(prev[0] >> 4, pt[0] >> 4) - pad)
        y0 = max(0, min(prev[1] >> 4, pt[1] >> 4) - pad)
        x1 = min(self.res_w, max(prev[0] >> 4, pt[0] >> 4) + pad + 2)
        y1 = min(self.res_h, max(prev[1] >> 4, pt[1] >> 4) + pad + 2)
        if x1 > x0 and y1 > y0:
            roi = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            p0_l = (prev[0] - (x0 << 4), prev[1] - (y0 << 4))
            p1_l = (pt[0] - (x0 << 4), pt[1] - (y0 << 4))
            cv2.line(roi, p0_l, p1_l, 255, thickness=thickness_px, lineType=cv2.LINE_AA, shift=4)
            alpha = (roi.astype(np.float32) / 255.0) * opacity
            nz = alpha > 0.01
            if np.any(nz):
                sub_mask = self.ink_mask[y0:y1, x0:x1]
                new_m = np.maximum(sub_mask[nz], alpha[nz])
                sub_mask[nz] = new_m
                a = new_m[:, None]
                self.rgb[y0:y1, x0:x1][nz] = np.clip(
                    (1.0 - a) * self.bg_rgb.astype(np.float32) + a * np.array(ink_rgb, dtype=np.float32),
                    0,
                    255,
                ).astype(np.uint8)
                if not intended_pen_down:
                    sub_smg = self.smudge_mask[y0:y1, x0:x1]
                    sub_smg[nz] = np.maximum(sub_smg[nz], alpha[nz])
                self.dirty = True

        self._last_pt = pt
        self._low_force_streak = 0
        quality = float(np.exp(-0.5 * ((normal_force - tool.f_target) / max(0.55 * tool.f_target, 0.4)) ** 2))
        return True, quality

    def erase_rect(self, u_m: float, v_m: float, half_w_m: float, half_h_m: float, strength: float = 0.85) -> float:
        """Erase ink inside a physical felt-eraser contact patch; returns fraction of pixels erased."""
        if not self.in_bounds(u_m, v_m):
            return 0.0
        x0, y1 = self.meters_to_px(u_m - half_w_m, v_m - half_h_m)
        x1, y0 = self.meters_to_px(u_m + half_w_m, v_m + half_h_m)
        x0, x1 = min(x0, x1), max(x0, x1)
        y0, y1 = min(y0, y1), max(y0, y1)
        if x1 <= x0 or y1 <= y0:
            return 0.0

        patch_ink = self.ink_mask[y0 : y1 + 1, x0 : x1 + 1]
        before = float(np.sum(patch_ink > 0.15))
        keep = float(np.clip(1.0 - strength, 0.0, 1.0))
        self.ink_mask[y0 : y1 + 1, x0 : x1 + 1] *= keep
        self.smudge_mask[y0 : y1 + 1, x0 : x1 + 1] *= keep
        self.rgb[y0 : y1 + 1, x0 : x1 + 1] = np.clip(
            keep * self.rgb[y0 : y1 + 1, x0 : x1 + 1].astype(np.float32)
            + (1.0 - keep) * self.bg_rgb.astype(np.float32),
            0,
            255,
        ).astype(np.uint8)
        self.dirty = True
        after = float(np.sum(self.ink_mask[y0 : y1 + 1, x0 : x1 + 1] > 0.15))
        return max(0.0, before - after)

    def erase_oriented_quad(self, corners_uv_m: np.ndarray, strength: float = 0.85) -> float:
        """Erase ink strictly inside the exact projected physical 40x92 mm oriented felt pad polygon."""
        pts = np.array([self.meters_to_px(float(c[0]), float(c[1])) for c in corners_uv_m], dtype=np.int32)
        mask = np.zeros((self.res_h, self.res_w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, pts, 255)
        nz = mask > 0
        if not np.any(nz):
            return 0.0
        before = float(np.sum(self.ink_mask[nz] > 0.15))
        keep = float(np.clip(1.0 - strength, 0.0, 1.0))
        self.ink_mask[nz] *= keep
        self.smudge_mask[nz] *= keep
        self.rgb[nz] = np.clip(
            keep * self.rgb[nz].astype(np.float32) + (1.0 - keep) * self.bg_rgb.astype(np.float32),
            0,
            255,
        ).astype(np.uint8)
        self.dirty = True
        after = float(np.sum(self.ink_mask[nz] > 0.15))
        return max(0.0, before - after)

    def render_target_strokes(
        self,
        strokes_uv_m: Sequence[np.ndarray],
        ink_width_mm: float = 2.4,
    ) -> np.ndarray:
        """Rasterize ground-truth target strokes (list of Nx2 arrays in board meters) to target_mask."""
        self.target_mask.fill(0)
        thickness_px = max(1, int(round(ink_width_mm * self.px_per_mm())))
        for stroke in strokes_uv_m:
            if len(stroke) == 0:
                continue
            pts = np.array([self.meters_to_px(float(p[0]), float(p[1])) for p in stroke], dtype=np.int32)
            if len(pts) == 1:
                cv2.circle(self.target_mask, tuple(pts[0]), max(1, thickness_px // 2), 255, -1)
            else:
                cv2.polylines(self.target_mask, [pts], isClosed=False, color=255, thickness=thickness_px)
        return self.target_mask

    def compute_metrics(self) -> InkMetrics:
        """Compute exact bidirectional Chamfer distance (mm), IoU, recall/precision, and smudge ratio."""
        ink_bin = (self.ink_mask > 0.15).astype(np.uint8)
        tgt_bin = (self.target_mask > 127).astype(np.uint8)
        smudge_bin = (self.smudge_mask > 0.15).astype(np.uint8)

        n_ink = int(np.sum(ink_bin))
        n_tgt = int(np.sum(tgt_bin))
        px_mm = max(self.px_per_mm(), 1e-6)

        if n_tgt == 0:
            return InkMetrics(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, n_ink, 0, 1.0, 1.0)
        if n_ink == 0:
            return InkMetrics(99.0, 99.0, 99.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, n_tgt, 0.0, 0.0)

        # Distance transforms (in pixels -> convert to mm)
        dist_to_tgt_mm = cv2.distanceTransform(1 - tgt_bin, cv2.DIST_L2, 5) / px_mm
        dist_to_ink_mm = cv2.distanceTransform(1 - ink_bin, cv2.DIST_L2, 5) / px_mm

        ink_dists = dist_to_tgt_mm[ink_bin > 0]
        tgt_dists = dist_to_ink_mm[tgt_bin > 0]

        mean_i2t = float(np.mean(ink_dists))
        mean_t2i = float(np.mean(tgt_dists))
        chamfer = 0.5 * (mean_i2t + mean_t2i)
        prec_3mm = float(np.mean(ink_dists <= 3.0))
        rec_3mm = float(np.mean(tgt_dists <= 3.0))
        prec_1_5mm = float(np.mean(ink_dists <= 1.5))
        rec_1_5mm = float(np.mean(tgt_dists <= 1.5))

        # Dilated IoU within 1.5mm tolerance so thin strokes don't under-report
        k = max(3, int(round(1.5 * px_mm)) * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        ink_d = cv2.dilate(ink_bin, kernel)
        tgt_d = cv2.dilate(tgt_bin, kernel)
        inter = float(np.sum((ink_d > 0) & (tgt_d > 0)))
        union = float(np.sum((ink_d > 0) | (tgt_d > 0)))
        iou = inter / max(union, 1.0)

        smudge_ratio = float(np.sum(smudge_bin)) / max(n_ink, 1)
        force_ok = float(np.mean(self._force_samples)) if self._force_samples else 1.0
        continuity = float(self._pen_down_inked) / max(self._pen_down_total, 1)
        # Connected-component fragmentation ratio (1.0 = clean unbroken strokes, >2.0 = dotted/dashed!)
        n_cc_ink, _ = cv2.connectedComponents(ink_bin, connectivity=8)
        n_cc_tgt, _ = cv2.connectedComponents(tgt_bin, connectivity=8)
        dot_frag = float(max(1, n_cc_ink - 1)) / float(max(1, n_cc_tgt - 1))

        return InkMetrics(
            chamfer_mm=chamfer,
            mean_ink_to_target_mm=mean_i2t,
            mean_target_to_ink_mm=mean_t2i,
            target_recall_3mm=rec_3mm,
            ink_precision_3mm=prec_3mm,
            iou=iou,
            smudge_ratio=smudge_ratio,
            force_in_band_ratio=force_ok,
            total_ink_pixels=n_ink,
            total_target_pixels=n_tgt,
            target_recall_1_5mm=rec_1_5mm,
            ink_precision_1_5mm=prec_1_5mm,
            stroke_continuity=continuity,
            mid_stroke_drops=int(self._mid_stroke_drops),
            dot_fragmentation=dot_frag,
        )

    def make_comparison_image(self) -> np.ndarray:
        """Create side-by-side RGB image: [Target Stroke Plan | Actual G1 Physical Ink | Overlay]."""
        tgt_rgb = np.full_like(self.rgb, self.bg_rgb)
        tgt_rgb[self.target_mask > 127] = np.array([30, 120, 210], dtype=np.uint8)

        overlay = self.rgb.copy()
        # Faint green target guide underneath actual ink
        tgt_only = (self.target_mask > 127) & (self.ink_mask <= 0.15)
        overlay[tgt_only] = np.array([150, 225, 165], dtype=np.uint8)
        # Highlight pen-up smudges in red
        smudge_px = self.smudge_mask > 0.15
        overlay[smudge_px] = np.array([225, 65, 65], dtype=np.uint8)

        # Add clean headers
        panels = []
        for title, img in [("TARGET PLAN", tgt_rgb), ("G1 PHYSICAL INK", self.rgb.copy()), ("DIFF OVERLAY", overlay)]:
            bar = np.full((28, img.shape[1], 3), 24, dtype=np.uint8)
            cv2.putText(bar, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
            panels.append(np.vstack([bar, img]))
        sep = np.full((panels[0].shape[0], 4, 3), 60, dtype=np.uint8)
        return np.hstack([panels[0], sep, panels[1], sep, panels[2]])

    def mujoco_texture_rgb(self) -> np.ndarray:
        """Return right-side-up RGB array matching MuJoCo box +X/+Y surface UV mapping."""
        return np.ascontiguousarray(self.rgb)
