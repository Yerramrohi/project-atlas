"""
High-FPS Local Segmentation, Mask Cleaning, Geometry Extraction & Tracking (Level 3).

Combines asynchronous VLM/LLM grounding with a fast CPU pixel-level FG/BG segmentation
and motion-compensated tracker sustaining >> 15 FPS at 640x480+ on CPU.

Core API:
  SegmenterTracker.process_frame(frame, timestamp_ms, description) -> dict
  extract_mask_geometry(binary_mask) -> dict
"""

from __future__ import annotations

import math
import time
from typing import Optional

import cv2
import numpy as np

from grounder import AsyncGroundingWorker, GroundingResult, VisionGrounder


def clean_binary_mask(
    raw_mask: np.ndarray,
    min_area_px: int = 80,
    predicted_center: Optional[tuple[float, float]] = None,
    max_dist_from_pred: Optional[float] = None,
    prefer_area: Optional[float] = None,
) -> np.ndarray:
    """
    Morphological denoising (3x3 open + 5x5 close) and connected-component selection.
    Returns a clean binary uint8 mask (0 or 255).
    """
    if raw_mask.dtype != np.uint8:
        mask = (raw_mask > 0).astype(np.uint8) * 255
    else:
        mask = np.where(raw_mask > 0, np.uint8(255), np.uint8(0))

    k3 = np.ones((3, 3), dtype=np.uint8)
    k5 = np.ones((5, 5), dtype=np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k5)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(closed)

    h, w = closed.shape[:2]
    best_idx = -1
    best_score = -1e18

    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        if area > 0.85 * h * w:
            continue
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        dist_pen = 0.0
        if predicted_center is not None:
            dist = math.hypot(cx - predicted_center[0], cy - predicted_center[1])
            if max_dist_from_pred is not None and dist > max_dist_from_pred:
                continue
            dist_pen = dist * 0.015

        area_pen = 0.0
        if prefer_area is not None and prefer_area > 0:
            ratio = max(area / prefer_area, prefer_area / max(area, 1))
            if ratio > 4.0:
                continue
            area_pen = abs(math.log(max(area, 1) / prefer_area)) * 0.6

        score = math.log(area) - dist_pen - area_pen
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx == -1:
        return np.zeros_like(closed)

    out = np.zeros_like(closed)
    out[labels == best_idx] = 255
    return out


def extract_mask_geometry(binary_mask: np.ndarray) -> dict:
    """
    Compute exact spatial geometry directly from a cleaned binary mask:
      - centroid_px, centroid_norm
      - tight axis-aligned bbox [x, y, w, h]
      - oriented bounding box points (minAreaRect)
      - principal-axis orientation angle in degrees [-90, 90) from central moments
      - area_px and area_pct
    """
    h, w = binary_mask.shape[:2]
    nz_mask = (binary_mask > 0).astype(np.uint8)
    M = cv2.moments(nz_mask, binaryImage=True)
    area_px = int(round(M["m00"]))

    if area_px <= 0:
        return {
            "area_px": 0,
            "area_pct": 0.0,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "orientation_deg": None,
            "obb_points": None,
        }

    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]

    # Principal-axis angle from second-order central moments
    denom = M["mu20"] - M["mu02"]
    if abs(M["mu11"]) < 1e-9 and abs(denom) < 1e-9:
        angle_deg = 0.0
    else:
        theta_rad = 0.5 * math.atan2(2.0 * M["mu11"], denom)
        angle_deg = math.degrees(theta_rad)
        # Canonicalize into [-90, 90)
        while angle_deg >= 90.0:
            angle_deg -= 180.0
        while angle_deg < -90.0:
            angle_deg += 180.0

    bx, by, bw, bh = cv2.boundingRect(nz_mask)
    contours, _ = cv2.findContours(nz_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obb_points = None
    if contours:
        largest = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest)
        box = cv2.boxPoints(rect)
        obb_points = [[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in box]

    return {
        "area_px": area_px,
        "area_pct": round(100.0 * area_px / max(1, h * w), 4),
        "centroid_px": [round(float(cx), 2), round(float(cy), 2)],
        "centroid_norm": [round(float(cx / w), 5), round(float(cy / h), 5)],
        "bbox": [int(bx), int(by), int(bw), int(bh)],
        "orientation_deg": round(float(angle_deg), 2),
        "obb_points": obb_points,
    }


class _AppearanceModel:
    """
    Fast per-pixel FG/BG likelihood model combining 2D HS histogram log-likelihood
    and Lab color-space Mahalanobis/Euclidean contrast.
    """

    def __init__(self) -> None:
        self.initialized = False
        self.fg_hs_hist: Optional[np.ndarray] = None
        self.bg_hs_hist: Optional[np.ndarray] = None
        self.fg_lab_mean: Optional[np.ndarray] = None
        self.fg_lab_std: Optional[np.ndarray] = None
        self.bg_lab_mean: Optional[np.ndarray] = None
        self.bg_lab_std: Optional[np.ndarray] = None
        self.fg_sat_mean: float = 0.0

    def fit_from_bbox(self, frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> bool:
        h, w = frame_bgr.shape[:2]
        x, y, bw, bh = bbox
        x = max(0, min(w - 2, x))
        y = max(0, min(h - 2, y))
        bw = max(4, min(w - x, bw))
        bh = max(4, min(h - y, bh))

        ring_pad_x = max(14, int(0.45 * bw))
        ring_pad_y = max(14, int(0.45 * bh))
        rx0 = max(0, x - ring_pad_x)
        ry0 = max(0, y - ring_pad_y)
        rx1 = min(w, x + bw + ring_pad_x)
        ry1 = min(h, y + bh + ring_pad_y)

        crop = frame_bgr[ry0:ry1, rx0:rx1]
        ch, cw = crop.shape[:2]
        lx, ly = x - rx0, y - ry0

        pad_x = max(1, int(0.20 * bw))
        pad_y = max(1, int(0.20 * bh))
        fg_mask = np.zeros((ch, cw), dtype=np.uint8)
        fg_mask[ly + pad_y : max(ly + pad_y + 1, ly + bh - pad_y), lx + pad_x : max(lx + pad_x + 1, lx + bw - pad_x)] = 255

        bg_mask = np.ones((ch, cw), dtype=np.uint8) * 255
        ex0 = max(0, lx - 3)
        ey0 = max(0, ly - 3)
        ex1 = min(cw, lx + bw + 3)
        ey1 = min(ch, ly + bh + 3)
        bg_mask[ey0:ey1, ex0:ex1] = 0

        if np.count_nonzero(fg_mask) < 16 or np.count_nonzero(bg_mask) < 32:
            return False

        return self._fit_from_masks(crop, fg_mask, bg_mask)

    def fit_from_mask(self, frame_bgr: np.ndarray, obj_mask: np.ndarray) -> bool:
        pts = cv2.findNonZero(obj_mask)
        if pts is None or len(pts) < 25:
            return False
        h, w = frame_bgr.shape[:2]
        bx, by, bw, bh = cv2.boundingRect(pts)
        pad = 24
        rx0 = max(0, bx - pad)
        ry0 = max(0, by - pad)
        rx1 = min(w, bx + bw + pad)
        ry1 = min(h, by + bh + pad)

        crop_bgr = frame_bgr[ry0:ry1, rx0:rx1]
        crop_mask = obj_mask[ry0:ry1, rx0:rx1]
        k = np.ones((15, 15), dtype=np.uint8)
        dilated = cv2.dilate(crop_mask, k, iterations=2)
        bg_mask = cv2.subtract(dilated, cv2.dilate(crop_mask, np.ones((5, 5), dtype=np.uint8)))
        if np.count_nonzero(bg_mask) < 50:
            bg_mask = np.where(crop_mask == 0, np.uint8(255), np.uint8(0))
        return self._fit_from_masks(crop_bgr, crop_mask, bg_mask)

    def _fit_from_masks(self, frame_bgr: np.ndarray, fg_mask: np.ndarray, bg_mask: np.ndarray) -> bool:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        fg_hsv = hsv[fg_mask > 0]
        bg_hsv = hsv[bg_mask > 0]
        fg_lab = lab[fg_mask > 0]
        bg_lab = lab[bg_mask > 0]
        if len(fg_lab) < 12 or len(bg_lab) < 12:
            return False

        self.fg_sat_mean = float(np.mean(fg_hsv[:, 1]))

        # 2D Hue-Saturation normalized histograms with Laplace smoothing
        fg_hist = cv2.calcHist([hsv], [0, 1], fg_mask, [24, 16], [0, 180, 0, 256]) + 0.5
        bg_hist = cv2.calcHist([hsv], [0, 1], bg_mask, [24, 16], [0, 180, 0, 256]) + 0.5
        fg_hist /= np.sum(fg_hist)
        bg_hist /= np.sum(bg_hist)

        # Log-likelihood ratio table mapped to [0, 1]
        ratio = fg_hist / (fg_hist + bg_hist)
        self.fg_hs_hist = ratio.astype(np.float32)
        self.bg_hs_hist = bg_hist.astype(np.float32)

        self.fg_lab_mean = np.mean(fg_lab, axis=0)
        self.fg_lab_std = np.maximum(np.std(fg_lab, axis=0), np.array([10.0, 7.0, 7.0], dtype=np.float32))
        self.bg_lab_mean = np.mean(bg_lab, axis=0)
        self.bg_lab_std = np.maximum(np.std(bg_lab, axis=0), np.array([12.0, 8.0, 8.0], dtype=np.float32))
        self.initialized = True
        return True

    def segment_roi(
        self,
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        pred_center_roi: tuple[float, float],
        expected_size: tuple[float, float],
    ) -> np.ndarray:
        """Compute binary foreground mask inside ROI [x0, y0, x1, y1]."""
        x0, y0, x1, y1 = roi
        patch_bgr = frame_bgr[y0:y1, x0:x1]
        ph, pw = patch_bgr.shape[:2]
        if ph < 4 or pw < 4 or not self.initialized:
            return np.zeros((ph, pw), dtype=np.uint8)

        hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        # 1. HS backprojection probability in [0, 1]
        h_idx = np.clip((hsv[:, :, 0].astype(np.int32) * 24) // 180, 0, 23)
        s_idx = np.clip((hsv[:, :, 1].astype(np.int32) * 16) // 256, 0, 15)
        hs_prob = self.fg_hs_hist[h_idx, s_idx]

        # 2. Lab Gaussian likelihood ratio
        d_fg = np.sum(((lab - self.fg_lab_mean) / self.fg_lab_std) ** 2, axis=2)
        d_bg = np.sum(((lab - self.bg_lab_mean) / self.bg_lab_std) ** 2, axis=2)
        lab_prob = 1.0 / (1.0 + np.exp(np.clip(0.45 * (d_fg - d_bg), -10.0, 10.0)))

        # Weight HS stronger for colorful objects, Lab stronger for neutral/silver/white/black
        w_hs = min(0.70, max(0.25, self.fg_sat_mean / 150.0))
        prob = w_hs * hs_prob + (1.0 - w_hs) * lab_prob

        # 3. Gentle spatial prior centered at predicted object center (1D broadcasted)
        xs = np.arange(pw, dtype=np.float32)[None, :]
        ys = np.arange(ph, dtype=np.float32)[:, None]
        sig_x = max(24.0, expected_size[0] * 1.15)
        sig_y = max(24.0, expected_size[1] * 1.15)
        spatial = np.exp(-0.5 * (((xs - pred_center_roi[0]) / sig_x) ** 2 + ((ys - pred_center_roi[1]) / sig_y) ** 2))

        combined = 0.80 * prob + 0.20 * spatial
        raw = np.where((combined >= 0.56) & (prob >= 0.44), np.uint8(255), np.uint8(0))
        return raw


class SegmenterTracker:
    """
    Hybrid async-VLM + high-FPS local segmentation tracker.
    Maintains pixel-level binary masks, cleaned spatial geometry, velocity prediction,
    teleport/explosion rejection, and LOST -> REACQUIRING -> TRACKING transitions.
    """

    def __init__(
        self,
        grounder: Optional[VisionGrounder] = None,
        vlm_keyframe_interval_ms: float = 2000.0,
        vlm_min_cooldown_ms: float = 450.0,
        working_width: int = 640,
        min_area_px: int = 90,
        lost_patience_frames: int = 2,
    ) -> None:
        self.grounder = grounder or VisionGrounder(mode="auto")
        self.worker = AsyncGroundingWorker(self.grounder, min_interval_ms=vlm_min_cooldown_ms)
        self.vlm_keyframe_interval_ms = float(vlm_keyframe_interval_ms)
        self.working_width = int(working_width)
        self.min_area_px = int(min_area_px)
        self.lost_patience_frames = int(lost_patience_frames)

        self.status: str = "REACQUIRING"
        self._model = _AppearanceModel()
        self._last_vlm_sync_ms: Optional[float] = None
        self._last_vlm_trigger_ms: float = -1e9
        self._last_grounding: Optional[GroundingResult] = None
        self._last_frame_ts_ms: Optional[float] = None

        self._prev_centroid_work: Optional[tuple[float, float]] = None
        self._vel_work: tuple[float, float] = (0.0, 0.0)
        self._ema_area_work: Optional[float] = None
        self._ema_size_work: tuple[float, float] = (80.0, 80.0)
        self._miss_streak: int = 0
        self._frame_idx: int = -1
        self._last_mask_full: Optional[np.ndarray] = None

    def _resize_to_work(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = frame_bgr.shape[:2]
        if w <= self.working_width:
            return frame_bgr, 1.0
        scale = self.working_width / float(w)
        new_h = max(16, int(round(h * scale)))
        resized = cv2.resize(frame_bgr, (self.working_width, new_h), interpolation=cv2.INTER_LINEAR)
        return resized, scale

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_ms: float,
        description: str,
        wait_initial_grounding: bool = False,
    ) -> dict:
        """
        Core required dual-mode frame API:
          process_frame(frame, timestamp_ms, description) -> structured result dict
        """
        t_start = time.perf_counter()
        self._frame_idx += 1
        h_full, w_full = frame.shape[:2]
        work_bgr, scale = self._resize_to_work(frame)
        h_work, w_work = work_bgr.shape[:2]

        dt_s = 0.033
        if self._last_frame_ts_ms is not None and timestamp_ms > self._last_frame_ts_ms:
            dt_s = max(1e-3, min(0.5, (timestamp_ms - self._last_frame_ts_ms) / 1000.0))

        # 1. Poll any completed async VLM grounding result (non-blocking)
        fresh_vlm = self.worker.poll_latest()

        # Trigger async grounding on startup, lost/reacquiring, or periodic keyframe
        need_startup = self._last_vlm_sync_ms is None and not self.worker.is_busy()
        need_reacquire = self.status in ("LOST", "REACQUIRING")
        need_keyframe = (timestamp_ms - self._last_vlm_trigger_ms) >= self.vlm_keyframe_interval_ms

        if need_startup or need_reacquire or need_keyframe:
            if self.worker.maybe_trigger(work_bgr, description, timestamp_ms, force=need_startup):
                self._last_vlm_trigger_ms = float(timestamp_ms)
                if wait_initial_grounding and self._frame_idx == 0:
                    waited = self.worker.wait_current(timeout_s=8.0)
                    if waited is not None:
                        fresh_vlm = waited

        if fresh_vlm is not None:
            self._last_grounding = fresh_vlm
            self._last_vlm_sync_ms = fresh_vlm.completed_timestamp_ms
            if fresh_vlm.found and fresh_vlm.bbox_norm is not None:
                bx = int(round(fresh_vlm.bbox_norm[0] * w_work))
                by = int(round(fresh_vlm.bbox_norm[1] * h_work))
                bw = max(6, int(round(fresh_vlm.bbox_norm[2] * w_work)))
                bh = max(6, int(round(fresh_vlm.bbox_norm[3] * h_work)))
                # Re-anchor appearance model from fresh VLM region
                if self._model.fit_from_bbox(work_bgr, (bx, by, bw, bh)):
                    cx_g = bx + 0.5 * bw
                    cy_g = by + 0.5 * bh
                    if self.status in ("LOST", "REACQUIRING") or self._prev_centroid_work is None:
                        self._prev_centroid_work = (cx_g, cy_g)
                        self._vel_work = (0.0, 0.0)
                        self._ema_size_work = (float(bw), float(bh))
                        self._ema_area_work = None
            else:
                # VLM explicitly reports object not visible -> drop cleanly to LOST
                if self.status != "TRACKING" or fresh_vlm.source.startswith("api") or fresh_vlm.source.startswith("mock"):
                    self.status = "LOST"
                    self._miss_streak = self.lost_patience_frames
                    self._prev_centroid_work = None
                    self._vel_work = (0.0, 0.0)

        # 2. Fast local segmentation & mask propagation inside predicted ROI
        work_mask = np.zeros((h_work, w_work), dtype=np.uint8)
        accepted = False
        pred_cx, pred_cy = None, None

        if self._model.initialized and self._prev_centroid_work is not None:
            pred_cx = max(0.0, min(w_work - 1.0, self._prev_centroid_work[0] + self._vel_work[0] * dt_s))
            pred_cy = max(0.0, min(h_work - 1.0, self._prev_centroid_work[1] + self._vel_work[1] * dt_s))

            roi_w = max(130, int(round(self._ema_size_work[0] * 2.5)))
            roi_h = max(130, int(round(self._ema_size_work[1] * 2.5)))
            x0 = max(0, int(round(pred_cx - 0.5 * roi_w)))
            y0 = max(0, int(round(pred_cy - 0.5 * roi_h)))
            x1 = min(w_work, int(round(pred_cx + 0.5 * roi_w)))
            y1 = min(h_work, int(round(pred_cy + 0.5 * roi_h)))

            raw_patch = self._model.segment_roi(
                work_bgr,
                (x0, y0, x1, y1),
                (pred_cx - x0, pred_cy - y0),
                self._ema_size_work,
            )

            max_jump = max(75.0, 1.35 * max(self._ema_size_work)) if self.status == "TRACKING" else None
            clean_patch = clean_binary_mask(
                raw_patch,
                min_area_px=max(20, int(self.min_area_px * scale * scale)),
                predicted_center=(pred_cx - x0, pred_cy - y0),
                max_dist_from_pred=max_jump,
                prefer_area=self._ema_area_work,
            )

            area_patch = int(np.count_nonzero(clean_patch))
            if area_patch >= max(20, int(self.min_area_px * scale * scale)):
                work_mask[y0:y1, x0:x1] = clean_patch
                accepted = True

        # 3. Update temporal tracker state (TRACKING | REACQUIRING | LOST)
        disp_px = [0.0, 0.0]
        vel_px_s = [0.0, 0.0]

        if accepted:
            geo_work = extract_mask_geometry(work_mask)
            cx_w, cy_w = geo_work["centroid_px"]
            bx_w, by_w, bw_w, bh_w = geo_work["bbox"]
            area_w = float(geo_work["area_px"])

            if self._prev_centroid_work is not None and self.status == "TRACKING":
                dx_w = cx_w - self._prev_centroid_work[0]
                dy_w = cy_w - self._prev_centroid_work[1]
                # Velocity EMA smoothing
                inst_vx = dx_w / dt_s
                inst_vy = dy_w / dt_s
                self._vel_work = (
                    0.55 * self._vel_work[0] + 0.45 * inst_vx,
                    0.55 * self._vel_work[1] + 0.45 * inst_vy,
                )
                disp_px = [round(dx_w / scale, 2), round(dy_w / scale, 2)]
                vel_px_s = [round(self._vel_work[0] / scale, 2), round(self._vel_work[1] / scale, 2)]

            self._prev_centroid_work = (cx_w, cy_w)
            self._ema_area_work = area_w if self._ema_area_work is None else (0.75 * self._ema_area_work + 0.25 * area_w)
            self._ema_size_work = (
                0.70 * self._ema_size_work[0] + 0.30 * bw_w,
                0.70 * self._ema_size_work[1] + 0.30 * bh_w,
            )
            self._miss_streak = 0
            self.status = "TRACKING"

            # Gently refresh FG/BG model on high-confidence frames
            if self._frame_idx % 8 == 0:
                self._model.fit_from_mask(work_bgr, work_mask)
        else:
            self._miss_streak += 1
            work_mask.fill(0)
            if self._miss_streak >= self.lost_patience_frames:
                self.status = "LOST"
                self._vel_work = (0.0, 0.0)
                self._prev_centroid_work = None
            else:
                self.status = "REACQUIRING"

        # 4. Upscale binary mask cleanly back to full resolution if scaled
        if scale < 1.0 and accepted:
            full_mask = cv2.resize(work_mask, (w_full, h_full), interpolation=cv2.INTER_NEAREST)
        elif accepted:
            full_mask = work_mask
        else:
            full_mask = np.zeros((h_full, w_full), dtype=np.uint8)

        self._last_mask_full = full_mask
        if accepted:
            rx0 = max(0, int(math.floor(x0 / scale)) - 2)
            ry0 = max(0, int(math.floor(y0 / scale)) - 2)
            rx1 = min(w_full, int(math.ceil(x1 / scale)) + 2)
            ry1 = min(h_full, int(math.ceil(y1 / scale)) + 2)
            geometry = extract_mask_geometry(full_mask[ry0:ry1, rx0:rx1])
            if geometry["area_px"] > 0:
                cx_g = geometry["centroid_px"][0] + rx0
                cy_g = geometry["centroid_px"][1] + ry0
                geometry["centroid_px"] = [round(cx_g, 2), round(cy_g, 2)]
                geometry["centroid_norm"] = [round(cx_g / w_full, 5), round(cy_g / h_full, 5)]
                geometry["area_pct"] = round(100.0 * geometry["area_px"] / max(1, h_full * w_full), 4)
                bx_g, by_g, bw_g, bh_g = geometry["bbox"]
                geometry["bbox"] = [bx_g + rx0, by_g + ry0, bw_g, bh_g]
                if geometry["obb_points"] is not None:
                    geometry["obb_points"] = [
                        [round(pt[0] + rx0, 2), round(pt[1] + ry0, 2)]
                        for pt in geometry["obb_points"]
                    ]
        else:
            geometry = {
                "area_px": 0,
                "area_pct": 0.0,
                "centroid_px": None,
                "centroid_norm": None,
                "bbox": None,
                "orientation_deg": None,
                "obb_points": None,
            }

        self._last_frame_ts_ms = float(timestamp_ms)
        elapsed_ms = max(1e-3, (time.perf_counter() - t_start) * 1000.0)
        fps_instant = round(1000.0 / elapsed_ms, 2)
        vlm_sync_age_ms = (
            round(max(0.0, float(timestamp_ms) - self._last_vlm_sync_ms), 2)
            if self._last_vlm_sync_ms is not None
            else None
        )

        return {
            "frame_idx": self._frame_idx,
            "timestamp_ms": round(float(timestamp_ms), 2),
            "status": self.status,
            "centroid_px": geometry["centroid_px"],
            "centroid_norm": geometry["centroid_norm"],
            "bbox": geometry["bbox"],
            "orientation_deg": geometry["orientation_deg"],
            "area_px": geometry["area_px"],
            "area_pct": geometry["area_pct"],
            "displacement_px": disp_px,
            "velocity_px_s": vel_px_s,
            "obb_points": geometry["obb_points"],
            "fps_instant": fps_instant,
            "latency_ms": round(elapsed_ms, 3),
            "vlm_sync_age_ms": vlm_sync_age_ms,
        }

    def get_last_mask(self) -> Optional[np.ndarray]:
        return self._last_mask_full


_DEFAULT_TRACKER: Optional[SegmenterTracker] = None


def process_frame(frame: np.ndarray, timestamp_ms: float, description: str) -> dict:
    """Module-level convenience wrapper matching the exact specification signature."""
    global _DEFAULT_TRACKER
    if _DEFAULT_TRACKER is None:
        _DEFAULT_TRACKER = SegmenterTracker()
    return _DEFAULT_TRACKER.process_frame(frame, timestamp_ms, description)


def draw_overlay(
    frame_bgr: np.ndarray,
    result: dict,
    mask: Optional[np.ndarray],
    prompt: str = "",
) -> np.ndarray:
    """
    Render semi-transparent mask, cleaned contour, oriented bounding box, centroid crosshair,
    principal-axis orientation arrow, status badge, and live FPS counter.
    """
    canvas = frame_bgr.copy()
    status = result["status"]
    badge_colors = {
        "TRACKING": (40, 200, 60),
        "REACQUIRING": (0, 180, 255),
        "LOST": (40, 40, 230),
    }
    color = badge_colors.get(status, (200, 200, 200))

    if mask is not None and result["area_px"] > 0:
        fg = mask > 0
        tint = np.array([30, 230, 120], dtype=np.float32)
        canvas_f = canvas.astype(np.float32)
        canvas_f[fg] = 0.62 * canvas_f[fg] + 0.38 * tint
        canvas = np.clip(canvas_f, 0, 255).astype(np.uint8)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (0, 255, 160), 2)

        if result.get("obb_points"):
            pts = np.array(result["obb_points"], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], True, (255, 220, 0), 2)

        if result.get("bbox"):
            bx, by, bw, bh = result["bbox"]
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (255, 160, 40), 1)

        if result.get("centroid_px"):
            cx, cy = int(round(result["centroid_px"][0])), int(round(result["centroid_px"][1]))
            cv2.drawMarker(canvas, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
            theta = math.radians(result["orientation_deg"] or 0.0)
            ax = int(round(cx + 42 * math.cos(theta)))
            ay = int(round(cy + 42 * math.sin(theta)))
            cv2.arrowedLine(canvas, (cx, cy), (ax, ay), (0, 120, 255), 2, tipLength=0.28)

    # Top HUD bar
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 54), (20, 22, 28), -1)
    cv2.rectangle(canvas, (10, 10), (156, 44), color, -1)
    cv2.putText(canvas, status, (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (15, 15, 15), 2, cv2.LINE_AA)

    info = (
        f"FPS: {result['fps_instant']:.1f} | Area: {result['area_px']}px ({result['area_pct']:.1f}%)"
        f" | Angle: {result['orientation_deg'] if result['orientation_deg'] is not None else '--'} deg"
    )
    cv2.putText(canvas, info, (170, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 240, 245), 1, cv2.LINE_AA)
    prompt_line = f"Prompt: {prompt[:64]}" if prompt else ""
    vlm_age = f" | VLM age: {result['vlm_sync_age_ms']:.0f}ms" if result["vlm_sync_age_ms"] is not None else ""
    cv2.putText(canvas, f"{prompt_line}{vlm_age}", (170, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 195, 215), 1, cv2.LINE_AA)
    return canvas
