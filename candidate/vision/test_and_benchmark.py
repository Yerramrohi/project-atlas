"""
Automated Verification & CPU FPS Benchmark for Level 3 Vision Pipeline.

Covers:
  1. Synthetic rotated-shape unit test verifying centroid, area, and orientation angle.
  2. End-to-end sample video clip (with distractors, rotation, and an absence/occlusion
     window verifying TRACKING -> LOST -> REACQUIRING -> TRACKING) producing tracks.jsonl
     and annotated.mp4, plus live frame-directory stream verification.
  3. Non-blocking async VLM latency test (450 ms simulated API delay must not block loop).
  4. Sustained CPU sampling-rate benchmark (>= 15 FPS at 640x480).
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from grounder import VisionGrounder
from runner import run_pipeline
from segmenter_tracker import SegmenterTracker, extract_mask_geometry


def test_mask_geometry_unit() -> dict:
    w, h = 640, 480
    rect_w, rect_h = 140.0, 46.0
    cases = [
        ((210.0, 180.0), 0.0),
        ((320.0, 240.0), 30.0),
        ((410.0, 290.0), -45.0),
        ((275.0, 310.0), 67.5),
    ]
    max_centroid_err = 0.0
    max_angle_err = 0.0
    max_area_err_pct = 0.0

    for center, angle_deg in cases:
        mask = np.zeros((h, w), dtype=np.uint8)
        box = cv2.boxPoints((center, (rect_w, rect_h), angle_deg))
        cv2.fillPoly(mask, [np.int32(np.round(box))], 255)

        geo = extract_mask_geometry(mask)
        c_err = math.hypot(geo["centroid_px"][0] - center[0], geo["centroid_px"][1] - center[1])

        # Handle periodic 180-deg symmetry of principal axis
        diff = abs(geo["orientation_deg"] - angle_deg) % 180.0
        a_err = min(diff, 180.0 - diff)
        exact_mask_area = int(np.count_nonzero(mask))
        area_err_pct = 100.0 * abs(geo["area_px"] - exact_mask_area) / max(1, exact_mask_area)

        max_centroid_err = max(max_centroid_err, c_err)
        max_angle_err = max(max_angle_err, a_err)
        max_area_err_pct = max(max_area_err_pct, area_err_pct)

        assert c_err < 1.0, f"Centroid error {c_err:.2f}px >= 1.0px for angle {angle_deg}"
        assert a_err < 1.5, f"Orientation error {a_err:.2f}deg >= 1.5deg for angle {angle_deg}"
        assert geo["area_px"] == exact_mask_area, f"Area mismatch {geo['area_px']} != {exact_mask_area}"

    return {
        "passed": True,
        "cases": len(cases),
        "max_centroid_err_px": round(max_centroid_err, 3),
        "max_angle_err_deg": round(max_angle_err, 3),
        "max_area_err_pct": round(max_area_err_pct, 3),
    }


def _render_synthetic_frame(
    idx: int,
    total: int = 135,
    w: int = 640,
    h: int = 480,
) -> tuple[np.ndarray, bool, tuple[float, float] | None]:
    # Textured workbench background
    rng = np.random.default_rng(1000 + idx)
    bg = np.full((h, w, 3), (210, 205, 198), dtype=np.uint8)
    # Subtle grid lines on workbench
    for gx in range(40, w, 80):
        cv2.line(bg, (gx, 0), (gx, h), (195, 190, 185), 1)
    for gy in range(40, h, 80):
        cv2.line(bg, (0, gy), (w, gy), (195, 190, 185), 1)

    # Distractor 1: Blue box on right side
    cv2.rectangle(bg, (470, 80), (570, 165), (205, 95, 40), -1)
    # Distractor 2: Green cylinder near bottom
    cv2.circle(bg, (330, 405), 34, (65, 165, 55), -1)

    # Target: Red energy canister near left edge initially (frames 0..49),
    # absent/removed during frames 50..84, re-entering frames 85..134
    absent = 50 <= idx <= 84
    target_center = None
    if not absent:
        if idx < 50:
            t = idx / 49.0
            cx = 115.0 + 185.0 * t
            cy = 230.0 + 35.0 * math.sin(t * math.pi)
            ang = -15.0 + 65.0 * t
        else:
            t = (idx - 85) / float(total - 1 - 85)
            cx = 340.0 + 110.0 * t
            cy = 260.0 - 55.0 * t
            ang = 25.0 - 40.0 * t
        target_center = (cx, cy)
        box = cv2.boxPoints(((cx, cy), (92.0, 42.0), ang))
        cv2.fillPoly(bg, [np.int32(np.round(box))], (35, 38, 215))  # BGR red
        # Add specular highlight band inside canister so it's realistic non-flat color
        inner = cv2.boxPoints(((cx, cy), (66.0, 10.0), ang))
        cv2.fillPoly(bg, [np.int32(np.round(inner))], (65, 72, 235))

    noise = rng.integers(-6, 7, size=bg.shape, dtype=np.int16)
    noisy = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return noisy, not absent, target_center


def generate_sample_video(video_path: Path, num_frames: int = 135, fps: float = 30.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (640, 480))
    for idx in range(num_frames):
        frame, _, _ = _render_synthetic_frame(idx, total=num_frames)
        writer.write(frame)
    writer.release()


def test_end_to_end_video_and_live_stream() -> dict:
    sample_video = VISION_DIR / "sample_clip.mp4"
    generate_sample_video(sample_video, num_frames=135, fps=30.0)

    prompt = "the red energy canister near the left edge"
    summary = run_pipeline(
        prompt=prompt,
        video_path=str(sample_video),
        out_dir=VISION_DIR / "out",
        mode="mock",
        vlm_interval_ms=600.0,
        write_video=True,
        wait_initial=True,
    )

    tracks_path = Path(summary["tracks_path"])
    annotated_path = Path(summary["annotated_path"])
    assert tracks_path.is_file(), "tracks.jsonl was not generated"
    assert annotated_path.is_file() and annotated_path.stat().st_size > 1000, "annotated.mp4 missing/empty"

    records = [json.loads(line) for line in tracks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 135, f"Expected 135 records, got {len(records)}"

    required_keys = {
        "frame_idx",
        "timestamp_ms",
        "status",
        "centroid_px",
        "centroid_norm",
        "bbox",
        "orientation_deg",
        "area_px",
        "area_pct",
        "fps_instant",
        "vlm_sync_age_ms",
    }
    for r in records:
        assert required_keys.issubset(r.keys()), f"Missing required keys in record: {r.keys()}"

    phase1_tracking = sum(1 for r in records[0:48] if r["status"] == "TRACKING" and r["area_px"] > 500)
    phase2_lost = sum(1 for r in records[54:84] if r["status"] == "LOST" and r["area_px"] == 0 and r["centroid_px"] is None)
    phase3_reacquired = sum(1 for r in records[95:135] if r["status"] == "TRACKING" and r["area_px"] > 500)

    assert phase1_tracking >= 40, f"Phase 1 tracking count too low: {phase1_tracking}"
    assert phase2_lost >= 20, f"Phase 2 LOST (zero mask) count too low: {phase2_lost}"
    assert phase3_reacquired >= 25, f"Phase 3 re-acquisition count too low: {phase3_reacquired}"

    # Verify live frame-directory stream mode uses identical process_frame path
    tmp_dir = Path(tempfile.mkdtemp(prefix="atlas_l3_live_"))
    try:
        for i in range(15):
            fr, _, _ = _render_synthetic_frame(i)
            cv2.imwrite(str(tmp_dir / f"frame_{i:04d}.png"), fr)
        live_out = tmp_dir / "out"
        live_summary = run_pipeline(
            prompt=prompt,
            live_source=str(tmp_dir),
            out_dir=live_out,
            mode="mock",
            write_video=False,
            wait_initial=True,
        )
        assert live_summary["frames_processed"] == 15
        assert live_summary["status_counts"]["TRACKING"] >= 12
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "passed": True,
        "video_frames": len(records),
        "phase1_tracking": phase1_tracking,
        "phase2_lost_no_hallucination": phase2_lost,
        "phase3_reacquired_tracking": phase3_reacquired,
        "live_dir_tracking": live_summary["status_counts"]["TRACKING"],
        "video_avg_fps": summary["sustained_fps"],
        "video_p95_ms": summary["p95_latency_ms"],
    }


def test_async_non_blocking_vlm_and_cpu_fps() -> dict:
    frames = [_render_synthetic_frame(i % 45)[0] for i in range(180)]
    grounder = VisionGrounder(mode="mock", simulated_delay_ms=450.0)
    tracker = SegmenterTracker(
        grounder=grounder,
        vlm_keyframe_interval_ms=800.0,
        vlm_min_cooldown_ms=500.0,
    )

    # Warm startup once so initial grounding completes, then run 180 frames at 30ms step
    # with background VLM refreshes taking 450 ms per call
    tracker.process_frame(frames[0], 0.0, "the red energy canister near the left edge", wait_initial_grounding=True)

    latencies = []
    t_wall0 = time.perf_counter()
    for i in range(180):
        res = tracker.process_frame(
            frames[i],
            (i + 1) * 33.33,
            "the red energy canister near the left edge",
            wait_initial_grounding=False,
        )
        latencies.append(res["latency_ms"])
    total_wall_s = time.perf_counter() - t_wall0

    avg_ms = float(np.mean(latencies))
    p95_ms = float(np.percentile(latencies, 95))
    sustained_fps = len(frames) / max(1e-6, total_wall_s)

    assert p95_ms < 40.0, f"Frame loop blocked or too slow: p95={p95_ms:.2f} ms"
    assert sustained_fps >= 15.0, f"Sustained CPU FPS {sustained_fps:.2f} < 15.0 FPS"

    return {
        "passed": True,
        "frames_benchmarked": len(frames),
        "simulated_vlm_delay_ms": 450.0,
        "avg_latency_ms": round(avg_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "sustained_cpu_fps": round(sustained_fps, 2),
    }


def main() -> int:
    results = {
        "mask_geometry_unit_test": test_mask_geometry_unit(),
        "end_to_end_video_and_live_test": test_end_to_end_video_and_live_stream(),
        "async_nonblocking_and_fps_benchmark": test_async_non_blocking_vlm_and_cpu_fps(),
    }
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
