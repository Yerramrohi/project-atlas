"""
Dual-Mode Vision Pipeline Runner (Level 3).

Supports both:
  - Complete video files:        --video path/to/video.mp4
  - Live frame-by-frame streams: --live 0  (webcam index)
                                 --live path/to/frame_dir
                                 --live http://.../stream  (RTSP / MJPEG URL)

Both modes route every frame through the identical `SegmenterTracker.process_frame()` API,
emitting `tracks.jsonl` and `annotated.mp4` inside `--out-dir` (default `candidate/vision/out`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from grounder import VisionGrounder
from segmenter_tracker import SegmenterTracker, draw_overlay


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _iter_video_frames(video_path: str) -> tuple[Iterator[tuple[np.ndarray, float]], float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0

    def _gen() -> Iterator[tuple[np.ndarray, float]]:
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                ts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                if idx > 0 and ts_ms <= 0.0:
                    ts_ms = idx * (1000.0 / fps)
                elif idx == 0:
                    ts_ms = 0.0
                idx += 1
                yield frame, ts_ms
        finally:
            cap.release()

    return _gen(), fps


def _iter_live_frames(source: str, poll_fps: float = 30.0) -> tuple[Iterator[tuple[np.ndarray, float]], float]:
    src_path = Path(source)
    if src_path.is_dir():
        files = sorted(p for p in src_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not files:
            raise FileNotFoundError(f"No image frames found in directory: {source}")

        def _gen_dir() -> Iterator[tuple[np.ndarray, float]]:
            step_ms = 1000.0 / poll_fps
            for idx, img_path in enumerate(files):
                frame = cv2.imread(str(img_path))
                if frame is not None:
                    yield frame, idx * step_ms

        return _gen_dir(), poll_fps

    # Camera index (e.g., "0") or RTSP/HTTP stream URL
    cam_arg: int | str = int(source) if source.isdigit() else source
    cap = None
    first_frame = None

    if isinstance(cam_arg, int) and sys.platform.startswith("win"):
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]

    for backend in backends:
        candidate = cv2.VideoCapture(cam_arg, backend) if backend != cv2.CAP_ANY else cv2.VideoCapture(cam_arg)
        if candidate.isOpened():
            ok, fr = candidate.read()
            if ok and fr is not None:
                cap = candidate
                first_frame = fr
                break
        candidate.release()

    if cap is None or first_frame is None:
        raise RuntimeError(
            f"Could not read frames from camera/stream '{source}'. "
            "Close other apps using the webcam (such as Windows Camera) or try --live 1."
        )

    fps = float(cap.get(cv2.CAP_PROP_FPS) or poll_fps)
    if fps <= 1.0 or fps > 240.0:
        fps = poll_fps

    def _gen_cam() -> Iterator[tuple[np.ndarray, float]]:
        t0 = time.perf_counter()
        try:
            yield first_frame, 0.0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, (time.perf_counter() - t0) * 1000.0
        finally:
            cap.release()

    return _gen_cam(), fps


def run_pipeline(
    prompt: str,
    video_path: Optional[str] = None,
    live_source: Optional[str] = None,
    out_dir: str | Path = VISION_DIR / "out",
    mode: str = "auto",
    mock_json: Optional[str] = None,
    vlm_interval_ms: float = 1500.0,
    max_frames: Optional[int] = None,
    write_video: bool = True,
    preview: bool = False,
    wait_initial: bool = True,
    simulated_vlm_delay_ms: float = 0.0,
) -> dict:
    if bool(video_path) == bool(live_source):
        raise ValueError("Specify exactly one of --video or --live.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tracks_path = out_path / "tracks.jsonl"
    annotated_path = out_path / "annotated.mp4"

    grounder = VisionGrounder(
        mode=mode,
        mock_json_path=mock_json,
        simulated_delay_ms=simulated_vlm_delay_ms,
    )
    tracker = SegmenterTracker(
        grounder=grounder,
        vlm_keyframe_interval_ms=vlm_interval_ms,
        vlm_min_cooldown_ms=200.0 if grounder.mode == "mock" else 600.0,
    )

    if video_path:
        frame_iter, fps = _iter_video_frames(video_path)
        source_label = f"video:{video_path}"
    else:
        frame_iter, fps = _iter_live_frames(live_source or "0")
        source_label = f"live:{live_source}"

    writer = None
    latencies_ms: list[float] = []
    status_counts = {"TRACKING": 0, "REACQUIRING": 0, "LOST": 0}
    frames_processed = 0

    with tracks_path.open("w", encoding="utf-8") as f_out:
        for frame, ts_ms in frame_iter:
            if max_frames is not None and frames_processed >= max_frames:
                break

            res = tracker.process_frame(
                frame,
                ts_ms,
                prompt,
                wait_initial_grounding=(wait_initial and frames_processed == 0),
            )
            frames_processed += 1
            latencies_ms.append(res["latency_ms"])
            status_counts[res["status"]] = status_counts.get(res["status"], 0) + 1

            # Persist required per-frame track record
            f_out.write(json.dumps(res) + "\n")

            if write_video or preview:
                vis = draw_overlay(frame, res, tracker.get_last_mask(), prompt=prompt)
                if write_video:
                    if writer is None:
                        h, w = vis.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(annotated_path), fourcc, fps, (w, h))
                    writer.write(vis)
                if preview:
                    cv2.imshow("ATLAS Level 3 Vision", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break

    if writer is not None:
        writer.release()
    if preview:
        cv2.destroyAllWindows()

    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    avg_fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0

    return {
        "source": source_label,
        "grounder_mode": grounder.mode,
        "prompt": prompt,
        "frames_processed": frames_processed,
        "avg_latency_ms": round(avg_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "sustained_fps": round(avg_fps, 2),
        "status_counts": status_counts,
        "tracks_path": str(tracks_path),
        "annotated_path": str(annotated_path) if write_video else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Level 3 Live Prompt-Driven Segmentation & Localization")
    parser.add_argument("--prompt", required=True, help="Plain-English target object description")
    parser.add_argument("--video", default=None, help="Path to input video file")
    parser.add_argument("--live", default=None, help="Live source: camera index (0), frame directory, or stream URL")
    parser.add_argument("--out-dir", default=str(VISION_DIR / "out"), help="Output directory for tracks.jsonl & annotated.mp4")
    parser.add_argument("--mode", default="auto", choices=["auto", "api", "mock"], help="Grounding mode")
    parser.add_argument("--mock-json", default=None, help="Optional mock VLM JSON file/string")
    parser.add_argument("--vlm-interval-ms", type=float, default=1500.0, help="Async VLM keyframe interval (ms)")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit")
    parser.add_argument("--no-video-out", action="store_true", help="Skip rendering annotated.mp4")
    parser.add_argument("--preview", action="store_true", help="Show live preview window (press q to quit)")
    args = parser.parse_args()

    summary = run_pipeline(
        prompt=args.prompt,
        video_path=args.video,
        live_source=args.live,
        out_dir=args.out_dir,
        mode=args.mode,
        mock_json=args.mock_json,
        vlm_interval_ms=args.vlm_interval_ms,
        max_frames=args.max_frames,
        write_video=not args.no_video_out,
        preview=args.preview,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
