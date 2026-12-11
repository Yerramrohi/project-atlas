# Level 3 — Live Prompt-Driven Object Segmentation & Localization

Modular high-FPS computer vision pipeline under `candidate/vision/` that locates, segments, and tracks any object described in plain English across **both** complete video files and live frame-by-frame streams.

## Files
- `grounder.py` — `VisionGrounder` + `AsyncGroundingWorker` (env-var configured OpenAI-compatible & Gemini REST API adapter + offline/mock grounding mode, running on a non-blocking daemon thread).
- `segmenter_tracker.py` — `SegmenterTracker.process_frame(frame, timestamp_ms, description)` combining adaptive FG/BG HS-histogram + Lab color-contrast segmentation, morphological cleaning (`3×3` open + `5×5` close), connected-component filtering, velocity prediction, and moment-based geometry extraction.
- `runner.py` — Dual-mode CLI (`--video` or `--live`) writing `out/tracks.jsonl` and `out/annotated.mp4`.
- `test_and_benchmark.py` — Unit tests (rotated mask geometry), end-to-end sample clip with absence/occlusion (`TRACKING → LOST → REACQUIRING → TRACKING`), live directory stream check, and async CPU FPS benchmark.
- `.env.example` — Template for `VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL`, and `VISION_API_PROVIDER`.
- `requirements.txt` — Python dependencies (`numpy`, `opencv-python`).

## 2-Minute Setup & Quickstart

```bash
pip install -r candidate/vision/requirements.txt
```

### 1. Offline Verification & FPS Benchmark (no API key needed)
```bash
python candidate/vision/test_and_benchmark.py
```

### 2. Run on a Video File (`--video`)
```bash
# Offline / mock mode:
python candidate/vision/runner.py --prompt "the red energy canister near the left edge" --video candidate/vision/sample_clip.mp4 --mode mock

# Live VLM API mode (set env vars or copy candidate/vision/.env.example to .env):
python candidate/vision/runner.py --prompt "the silver wrench" --video path/to/unseen.mp4 --mode api
```

### 3. Run on a Live Stream / Camera / Frame Directory (`--live`)
```bash
# Webcam index 0 with live preview window:
python candidate/vision/runner.py --prompt "the red coffee mug near the left edge" --live 0 --preview

# Directory of sequential frames or RTSP/HTTP stream URL:
python candidate/vision/runner.py --prompt "the person holding a backpack" --live path/to/frames_dir
```

## Live Evaluator API Drop-In
Set environment variables (or create `candidate/vision/.env`, never committed):
- `VISION_API_URL` — Gemini REST (`https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent`) or OpenAI-compatible (`/v1/chat/completions`) endpoint
- `VISION_API_KEY` — Evaluator-supplied API key
- `VISION_MODEL` — Model name (e.g., `gemini-2.5-flash`, `gpt-4o-mini`)
- `VISION_API_PROVIDER` — `auto` (default), `gemini`, or `openai`

Outputs are written to `candidate/vision/out/tracks.jsonl` and `candidate/vision/out/annotated.mp4`.
