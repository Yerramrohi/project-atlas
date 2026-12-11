"""
Pluggable Asynchronous Plain-English VLM/LLM Grounding Adapter (Level 3).

Supports:
  1. Live VLM API mode (OpenAI-compatible /chat/completions OR Gemini REST :generateContent)
     configured strictly via environment variables / .env:
       - VISION_API_URL
       - VISION_API_KEY
       - VISION_MODEL
       - VISION_API_PROVIDER (auto | openai | gemini)
  2. Offline / Mock mode (--mode mock or automatic fallback when VISION_API_KEY is unset):
     - Reads optional --mock-json file/payload, OR
     - Runs a deterministic local color + spatial-hint grounder for offline testing.

All live/mock grounding calls can execute inside a background worker thread so the
high-FPS local segmentation loop is NEVER blocked.
"""

from __future__ import annotations

import base64
import json
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np


GROUNDING_SYSTEM_PROMPT = """You are a robotics perception grounding module.
Given an image and a plain-English description of a target object, locate that exact object.
Respond ONLY with valid JSON matching this schema (no markdown fences):
{
  "found": true or false,
  "label": "short matched object name",
  "bbox_norm": [x_min, y_min, width, height],
  "seed_point_norm": [cx, cy],
  "confidence": 0.0 to 1.0,
  "reason": "brief explanation"
}
Coordinates must be normalized in [0.0, 1.0] where (0, 0) is top-left and (1, 1) is bottom-right.
If the described object is NOT present or clearly occluded, return {"found": false, "bbox_norm": null, "seed_point_norm": null, "confidence": 0.0, "label": "", "reason": "not visible"}."""


def load_dotenv_files() -> None:
    """Load key=value pairs from .env files without overriding already-set env vars."""
    candidates = [
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
        except OSError:
            pass


@dataclass
class GroundingResult:
    found: bool
    bbox_norm: Optional[list[float]] = None
    seed_point_norm: Optional[list[float]] = None
    confidence: float = 0.0
    label: str = ""
    reason: str = ""
    source: str = "mock"
    issued_timestamp_ms: float = 0.0
    completed_timestamp_ms: float = 0.0
    latency_ms: float = 0.0
    generation: int = 0
    extra: dict = field(default_factory=dict)


def _extract_json_object(text: str) -> dict:
    """Parse JSON from raw model output, tolerating optional markdown code fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", cleaned)
        if not m:
            raise
        return json.loads(m.group(0))


def _normalize_grounding_payload(payload: dict, source: str) -> GroundingResult:
    found = bool(payload.get("found", False))
    bbox = payload.get("bbox_norm")
    seed = payload.get("seed_point_norm")

    if found and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        x, y, w, h = [float(v) for v in bbox]
        x = max(0.0, min(1.0, x))
        y = max(0.0, min(1.0, y))
        w = max(0.0, min(1.0 - x, w))
        h = max(0.0, min(1.0 - y, h))
        if w <= 1e-3 or h <= 1e-3:
            found = False
            bbox = None
        else:
            bbox = [x, y, w, h]
            if not (isinstance(seed, (list, tuple)) and len(seed) == 2):
                seed = [x + 0.5 * w, y + 0.5 * h]
            else:
                seed = [max(0.0, min(1.0, float(seed[0]))), max(0.0, min(1.0, float(seed[1])))]
    else:
        found = False
        bbox = None
        seed = None

    return GroundingResult(
        found=found,
        bbox_norm=bbox,
        seed_point_norm=seed,
        confidence=float(payload.get("confidence", 0.9 if found else 0.0)),
        label=str(payload.get("label", "")),
        reason=str(payload.get("reason", "")),
        source=source,
    )


# ---------------------------------------------------------------------------
# Offline Heuristic Grounder (zero API key required for local tests)
# ---------------------------------------------------------------------------

_COLOR_HSV_RANGES = {
    "red": [((0, 95, 70), (10, 255, 255)), ((165, 95, 70), (180, 255, 255))],
    "crimson": [((0, 95, 70), (10, 255, 255)), ((165, 95, 70), (180, 255, 255))],
    "orange": [((10, 110, 80), (22, 255, 255))],
    "yellow": [((22, 100, 80), (36, 255, 255))],
    "green": [((38, 70, 55), (85, 255, 255))],
    "cyan": [((85, 80, 70), (102, 255, 255))],
    "teal": [((82, 70, 60), (100, 255, 255))],
    "blue": [((100, 85, 60), (132, 255, 255))],
    "purple": [((132, 60, 50), (162, 255, 255))],
    "magenta": [((145, 80, 70), (168, 255, 255))],
    "silver": [((0, 0, 130), (180, 45, 235))],
    "gray": [((0, 0, 80), (180, 45, 200))],
    "grey": [((0, 0, 80), (180, 45, 200))],
    "white": [((0, 0, 210), (180, 40, 255))],
    "black": [((0, 0, 0), (180, 255, 55))],
}


def offline_heuristic_ground(frame_bgr: np.ndarray, description: str) -> GroundingResult:
    """
    Lightweight local grounding from color & spatial keywords for offline/mock testing.
    Handles descriptions like 'the red coffee mug near the left edge' without an API key.
    """
    h, w = frame_bgr.shape[:2]
    desc = description.lower()
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    matched_colors = [c for c in _COLOR_HSV_RANGES if re.search(rf"\b{re.escape(c)}\b", desc)]
    if matched_colors:
        mask = np.zeros((h, w), dtype=np.uint8)
        for cname in matched_colors:
            for lo, hi in _COLOR_HSV_RANGES[cname]:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
    else:
        # Fallback: salient saturated objects against background
        sat = hsv[:, :, 1]
        _, mask = cv2.threshold(sat, 75, 255, cv2.THRESH_BINARY)

    k3 = np.ones((3, 3), dtype=np.uint8)
    k5 = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(120, int(0.0012 * h * w))

    want_left = bool(re.search(r"\bleft\b", desc))
    want_right = bool(re.search(r"\bright\b", desc))
    want_top = bool(re.search(r"\b(top|upper)\b", desc))
    want_bottom = bool(re.search(r"\b(bottom|lower)\b", desc))

    best_score = -1e9
    best_box = None
    best_center = None

    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        bx, by, bw, bh, _ = stats[idx]
        # Reject full-frame background components
        if area > 0.70 * h * w:
            continue
        cx, cy = centroids[idx]
        nx, ny = cx / w, cy / h

        score = float(area) / (h * w)
        if want_left:
            score += 1.5 * (1.0 - nx)
        if want_right:
            score += 1.5 * nx
        if want_top:
            score += 1.5 * (1.0 - ny)
        if want_bottom:
            score += 1.5 * ny

        if score > best_score:
            best_score = score
            best_box = [bx / w, by / h, bw / w, bh / h]
            best_center = [nx, ny]

    if best_box is None:
        return GroundingResult(
            found=False,
            confidence=0.0,
            label="",
            reason="offline_heuristic: no matching region found",
            source="mock-heuristic",
        )

    return GroundingResult(
        found=True,
        bbox_norm=best_box,
        seed_point_norm=best_center,
        confidence=0.88,
        label=description[:48],
        reason="offline_heuristic matched color/spatial cues",
        source="mock-heuristic",
    )


class VisionGrounder:
    """
    Pluggable plain-English grounding client supporting OpenAI-compatible & Gemini REST APIs,
    JSON mock files, and offline heuristic grounding.
    """

    def __init__(
        self,
        mode: str = "auto",
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        mock_json_path: Optional[str] = None,
        simulated_delay_ms: float = 0.0,
        timeout_s: float = 12.0,
        custom_fn: Optional[Callable[[np.ndarray, str], GroundingResult]] = None,
    ) -> None:
        load_dotenv_files()
        self.api_url = (api_url or os.environ.get("VISION_API_URL") or "").strip()
        self.api_key = (api_key or os.environ.get("VISION_API_KEY") or "").strip()
        self.model = (model or os.environ.get("VISION_MODEL") or "gemini-2.5-flash").strip()
        self.provider = (provider or os.environ.get("VISION_API_PROVIDER") or "auto").strip().lower()
        self.simulated_delay_ms = max(0.0, float(simulated_delay_ms))
        self.timeout_s = float(timeout_s)
        self.custom_fn = custom_fn
        self._mock_records = self._load_mock_json(mock_json_path) if mock_json_path else None
        self._mock_cursor = 0

        if mode == "auto":
            self.mode = "api" if (self.api_key and self.api_url) else "mock"
        else:
            self.mode = mode

        if self.mode == "api" and (not self.api_key or not self.api_url):
            raise ValueError(
                "VisionGrounder mode='api' requires VISION_API_URL and VISION_API_KEY environment variables."
            )

    @staticmethod
    def _load_mock_json(path_or_json: str) -> list[dict]:
        p = Path(path_or_json)
        raw = p.read_text(encoding="utf-8") if p.is_file() else path_or_json
        data = json.loads(raw)
        return data if isinstance(data, list) else [data]

    def _detect_provider(self) -> str:
        if self.provider in ("openai", "gemini"):
            return self.provider
        url_l = self.api_url.lower()
        if "generativelanguage.googleapis.com" in url_l or ":generatecontent" in url_l:
            return "gemini"
        return "openai"

    def ground_sync(self, frame_bgr: np.ndarray, description: str) -> GroundingResult:
        """Synchronously ground `description` on `frame_bgr` (call from worker thread!)."""
        t0 = time.perf_counter()
        if self.simulated_delay_ms > 0:
            time.sleep(self.simulated_delay_ms / 1000.0)

        if self.custom_fn is not None:
            res = self.custom_fn(frame_bgr, description)
            res.latency_ms = (time.perf_counter() - t0) * 1000.0
            return res

        if self._mock_records is not None:
            idx = min(self._mock_cursor, len(self._mock_records) - 1)
            self._mock_cursor += 1
            res = _normalize_grounding_payload(self._mock_records[idx], source="mock-json")
            res.latency_ms = (time.perf_counter() - t0) * 1000.0
            return res

        if self.mode == "mock":
            res = offline_heuristic_ground(frame_bgr, description)
            res.latency_ms = (time.perf_counter() - t0) * 1000.0
            return res

        # Live VLM/LLM API request
        res = self._call_live_vlm(frame_bgr, description)
        res.latency_ms = (time.perf_counter() - t0) * 1000.0
        return res

    def _encode_frame_jpeg_b64(self, frame_bgr: np.ndarray, max_dim: int = 768) -> str:
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, max_dim / max(h, w))
        resized = (
            cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else frame_bgr
        )
        ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("Failed to JPEG-encode frame for VLM grounding.")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _call_live_vlm(self, frame_bgr: np.ndarray, description: str) -> GroundingResult:
        b64_img = self._encode_frame_jpeg_b64(frame_bgr)
        provider = self._detect_provider()
        user_text = f"Target object description: {description}"

        if provider == "gemini":
            url = self.api_url
            if "{model}" in url:
                url = url.replace("{model}", self.model)
            if "key=" not in url:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}key={self.api_key}"
            body = {
                "contents": [
                    {
                        "parts": [
                            {"text": f"{GROUNDING_SYSTEM_PROMPT}\n\n{user_text}"},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                        ]
                    }
                ],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                },
            }
            headers = {"Content-Type": "application/json"}
        else:
            url = self.api_url
            body = {
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_text},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                            },
                        ],
                    },
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        ctx = ssl.create_default_context()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s, context=ctx) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            return GroundingResult(
                found=False,
                confidence=0.0,
                reason=f"API request failed: {exc}",
                source=f"api-{provider}-error",
            )

        try:
            if provider == "gemini":
                text_out = raw["candidates"][0]["content"]["parts"][0]["text"]
            else:
                text_out = raw["choices"][0]["message"]["content"]
            parsed = _extract_json_object(text_out)
            return _normalize_grounding_payload(parsed, source=f"api-{provider}")
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            return GroundingResult(
                found=False,
                confidence=0.0,
                reason=f"Malformed VLM JSON: {exc}",
                source=f"api-{provider}-parse-error",
            )


class AsyncGroundingWorker:
    """
    Non-blocking background worker around VisionGrounder.
    Guarantees the frame loop NEVER waits on slow VLM network/model calls.
    """

    def __init__(self, grounder: VisionGrounder, min_interval_ms: float = 800.0) -> None:
        self.grounder = grounder
        self.min_interval_ms = float(min_interval_ms)
        self._lock = threading.Lock()
        self._in_flight = False
        self._last_request_ts_ms = -1e9
        self._last_result: Optional[GroundingResult] = None
        self._generation = 0
        self._delivered_generation = 0
        self._thread: Optional[threading.Thread] = None

    def is_busy(self) -> bool:
        with self._lock:
            return self._in_flight

    def maybe_trigger(
        self,
        frame_bgr: np.ndarray,
        description: str,
        timestamp_ms: float,
        force: bool = False,
    ) -> bool:
        """Launch async grounding if idle and stream-time cooldown elapsed. Never blocks."""
        with self._lock:
            if self._in_flight:
                return False
            if not force and (float(timestamp_ms) - self._last_request_ts_ms) < self.min_interval_ms:
                return False
            self._in_flight = True
            self._last_request_ts_ms = float(timestamp_ms)

        frame_copy = frame_bgr.copy()

        def _worker() -> None:
            try:
                res = self.grounder.ground_sync(frame_copy, description)
                res.issued_timestamp_ms = float(timestamp_ms)
                res.completed_timestamp_ms = float(timestamp_ms) + res.latency_ms
            except Exception as exc:  # pragma: no cover - defensive guard
                res = GroundingResult(found=False, reason=str(exc), source="worker-error")
            with self._lock:
                self._generation += 1
                res.generation = self._generation
                self._last_result = res
                self._in_flight = False

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()
        return True

    def poll_latest(self) -> Optional[GroundingResult]:
        """Return newest GroundingResult if unseen since last poll, else None."""
        with self._lock:
            if self._last_result is None or self._generation == self._delivered_generation:
                return None
            self._delivered_generation = self._generation
            return self._last_result

    def wait_current(self, timeout_s: float = 5.0) -> Optional[GroundingResult]:
        """Optional helper for unit tests/startup warmups to wait for in-flight thread."""
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout_s)
        return self.poll_latest()
