"""Live camera ghost-overlay alignment viewer for real-robot evals and camera setup.

Subscribes read-only to a camera topic (default `camera_top/rgb`) on the running
`rr-session` ZMQ bus (`tcp://127.0.0.1:5556`) and serves a lightweight web UI
(default `http://0.0.0.0:8081`) that overlays reference frames on top of the live
feed with opacity, difference-blend, and blink controls.

Supports two reference sources:
  1. Image directory (`--ref-dir`, optional `--manifest` JSON for labels/core filter):
       uv run python scripts/align_overlay_viewer.py --ref-dir /path/to/images
  2. LeRobot v3.0 dataset (`--dataset-root`, on-demand first-frame decoding via PyAV):
       uv run python scripts/align_overlay_viewer.py --dataset-root /path/to/dataset [--camera top]

Does not affect the running robot session and automatically follows session restarts.
"""

from __future__ import annotations

import argparse
import io
import json
import threading
import time
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import cv2
import numpy as np

from robots_realtime.runtime.transport.message_bus import DEFAULT_SUB_PORT
from robots_realtime.runtime.transport.subscriber import Subscriber

IMAGE_MIME_TYPES: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

HTML_PAGE = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Camera Alignment Overlay</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; background: #111318; color: #eef2f7;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    display: flex; flex-direction: column; height: 100vh; overflow: hidden;
  }
  .bar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    padding: 10px 14px; background: #1a1e26; border-bottom: 1px solid #2b3240;
  }
  select, button {
    background: #252b37; color: #eef2f7; border: 1px solid #3a4354;
    border-radius: 6px; padding: 6px 10px; font-size: 14px; cursor: pointer;
  }
  button:hover { background: #313a4a; }
  button.active { background: #2d7d4f; border-color: #4cc980; }
  label { font-size: 13px; color: #b7c2d0; display: flex; align-items: center; gap: 6px; }
  input[type=range] { width: 140px; accent-color: #4cc980; }
  .hidden { display: none !important; }
  .stage {
    flex: 1; display: flex; align-items: center; justify-content: center;
    padding: 10px; min-height: 0; position: relative;
  }
  .frame-wrap {
    position: relative; width: 100%; height: 100%;
    max-width: calc((100vh - 90px) * var(--aspect, 1.7791667));
    max-height: calc((100vw - 20px) / var(--aspect, 1.7791667));
    aspect-ratio: var(--aspect, 1.7791667);
    background: #000; border: 2px solid #2f3747; border-radius: 8px; overflow: hidden;
  }
  .frame-wrap img {
    position: absolute; inset: 0; width: 100%; height: 100%;
    object-fit: fill; user-select: none; -webkit-user-drag: none;
  }
  #ref { opacity: 0.45; pointer-events: none; transition: opacity 0.08s linear; }
  .badge {
    position: absolute; top: 10px; left: 10px; z-index: 5;
    background: rgba(15, 18, 24, 0.78); padding: 6px 10px; border-radius: 6px;
    font-size: 14px; font-weight: 600; border: 1px solid rgba(255,255,255,0.15);
  }
  .hint { margin-left: auto; font-size: 12px; color: #8c98aa; }
</style>
</head>
<body>
  <div class="bar">
    <button id="prev" title="이전 (←)">◀</button>
    <select id="setup"></select>
    <button id="next" title="다음 (→)">▶</button>
    <label id="coreWrap" class="hidden">Core만 <input id="coreOnly" type="checkbox" /></label>
    <label>투명도 <input id="alpha" type="range" min="0" max="100" value="45" /> <span id="alphaVal">45%</span></label>
    <button id="btnLive">0% (Live)</button>
    <button id="btnHalf" class="active">45%</button>
    <button id="btnRef">100% (Ref)</button>
    <button id="btnBlink">깜빡임 (Space)</button>
    <button id="btnDiff">차이 강조 (D)</button>
    <span class="hint">단축키: ←/→ 이동 · Space 깜빡임 · D 차이강조</span>
  </div>
  <div class="stage">
    <div class="frame-wrap" id="frameWrap">
      <div class="badge" id="badge">Loading...</div>
      <img id="live" src="/stream.mjpg" alt="live camera" />
      <img id="ref" alt="reference layout" />
    </div>
  </div>
<script>
let allItems = [];
let items = [];
let idx = 0;
let blinkTimer = null;
let blinkState = false;
let diffMode = false;

const sel = document.getElementById("setup");
const refImg = document.getElementById("ref");
const frameWrap = document.getElementById("frameWrap");
const alpha = document.getElementById("alpha");
const alphaVal = document.getElementById("alphaVal");
const badge = document.getElementById("badge");
const coreWrap = document.getElementById("coreWrap");
const coreOnly = document.getElementById("coreOnly");
const btnBlink = document.getElementById("btnBlink");
const btnDiff = document.getElementById("btnDiff");

refImg.addEventListener("load", () => {
  if (refImg.naturalWidth > 0 && refImg.naturalHeight > 0) {
    frameWrap.style.setProperty("--aspect", (refImg.naturalWidth / refImg.naturalHeight).toFixed(6));
  }
});

function setAlpha(pct) {
  stopBlink();
  alpha.value = pct;
  alphaVal.textContent = pct + "%";
  refImg.style.opacity = pct / 100;
  document.getElementById("btnLive").classList.toggle("active", pct === 0);
  document.getElementById("btnHalf").classList.toggle("active", pct === 45);
  document.getElementById("btnRef").classList.toggle("active", pct === 100);
}

function stopBlink() {
  if (blinkTimer) {
    clearInterval(blinkTimer);
    blinkTimer = null;
    btnBlink.classList.remove("active");
    refImg.style.opacity = alpha.value / 100;
  }
}

function toggleBlink() {
  if (blinkTimer) {
    stopBlink();
    return;
  }
  btnBlink.classList.add("active");
  blinkState = true;
  refImg.style.opacity = 1;
  blinkTimer = setInterval(() => {
    blinkState = !blinkState;
    refImg.style.opacity = blinkState ? 1 : 0;
  }, 500);
}

function toggleDiff() {
  diffMode = !diffMode;
  btnDiff.classList.toggle("active", diffMode);
  refImg.style.mixBlendMode = diffMode ? "difference" : "normal";
  if (diffMode && Number(alpha.value) < 80) setAlpha(100);
  if (!diffMode) setAlpha(45);
}

function formatOption(it) {
  const star = it.core ? "★ " : "";
  const parts = [star + it.id];
  if (it.tag) parts.push(`[${it.tag}]`);
  if (it.label && it.label !== it.id) parts.push(it.label);
  return parts.join(" ");
}

function renderList() {
  const prevKey = items[idx]?.key;
  items = coreOnly.checked ? allItems.filter(x => x.core) : allItems;
  sel.innerHTML = "";
  items.forEach((it, i) => {
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = formatOption(it);
    sel.appendChild(opt);
  });
  const found = items.findIndex(x => x.key === prevKey);
  idx = found >= 0 ? found : 0;
  selectIndex(idx);
}

function selectIndex(i) {
  if (!items.length) {
    badge.textContent = "No reference images";
    return;
  }
  idx = (i + items.length) % items.length;
  sel.value = idx;
  const it = items[idx];
  refImg.src = "/ref/" + encodeURIComponent(it.key);
  const parts = [it.id];
  if (it.tag) parts.push(it.tag);
  if (it.label && it.label !== it.id) parts.push(it.label);
  badge.textContent = parts.join(" · ");
}

alpha.addEventListener("input", () => setAlpha(Number(alpha.value)));
sel.addEventListener("change", () => selectIndex(Number(sel.value)));
coreOnly.addEventListener("change", renderList);
document.getElementById("prev").addEventListener("click", () => selectIndex(idx - 1));
document.getElementById("next").addEventListener("click", () => selectIndex(idx + 1));
document.getElementById("btnLive").addEventListener("click", () => setAlpha(0));
document.getElementById("btnHalf").addEventListener("click", () => setAlpha(45));
document.getElementById("btnRef").addEventListener("click", () => setAlpha(100));
btnBlink.addEventListener("click", toggleBlink);
btnDiff.addEventListener("click", toggleDiff);

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
  if (e.key === "ArrowLeft") selectIndex(idx - 1);
  else if (e.key === "ArrowRight") selectIndex(idx + 1);
  else if (e.key === " ") { e.preventDefault(); toggleBlink(); }
  else if (e.key === "d" || e.key === "D") toggleDiff();
});

fetch("/api/items").then(r => r.json()).then(data => {
  allItems = data;
  const hasCore = allItems.some(x => x.core);
  coreWrap.classList.toggle("hidden", !hasCore);
  renderList();
});
</script>
</body>
</html>
"""


class DirectoryReferenceSource:
    """Serve reference images from a local directory (optionally ordered/labeled by a manifest JSON)."""

    def __init__(self, ref_dir: Path, manifest_path: Path | None = None) -> None:
        if not ref_dir.is_dir():
            raise ValueError(f"Reference directory not found: {ref_dir}")
        self._ref_dir = ref_dir
        self._files: dict[str, Path] = {}
        self.items: list[dict[str, Any]] = []

        used_files: set[str] = set()
        if manifest_path is not None:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise ValueError(f"Manifest must be a JSON list of objects: {manifest_path}")
            for entry in raw:
                fname = str(entry["file"])
                if Path(fname).name != fname:
                    raise ValueError(f"Manifest file entry must be a basename, got {fname!r}")
                path = ref_dir / fname
                if not path.is_file() or path.suffix.lower() not in IMAGE_MIME_TYPES:
                    continue
                self._files[fname] = path
                used_files.add(fname)
                self.items.append(
                    {
                        "key": fname,
                        "id": str(entry.get("id") or path.stem),
                        "label": str(entry.get("label") or path.stem),
                        "tag": str(entry["tag"]) if entry.get("tag") else "",
                        "core": bool(entry.get("core", False)),
                    }
                )

        for path in sorted(ref_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_MIME_TYPES:
                continue
            if path.name in used_files:
                continue
            self._files[path.name] = path
            self.items.append(
                {
                    "key": path.name,
                    "id": path.stem,
                    "label": path.stem,
                    "tag": "",
                    "core": False,
                }
            )

        if not self.items:
            raise ValueError(f"No supported images ({', '.join(IMAGE_MIME_TYPES)}) found in {ref_dir}")

    def get_image(self, key: str) -> tuple[bytes, str] | None:
        path = self._files.get(key)
        if path is None:
            return None
        return path.read_bytes(), IMAGE_MIME_TYPES[path.suffix.lower()]


class LeRobotDatasetReferenceSource:
    """Serve episode first frames directly from any LeRobot v3.0 dataset directory."""

    def __init__(
        self,
        dataset_root: Path,
        *,
        camera: str | None = None,
        episodes: list[int] | None = None,
        cache_size: int = 64,
    ) -> None:
        import pyarrow.parquet as pq  # noqa: PLC0415

        if not dataset_root.is_dir():
            raise ValueError(f"Dataset root not found: {dataset_root}")
        self._root = dataset_root
        self._camera_key = self._resolve_camera_key(dataset_root, camera)
        self._cache_size = max(1, int(cache_size))
        self._cache: OrderedDict[str, bytes] = OrderedDict()
        self._lock = threading.Lock()

        parquet_files = sorted((dataset_root / "meta" / "episodes").glob("**/*.parquet"))
        if not parquet_files:
            raise ValueError(f"No meta/episodes/**/*.parquet files found under {dataset_root}")

        chunk_col = f"videos/{self._camera_key}/chunk_index"
        file_col = f"videos/{self._camera_key}/file_index"
        ts_col = f"videos/{self._camera_key}/from_timestamp"
        required = {"episode_index", chunk_col, file_col, ts_col}

        by_ep: dict[int, tuple[int, int, float]] = {}
        for pf in parquet_files:
            table = pq.read_table(pf)
            missing = required - set(table.column_names)
            if missing:
                raise ValueError(f"{pf} is missing columns for camera {self._camera_key!r}: {sorted(missing)}")
            for row in table.select(list(required)).to_pylist():
                ep = int(row["episode_index"])
                by_ep[ep] = (int(row[chunk_col]), int(row[file_col]), float(row[ts_col]))

        if episodes is not None:
            missing_eps = [e for e in episodes if e not in by_ep]
            if missing_eps:
                raise ValueError(f"Requested episodes not found in dataset: {missing_eps}")
            ordered_eps = list(episodes)
        else:
            ordered_eps = sorted(by_ep)

        if not ordered_eps:
            raise ValueError(f"No episodes found in dataset {dataset_root}")

        cam_short = self._camera_key.rsplit(".", 1)[-1]
        self._ep_index: dict[str, tuple[int, int, float]] = {}
        self.items: list[dict[str, Any]] = []
        for ep in ordered_eps:
            key = f"ep_{ep:04d}.jpg"
            self._ep_index[key] = by_ep[ep]
            self.items.append(
                {
                    "key": key,
                    "id": f"ep {ep:03d}",
                    "label": f"{dataset_root.name} ({cam_short})",
                    "tag": "",
                    "core": False,
                }
            )

    @staticmethod
    def _resolve_camera_key(dataset_root: Path, camera: str | None) -> str:
        available: list[str] = []
        info_path = dataset_root / "meta" / "info.json"
        if info_path.is_file():
            info = json.loads(info_path.read_text(encoding="utf-8"))
            for k, spec in (info.get("features") or {}).items():
                if isinstance(spec, dict) and spec.get("dtype") == "video":
                    available.append(k)
        if not available and (dataset_root / "videos").is_dir():
            available = sorted(p.name for p in (dataset_root / "videos").iterdir() if p.is_dir())
        if not available:
            raise ValueError(f"No video camera keys found under {dataset_root}")

        if camera is None:
            for key in available:
                if key == "observation.images.top" or key.rsplit(".", 1)[-1] == "top":
                    return key
            return available[0]

        if camera in available:
            return camera
        prefixed = f"observation.images.{camera}"
        if prefixed in available:
            return prefixed
        raise ValueError(f"Camera {camera!r} not found in dataset. Available: {available}")

    def _decode_first_frame(self, chunk_idx: int, file_idx: int, from_ts: float) -> bytes:
        import av  # noqa: PLC0415

        mp4 = self._root / "videos" / self._camera_key / f"chunk-{chunk_idx:03d}" / f"file-{file_idx:03d}.mp4"
        if not mp4.is_file():
            raise FileNotFoundError(f"Video file not found: {mp4}")
        with av.open(str(mp4)) as container:
            stream = container.streams.video[0]
            tb = float(stream.time_base)
            target = max(0, int((from_ts - 0.05) / tb))
            container.seek(target, stream=stream, backward=True, any_frame=False)
            chosen = None
            for frame in container.decode(stream):
                fts = float(frame.pts * stream.time_base) if frame.pts is not None else from_ts
                chosen = frame
                if fts >= from_ts - 1e-3:
                    break
            if chosen is None:
                raise RuntimeError(f"Could not decode frame at ts={from_ts} from {mp4}")
            buf = io.BytesIO()
            chosen.to_image().save(buf, format="JPEG", quality=90)
            return buf.getvalue()

    def get_image(self, key: str) -> tuple[bytes, str] | None:
        meta = self._ep_index.get(key)
        if meta is None:
            return None
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached, "image/jpeg"
            raw = self._decode_first_frame(*meta)
            self._cache[key] = raw
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return raw, "image/jpeg"


class FrameGrabber:
    def __init__(self, topic: str, host: str, port: int, quality: int = 80) -> None:
        self._topic = topic
        self._quality = quality
        self._sub = Subscriber([topic], host=host, port=port)
        self._latest_jpg: bytes | None = None
        self._latest_ts: float = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="OverlayEncoder")
        self._thread.start()

    def _placeholder(self, text: str) -> bytes:
        img = np.zeros((480, 854, 3), dtype=np.uint8)
        cv2.putText(img, text, (180, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return buf.tobytes() if ok else b""

    def _loop(self) -> None:
        last_seen_ts = -1.0
        while not self._stop.is_set():
            env = self._sub.get_latest(self._topic)
            if env is not None and env.get("ts", 0.0) != last_seen_ts:
                data = env.get("data") or {}
                rgb = (data.get("images") or {}).get("rgb")
                if isinstance(rgb, np.ndarray) and rgb.ndim == 3:
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality])
                    if ok:
                        last_seen_ts = env.get("ts", 0.0)
                        with self._lock:
                            self._latest_jpg = buf.tobytes()
                            self._latest_ts = time.monotonic()
            time.sleep(1.0 / 20.0)

    def get_jpeg(self) -> bytes:
        with self._lock:
            if self._latest_jpg is not None and (time.monotonic() - self._latest_ts) < 3.0:
                return self._latest_jpg
        return self._placeholder(f"Waiting for {self._topic} ...")

    def close(self) -> None:
        self._stop.set()
        self._sub.close()


def make_handler(
    grabber: FrameGrabber,
    source: DirectoryReferenceSource | LeRobotDatasetReferenceSource,
) -> type[BaseHTTPRequestHandler]:
    items_json = json.dumps(source.items, ensure_ascii=False).encode("utf-8")
    html_bytes = HTML_PAGE.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path == "/api/items":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(items_json)))
                self.end_headers()
                self.wfile.write(items_json)
                return

            if path.startswith("/ref/"):
                key = unquote(path[len("/ref/"):])
                result = source.get_image(key)
                if result is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                raw, mime = result
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/stream.mjpg":
                self.send_response(HTTPStatus.OK)
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        jpg = grabber.get_jpeg()
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode()
                            + b"\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
                        self.wfile.flush()
                        time.sleep(1.0 / 15.0)
                except (BrokenPipeError, ConnectionResetError):
                    return

            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def _parse_episodes(spec: str | None) -> list[int] | None:
    if spec is None:
        return None
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--ref-dir", type=Path, help="Directory containing reference .jpg/.png/.webp images")
    src.add_argument("--dataset-root", type=Path, help="LeRobot v3.0 dataset directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional JSON manifest for --ref-dir labels/core")
    parser.add_argument("--camera", default=None, help="Camera key or short name for --dataset-root (default: top)")
    parser.add_argument("--episodes", default=None, help="Episode indices/ranges for --dataset-root, e.g. '0,6,12-16'")
    parser.add_argument("--topic", default="camera_top/rgb", help="ZMQ camera topic (default: camera_top/rgb)")
    parser.add_argument("--bus-host", default="127.0.0.1")
    parser.add_argument("--bus-port", type=int, default=DEFAULT_SUB_PORT)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()

    source: DirectoryReferenceSource | LeRobotDatasetReferenceSource
    if args.ref_dir is not None:
        source = DirectoryReferenceSource(args.ref_dir, manifest_path=args.manifest)
    else:
        source = LeRobotDatasetReferenceSource(
            args.dataset_root,
            camera=args.camera,
            episodes=_parse_episodes(args.episodes),
        )

    grabber = FrameGrabber(args.topic, args.bus_host, args.bus_port)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(grabber, source))
    print(f"Alignment overlay viewer ready: http://localhost:{args.port} ({len(source.items)} ref images)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        grabber.close()


if __name__ == "__main__":
    main()
