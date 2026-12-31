"""Unit tests for scripts/align_overlay_viewer.py (directory, manifest, LeRobot v3.0 dataset, HTTP)."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_viewer_module():
    spec = importlib.util.spec_from_file_location(
        "align_overlay_viewer_under_test", REPO_ROOT / "scripts/align_overlay_viewer.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_test_image(path: Path, color_bgr: tuple[int, int, int]) -> None:
    img = np.zeros((24, 32, 3), dtype=np.uint8)
    img[:, :] = color_bgr
    assert cv2.imwrite(str(path), img)


def _write_synthetic_lerobot_v3(root: Path) -> None:
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    mp4 = root / "videos/observation.images.top/chunk-000/file-000.mp4"
    mp4.parent.mkdir(parents=True)

    # 30 frames (1.0 s) at 30 fps: ep 0 = red [0.0..0.5s), ep 1 = green [0.5..1.0s)
    with av.open(str(mp4), mode="w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width = 64
        stream.height = 48
        stream.pix_fmt = "yuv420p"
        stream.options = {"g": "15", "crf": "18"}
        for i in range(30):
            rgb = np.zeros((48, 64, 3), dtype=np.uint8)
            if i < 15:
                rgb[:, :, 0] = 240  # red
            else:
                rgb[:, :, 1] = 240  # green
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    info = {
        "codebase_version": "v3.0",
        "fps": 30,
        "features": {
            "observation.images.top": {"dtype": "video", "shape": [3, 48, 64]},
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")

    table = pa.table(
        {
            "episode_index": [0, 1],
            "videos/observation.images.top/chunk_index": [0, 0],
            "videos/observation.images.top/file_index": [0, 0],
            "videos/observation.images.top/from_timestamp": [0.0, 0.5],
        }
    )
    pq.write_table(table, root / "meta/episodes/chunk-000/file-000.parquet")


class AlignOverlayViewerTests(unittest.TestCase):
    def setUp(self):
        self.mod = _load_viewer_module()

    def test_directory_source_plain_and_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_test_image(d / "b.png", (0, 255, 0))
            _write_test_image(d / "a.jpg", (255, 0, 0))
            (d / "notes.txt").write_text("ignored", encoding="utf-8")

            plain = self.mod.DirectoryReferenceSource(d)
            self.assertEqual([it["key"] for it in plain.items], ["a.jpg", "b.png"])
            self.assertEqual(plain.get_image("b.png")[1], "image/png")
            self.assertIsNone(plain.get_image("../notes.txt"))

            manifest = d / "manifest.json"
            manifest.write_text(
                json.dumps([{"id": "T01", "file": "b.png", "label": "green", "tag": "A", "core": True}]),
                encoding="utf-8",
            )
            labeled = self.mod.DirectoryReferenceSource(d, manifest_path=manifest)
            self.assertEqual([it["id"] for it in labeled.items], ["T01", "a"])
            self.assertTrue(labeled.items[0]["core"])
            self.assertEqual(labeled.items[0]["tag"], "A")

            bad_manifest = d / "bad.json"
            bad_manifest.write_text(json.dumps([{"file": "../secret.jpg"}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.mod.DirectoryReferenceSource(d, manifest_path=bad_manifest)

    def test_lerobot_dataset_source_decodes_episode_first_frames(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_synthetic_lerobot_v3(root)

            src = self.mod.LeRobotDatasetReferenceSource(root, camera="top")
            self.assertEqual(len(src.items), 2)

            jpg0, mime0 = src.get_image(src.items[0]["key"])
            jpg1, mime1 = src.get_image(src.items[1]["key"])
            self.assertEqual(mime0, "image/jpeg")
            self.assertEqual(mime1, "image/jpeg")

            img0 = cv2.imdecode(np.frombuffer(jpg0, np.uint8), cv2.IMREAD_COLOR)
            img1 = cv2.imdecode(np.frombuffer(jpg1, np.uint8), cv2.IMREAD_COLOR)
            # BGR order: ep 0 is red (R > G), ep 1 is green (G > R).
            self.assertGreater(float(img0[:, :, 2].mean()), float(img0[:, :, 1].mean()) + 100)
            self.assertGreater(float(img1[:, :, 1].mean()), float(img1[:, :, 2].mean()) + 100)

            subset = self.mod.LeRobotDatasetReferenceSource(root, episodes=self.mod._parse_episodes("1"))
            self.assertEqual([it["id"] for it in subset.items], ["ep 001"])

    def test_http_handler_routes_and_blocks_traversal(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_test_image(d / "ref.jpg", (10, 20, 30))
            src = self.mod.DirectoryReferenceSource(d)

            class DummyGrabber:
                def get_jpeg(self) -> bytes:
                    return b"\xff\xd8\xff\xd9"

            server = ThreadingHTTPServer(("127.0.0.1", 0), self.mod.make_handler(DummyGrabber(), src))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                html = urllib.request.urlopen(f"{base}/", timeout=3).read().decode("utf-8")
                self.assertIn("Camera Alignment Overlay", html)

                items = json.loads(urllib.request.urlopen(f"{base}/api/items", timeout=3).read())
                self.assertEqual(len(items), 1)
                self.assertEqual(items[0]["key"], "ref.jpg")

                ref_bytes = urllib.request.urlopen(f"{base}/ref/ref.jpg", timeout=3).read()
                self.assertTrue(ref_bytes.startswith(b"\xff\xd8"))

                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base}/ref/..%2Fetc%2Fpasswd", timeout=3)
                self.assertEqual(ctx.exception.code, 404)
            finally:
                server.shutdown()
                server.server_close()
