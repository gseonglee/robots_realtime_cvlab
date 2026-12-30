"""LeRobotRecorderNode: start/stop against the sampling loop, and failed saves.

Run without any hardware:  .venv/bin/python -m unittest discover -s tests -v

The dataset tests use the installed lerobot, small frames and a temporary directory.
"""

import json
import logging
import os
import pickle
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ["HF_HUB_OFFLINE"] = "1"  # read at import time: no test may reach the Hub

import numpy as np

from robots_realtime.runtime import lerobot_recorder_node as rec

CAMERAS = {"top": "cam_top/rgb", "wrist": "cam_wrist/rgb"}


class FakeBus:
    """Latest-value store with the two Subscriber methods the node reads."""

    def __init__(self, width: int = 3) -> None:
        self.data: dict = {}
        self.width = width
        self.assembling = threading.Event()  # set when a frame is half assembled
        self.go_on = threading.Event()
        self.go_on.set()

    def tick(self, ts: float, value: int = 0) -> None:
        img = np.full((48, 64, 3), value, np.uint8)
        for topic in CAMERAS.values():
            self.data[topic] = (ts, {"images": {"rgb": img}})
        self.data["arm/joint_state"] = (ts, {"joint_pos": np.full(self.width, value), "gripper_pos": np.zeros(1)})
        self.data["leader/joint_pos"] = (ts, {"joint_pos": np.full(self.width + 1, value)})

    def get_data(self, topic: str) -> dict | None:
        if topic == "leader/joint_pos":  # read last
            self.assembling.set()
            self.go_on.wait(5)
        return self.data.get(topic, (None, None))[1]

    def get_timestamp(self, topic: str) -> float | None:
        return self.data.get(topic, (None, None))[0]


def make_node(**kwargs) -> tuple[rec.LeRobotRecorderNode, FakeBus]:
    args = {
        "repo_id": "local/test",
        "task": "test",
        "cameras": CAMERAS,
        "image_keys": {k: "rgb" for k in CAMERAS},
        "state_topics": [{"topic": "arm/joint_state", "keys": ["joint_pos", "gripper_pos"]}],
        "action_topics": [{"topic": "leader/joint_pos", "keys": ["joint_pos"]}],
    }
    node = rec.LeRobotRecorderNode(**{**args, **kwargs})
    bus = FakeBus()
    node._subscriber = bus
    node._publish_status = lambda: None
    return node, bus


class SamplingRaces(unittest.TestCase):
    """The writer is not started: these look at what reaches its queue."""

    def setUp(self) -> None:
        self.node, self.bus = make_node(max_queue=10**6)
        self.node._q = rec.queue.Queue()

    def commands(self) -> list[str]:
        return [cmd for cmd, _ in list(self.node._q.queue)]

    def _end_while_assembling(self, end) -> None:
        self.node.start_recording("ep")
        self.bus.tick(1.0)
        self.bus.go_on.clear()
        sampler = threading.Thread(target=self.node.step)
        sampler.start()
        self.assertTrue(self.bus.assembling.wait(5))
        ender = threading.Thread(target=end)
        ender.start()
        ender.join(0.2)  # returns at once without the lock, waits for the frame with it
        self.bus.go_on.set()
        sampler.join(5)
        ender.join(5)

    def test_stop_during_assembly_keeps_the_frame_in_its_episode(self) -> None:
        self._end_while_assembling(self.node.stop_recording)
        self.assertEqual(self.commands(), ["frame", "end"])
        self.assertEqual(self.node._q.queue[-1][1]["sampled"], 1)

    def test_discard_during_assembly_leaves_nothing_behind(self) -> None:
        self._end_while_assembling(self.node.discard_recording)
        self.assertEqual(self.commands()[-1], "discard")

    def test_counters_are_reset_before_sampling_starts(self) -> None:
        self.node.start_recording("ep1")
        self.bus.tick(1.0)
        self.node.step()
        self.node.stop_recording()
        self.bus.tick(60.0)
        node = self.node

        # step() at the worst moment: right after start_recording sets the flag.
        class Tripwire(rec.LeRobotRecorderNode):
            def __setattr__(self, key, value) -> None:
                object.__setattr__(self, key, value)
                if key == "_recording" and value and not node._state_lock_held():
                    self.step()

        lock = getattr(node, "_state_lock", None)
        node._state_lock_held = (lambda: lock.locked()) if lock else (lambda: False)
        node.__class__ = Tripwire
        node.start_recording("ep2")
        node.step()
        node.stop_recording()
        frames = self.commands()[2:].count("frame")
        end = node._q.queue[-1][1]
        self.assertEqual((end["sampled"], end["gaps"]), (frames, 0))

    def test_start_stop_storm(self) -> None:
        done = threading.Event()

        def sample() -> None:
            ts = 0.0
            while not done.is_set():
                ts += 1 / 30
                self.bus.tick(ts)
                self.node.step()

        sampler = threading.Thread(target=sample)
        sampler.start()
        for i in range(400):
            self.node.start_recording(f"ep{i}")
            time.sleep(0.0005)
            (self.node.discard_recording if i % 3 == 0 else self.node.stop_recording)()
        done.set()
        sampler.join(5)
        frames, episodes = 0, 0
        for cmd, payload in list(self.node._q.queue):
            if cmd == "frame":
                frames += 1
                continue
            episodes += 1
            if cmd == "end":
                self.assertEqual(frames, payload["sampled"], payload["save_dir"])
            frames = 0
        self.assertEqual((episodes, frames), (400, 0))

    def test_node_can_be_pickled(self) -> None:
        node = rec.LeRobotRecorderNode(repo_id="local/test", task="test", cameras=CAMERAS)
        node = pickle.loads(pickle.dumps(node))
        node.start_recording("ep")
        self.assertTrue(node._recording)


class DatasetErrors(unittest.TestCase):
    """The real writer thread and the real lerobot."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp / "ds"
        self.ts = 0.0
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)

    def open(self, **kwargs) -> None:
        self.node, self.bus = make_node(**{"root": str(self.root), **kwargs})
        self.node.setup()

    def close(self) -> None:
        self.node.cleanup()
        self.assertFalse(self.node._writer_thread.is_alive())

    def record(self, value: int, n: int = 12, discard: bool = False) -> dict:
        """One episode whose pixels and joints all equal ``value``.  Returns its summary."""
        save_dir = self.tmp / f"raw{value}"
        save_dir.mkdir()
        self.node.start_recording(str(save_dir))
        for _ in range(n):
            self.ts += 1 / 30
            self.bus.tick(self.ts, value)
            self.node.step()
        if discard:
            self.node.discard_recording()
            return {}
        self.node.stop_recording()
        summary = save_dir / "lerobot_recorder_summary.json"
        deadline = time.time() + 60
        while time.time() < deadline:
            if summary.exists() and summary.read_text():
                return json.loads(summary.read_text())
            time.sleep(0.02)
        self.fail("no summary written")

    def assert_dataset(self, values: list[int], root: Path | None = None) -> None:
        """Every saved episode reads back its own joints and its own pixels."""
        from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415

        ds = LeRobotDataset("local/test", root=root or self.root, video_backend="pyav")
        self.assertEqual(ds.meta.total_episodes, len(values))
        self.assertEqual(len(ds.hf_dataset), ds.meta.total_frames)
        for ep, value in enumerate(values):
            meta = ds.meta.episodes[ep]
            for i in (meta["dataset_from_index"], meta["dataset_to_index"] - 1):
                item = ds[i]
                self.assertEqual(float(item["observation.state"][0]), value)
                for cam in CAMERAS:
                    pixel = float(item[f"observation.images.{cam}"].mean()) * 255
                    self.assertAlmostEqual(pixel, value, delta=3, msg=f"episode {ep}, {cam}")

    def fail_once(self, method: str, only_key: str = "") -> None:
        """Make the dataset's ``method`` raise on its next call (for camera ``only_key``)."""
        ds = self.node._dataset
        original = getattr(ds, method)

        def wrapper(*args, **kwargs):
            if only_key and not args[0].endswith(only_key):
                return original(*args, **kwargs)
            setattr(ds, method, original)
            raise RuntimeError("simulated")

        setattr(ds, method, wrapper)

    def test_good_episodes(self) -> None:
        self.open()
        first, second = self.record(40), self.record(80)
        self.close()
        for s in (first, second):
            self.assertEqual((s["saved"], s["clean"], s["encoder_drops"]), (True, True, {}))
            self.assertEqual((s["frames_sampled"], s["frames_written"]), (12, 12))
        self.assertEqual(self.node._episodes_saved, 2)
        self.assert_dataset([40, 80])

    def test_empty_episode_is_not_counted(self) -> None:
        self.open()
        self.record(40)
        s = self.record(60, n=0)
        self.record(80)
        self.close()
        self.assertEqual((s.get("saved"), s["clean"]), (False, False))
        self.assertEqual(self.node._episodes_saved, 2)
        self.assert_dataset([40, 80])

    def _failed_second_episode(self, method: str, only_key: str = "") -> None:
        self.open()
        self.record(40)
        self.fail_once(method, only_key)
        s = self.record(80)
        self.assertEqual((s.get("saved"), s["clean"]), (False, False))
        self.record(120)
        self.record(160)
        self.close()
        self.assertEqual(self.node._episodes_saved, 3)
        self.assert_dataset([40, 120, 160])

    def test_save_fails_before_anything_is_written(self) -> None:
        self._failed_second_episode("_save_episode_data")

    def test_save_fails_after_the_rows_are_written(self) -> None:
        self._failed_second_episode("_save_episode_video", "top")

    def test_save_fails_between_two_cameras(self) -> None:
        self._failed_second_episode("_save_episode_video", "wrist")

    def test_first_save_fails(self) -> None:
        self.open()
        with mock.patch(
            "lerobot.datasets.lerobot_dataset.LeRobotDataset._save_episode_video",
            side_effect=RuntimeError("simulated"),
        ):
            self.record(40)
        self.record(80)
        self.close()
        self.assert_dataset([80])

    def test_failed_save_after_resuming(self) -> None:
        self.open()
        self.record(40)
        self.close()
        self.open()
        with mock.patch(
            "lerobot.datasets.lerobot_dataset.LeRobotDataset._save_episode_video",
            side_effect=RuntimeError("simulated"),
        ):
            self.record(80)
        self.record(120)
        self.close()
        self.assert_dataset([40, 120])

    def test_encoder_drops_are_reported(self) -> None:
        self.open()
        self.record(40)
        encoder = self.node._dataset._streaming_encoder
        feed = encoder.feed_frame
        fed = {}

        def lossy(key, image) -> None:
            fed[key] = fed.get(key, 0) + 1
            if key.endswith("wrist") and fed[key] in (5, 6):
                encoder._dropped_frames[key] = encoder._dropped_frames.get(key, 0) + 1
            else:
                feed(key, image)

        encoder.feed_frame = lossy
        s = self.record(80)
        encoder.feed_frame = feed
        self.assertEqual(s.get("encoder_drops"), {"observation.images.wrist": 2})
        self.assertFalse(s["clean"])
        s = self.record(120)
        self.assertEqual((s["encoder_drops"], s["clean"]), ({}, True))
        self.close()

    def test_default_root_is_resumed(self) -> None:
        with mock.patch("lerobot.utils.constants.HF_LEROBOT_HOME", self.tmp / "hf"), mock.patch(
            "lerobot.datasets.lerobot_dataset.HF_LEROBOT_HOME", self.tmp / "hf"
        ):
            for value in (40, 80):
                self.open(root=None)
                self.assertTrue(self.record(value).get("saved", True))
                self.close()
        self.assert_dataset([40, 80], self.tmp / "hf" / "local" / "test")

    def test_dataset_without_an_episode_is_reused(self) -> None:
        self.open()
        self.record(40, discard=True)
        self.close()
        self.assertTrue((self.root / "meta" / "info.json").exists())
        self.open()
        self.record(80)
        self.close()
        self.assertEqual([p.name for p in self.tmp.glob("ds*")], ["ds"])
        self.assert_dataset([80])

    def test_unknown_directory_is_left_alone(self) -> None:
        self.root.mkdir()
        (self.root / "notes.txt").write_text("mine")
        self.open()
        self.record(40)
        self.close()
        self.assertEqual([p.name for p in self.root.rglob("*")], ["notes.txt"])
        self.assert_dataset([40], self.tmp / "ds_002")

    def test_dimension_names_come_from_the_first_frame(self) -> None:
        self.open()
        writer_may_run = threading.Event()
        create = self.node._create_dataset

        def late_create(frame) -> None:
            writer_may_run.wait(10)
            create(frame)

        self.node._create_dataset = late_create
        self.node.start_recording(str(self.tmp))
        self.bus.tick(1.0)
        self.node.step()
        self.bus.width = 5  # a different message is on the bus by the time the writer gets there
        self.bus.tick(1.0)
        writer_may_run.set()
        self.node.stop_recording()
        self.close()
        info = json.loads((self.root / "meta" / "info.json").read_text())["features"]
        self.assertEqual(
            info["observation.state"]["names"],
            ["arm.joint_pos.0", "arm.joint_pos.1", "arm.joint_pos.2", "arm.gripper_pos"],
        )
        for key in ("observation.state", "action"):
            self.assertEqual(len(info[key]["names"]), info[key]["shape"][0])


if __name__ == "__main__":
    unittest.main()
