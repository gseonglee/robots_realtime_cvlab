"""LeRobotRecorderNode — writes a LeRobot v3.0 dataset directly from the bus.

Runs alongside the existing per-node MCAP / MP4 writers rather than replacing
them.  Those keep the full-rate raw streams (3.5 kHz follower, 9.2 kHz leader,
full-resolution video); this node produces the fixed-rate, frame-indexed table
that policy training actually consumes.

Why sample online instead of converting recordings afterwards:

  * At deploy time a policy reads observations through the same latest-value
    ``Subscriber`` path this node uses, with the same staleness profile.
    Post-hoc timestamp interpolation would produce training observations that
    are constructed differently from inference observations.
  * Snapshot sampling never compares timestamps across clock domains, so the
    camera-hardware-clock vs ``time.time()`` mismatch between CameraNode and
    the robot nodes cannot silently corrupt alignment.

Loop / timing:

    poll_freq defaults to 4x fps and each step() is gated on the *primary*
    camera's timestamp changing, so exactly one dataset frame is emitted per
    new primary frame.  A free-running fixed-rate loop would duplicate or skip
    frames as the 30.00 Hz tick drifts against the sensor's true ~29.99 Hz.

    ``Subscriber.drain_one()`` returns immediately once *any* topic has ever
    published, so ``subscriber_driven`` would spin flat-out here — hence the
    explicit poll + timestamp gate.

Threading:

    step() only assembles a frame dict and hands it to a background writer
    thread.  LeRobot's add_frame / save_episode (video encoding, parquet,
    stats) must never run on the sampling loop, or a slow encode shows up as a
    dropped dataset frame.

    ProcessHost bounds control requests at 2 s, so start_recording() and
    stop_recording() only enqueue commands and return; dataset creation and
    episode finalization happen on the writer thread.

Drop accounting:

    Each frame carries ``source_ts`` (seconds since episode start,
    one per subscribed stream), and gaps in the primary camera's timestamp are
    counted.  Since LeRobot writes ``timestamp = frame_index / fps``, a frame
    lost on the ZMQ bus would otherwise be invisible — it shows up as time
    silently compressing rather than as a hole.  A per-episode summary is
    written to the rr episode directory for cross-checking against the
    CameraNode's ``*-rgb-timestamp.npy`` sidecar, which is written in-process
    and cannot drop.
"""

from __future__ import annotations

import json
import logging
import queue
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from robots_realtime.runtime.node import Node, NodeRole

logger = logging.getLogger(__name__)


# Writer-thread commands
_CMD_FRAME = "frame"
_CMD_END = "end"
_CMD_STOP = "stop"
_CMD_ROOT = "root"
_CMD_DISCARD = "discard"


class LeRobotRecorderNode(Node):
    """Samples the bus at a fixed rate and writes a LeRobot dataset.

    Args:
        name:           Node name on the bus.
        repo_id:        LeRobot repo id, e.g. ``"cvlab/yam_bimanual_fold"``.
        root:           Local dataset directory.  Defaults to
                        ``$HF_LEROBOT_HOME/{repo_id}`` when None.
        task:           Task string attached to every frame.  Required — LeRobot
                        rejects frames without one.
        fps:            Dataset frame rate.  Should match the primary camera.
        robot_type:     Stored in ``meta/info.json``.
        primary_camera: Bus topic whose new frames drive sampling.
        cameras:        ``{dataset_key: bus_topic}``; each becomes
                        ``observation.images.{dataset_key}``.
        image_keys:     ``{dataset_key: sub_key}`` selecting from the camera
                        message's ``images`` dict.  Defaults to the sole key.
        state_topics:   List of ``{"topic": str, "keys": [str, ...]}``,
                        concatenated in order into ``observation.state``.
        action_topics:  Same shape, concatenated into ``action``.
        max_queue:      Writer-thread backlog before frames are dropped (and
                        loudly counted) rather than growing memory without bound.
        streaming_encoding: Encode video during capture instead of staging PNGs.
        video_backend / encoder_threads: Forwarded to LeRobot.
        vcodec/crf/gop/preset/pix_fmt: Video encoding.  Measured on real 640x480
                        YAM footage, every candidate lands within ~1 dB PSNR
                        (39.8-41.0), so quality is not the lever — GOP is.
                        LeRobot's g=2 default buys cheap random access at ~4x
                        the file size; g=15 at h264 crf=18 keeps PSNR (40.4)
                        while cutting 5.5 MB/10s to 1.4 MB/10s.  Only reachable
                        on lerobot checkouts new enough to take an encoder
                        config — see _encoder_kwargs.
    """

    role = NodeRole.EVENT
    # ``status`` reports writer-thread backlog so an operator can tell when it is
    # safe to start the next episode. Starting one while the writer is still
    # encoding the previous save is what silently truncates episodes at
    # max_queue — see the drop accounting note in the module docstring.
    published_topics: list[str] = ["status"]
    # Quitting the session triggers save_episode() on the writer thread, which
    # without streaming_encoding must decode every staged PNG and encode one
    # video per camera — minutes for a long episode. ProcessHost's 3 s default
    # SIGKILLs that mid-write and the episode is lost, so claim real time.
    stop_timeout: float = 600.0
    # config._make_writer_for_node hands this node a NullWriter — it owns a
    # LeRobotDataset instead of one of the per-node Writer implementations.
    manages_own_writer = True

    def __init__(
        self,
        name: str = "lerobot_recorder",
        repo_id: str = "local/dataset",
        root: str | None = None,
        # Follow the session's episode directory instead of a fixed root, so a
        # destination typed into the viser recording panel moves the LeRobot
        # dataset with it. The dataset lands beside the run's raw episodes:
        # <save_root>/<folder>/<session_dataset_dirname>.
        root_follows_session: bool = False,
        session_dataset_dirname: str = "lerobot_dataset",
        task: str = "",
        fps: int = 30,
        robot_type: str | None = None,
        primary_camera: str = "",
        cameras: dict[str, str] | None = None,
        image_keys: dict[str, str] | None = None,
        state_topics: list[dict] | None = None,
        action_topics: list[dict] | None = None,
        poll_freq: float | None = None,
        max_queue: int = 1800,
        streaming_encoding: bool = True,
        video_backend: str | None = None,
        encoder_threads: int | None = None,
        vcodec: str = "h264",
        crf: int | None = 18,
        gop: int | None = 15,
        preset: str | int | None = "medium",
        pix_fmt: str = "yuv420p",
        image_writer_threads: int | None = None,
        writer=None,
        **kwargs,
    ) -> None:
        self._cameras = dict(cameras or {})
        self._image_keys = dict(image_keys or {})
        self._state_topics = [dict(s) for s in (state_topics or [])]
        self._action_topics = [dict(a) for a in (action_topics or [])]

        if not self._cameras:
            raise ValueError(f"[{name}] LeRobotRecorderNode requires at least one camera")
        if not primary_camera:
            primary_camera = next(iter(self._cameras.values()))
        if primary_camera not in self._cameras.values():
            raise ValueError(
                f"[{name}] primary_camera {primary_camera!r} is not among cameras "
                f"{sorted(self._cameras.values())}"
            )
        # Both are per-task, so the base session config deliberately leaves them
        # unset — a stale instruction inherited from whoever collected last is
        # worse than a startup error, because it is only visible in the dataset
        # weeks later. Fail here, naming the file that should carry them.
        missing = [k for k, v in (("repo_id", repo_id), ("task", task)) if not v]
        if missing:
            raise ValueError(
                f"[{name}] {' and '.join(repr(m) for m in missing)} not set — these are "
                f"per-task values. Run a leaf config from configs/yam/tasks/ (which sets "
                f"them) rather than the hardware base, or add them to your own leaf. "
                f"LeRobot rejects frames without a task string."
            )

        self._primary_camera = primary_camera
        self.subscribed_topics = (
            list(self._cameras.values())
            + [s["topic"] for s in self._state_topics]
            + [a["topic"] for a in self._action_topics]
        )
        # Fixed-rate poll with an explicit new-frame gate in step().
        self.poll_freq = poll_freq if poll_freq is not None else float(fps) * 4.0
        self.subscriber_driven = False

        super().__init__(name=name, writer=writer, **kwargs)

        self._repo_id = repo_id
        self._root = root
        self._root_follows_session = bool(root_follows_session)
        self._session_dataset_dirname = str(session_dataset_dirname)
        self._task = task
        self._fps = int(fps)
        self._robot_type = robot_type
        self._max_queue = int(max_queue)
        self._streaming_encoding = bool(streaming_encoding)
        self._video_backend = video_backend
        self._encoder_threads = encoder_threads
        self._vcodec = vcodec
        self._crf = crf
        self._gop = gop
        self._preset = preset
        self._pix_fmt = pix_fmt
        # Without streaming_encoding, add_frame stages one PNG per camera per
        # frame. Measured on real 640x480 footage at LeRobot's compress_level=1:
        # 10.5 ms/frame single-threaded, i.e. 0.95 s of work per second of
        # recording for 3 cameras at 30 Hz — 95% of budget, with nothing left
        # for the episode-end encode. 4 threads takes it to 0.31 s/s.
        # Threads, never processes: image_writer_processes would spawn children
        # from this daemonic node process, the same failure as parallel_encoding.
        # 4 threads measured 3.4 ms/frame = 0.31 s of work per second recorded
        # for all three cameras combined — 3x headroom. More threads buy little
        # (8 -> 0.27 s/s) and add scheduling and SSD contention against the
        # camera processes, which is the suspected cause of capture dropping
        # from 29.96 Hz to 27.97 Hz once staging went live.
        self._image_writer_threads = (
            int(image_writer_threads) if image_writer_threads is not None else 4
        )
        # save_episode() encodes video synchronously on the writer thread — 43 s
        # measured for an 817-frame episode. Starting the next episode right away
        # means its frames queue for that whole time, so max_queue must cover a
        # full save or they are dropped. NOT solved by lerobot's
        # batch_encoding_size: 0.4.x's _save_episode_video crashes encoding the
        # first batch of a fresh dataset (it reads video chunk indices off the
        # previous episode, which has none yet).

        # Runtime-only state — created in run()/setup(), never pickled to the
        # subprocess (ProcessHost pickles the node itself).
        self._q: queue.Queue | None = None
        self._writer_thread: threading.Thread | None = None
        self._dataset = None
        self._episode_active = False
        self._last_primary_ts: float | None = None
        self._episode_t0: float | None = None
        self._save_dir: str | None = None
        self._stream_names: list[str] = []
        # Per-dimension labels, e.g. ``yam_left.joint_pos.0``. Taken from the
        # first assembled frame, so they always match its widths.
        self._state_names: list[str] | None = None
        self._action_names: list[str] | None = None
        # Guards everything start/stop/discard (control thread) and step()
        # (sampling thread) share. Never held by the writer thread.
        self._state_lock = threading.Lock()

        # Per-episode counters (under _state_lock)
        self._n_sampled = 0
        self._n_gaps = 0
        self._max_gap_s = 0.0
        self._n_queue_drops = 0
        self._n_incomplete = 0

        # Writer-progress state for the ``status`` topic. Written on the writer
        # thread, read on the sampling thread — single stores of an int/float/bool
        # under the GIL, so no lock is needed for a display value that is allowed
        # to be one tick stale.
        self._saving = False
        self._last_save_s = 0.0
        self._episodes_saved = 0
        self._last_status_pub = 0.0
        # Latched after a dataset-creation failure so a misconfigured node
        # logs once instead of a traceback per frame for the whole session.
        self._create_failed = False

    # A lock cannot be pickled, and ProcessHost may pickle the node.
    def __getstate__(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "_state_lock"}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._state_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Node lifecycle
    # ------------------------------------------------------------------

    def setup(self) -> None:
        self._stream_names = (
            [f"camera.{k}" for k in self._cameras]
            + [s["topic"] for s in self._state_topics]
            + [a["topic"] for a in self._action_topics]
        )
        self._q = queue.Queue()
        self._writer_thread = threading.Thread(
            target=self._writer_loop, daemon=True, name=f"LeRobotWriter-{self.name}"
        )
        self._writer_thread.start()
        logger.info(
            "[%s] ready — repo_id=%s fps=%d cameras=%s primary=%s",
            self.name, self._repo_id, self._fps, sorted(self._cameras), self._primary_camera,
        )

    def cleanup(self) -> None:
        self._end_episode(_CMD_END)
        if self._q is not None:
            self._q.put((_CMD_STOP, None))
        if self._writer_thread is not None:
            pending = self._q.qsize() if self._q is not None else 0
            logger.info(
                "[%s] flushing before exit (%d queued) — encoding video can take "
                "minutes for a long episode; the session waits up to %.0fs",
                self.name, pending, self.stop_timeout,
            )
            self._writer_thread.join(timeout=self.stop_timeout)
            if self._writer_thread.is_alive():
                logger.error("[%s] writer thread still finalizing at shutdown", self.name)

    # ------------------------------------------------------------------
    # Recording control (called on the ProcessHost control thread — must be
    # fast; the REQ socket times out after 2 s)
    #
    # step() samples under the same lock, so an episode's frames, its counters
    # and the command that ends it always reach the writer in that order.
    # ------------------------------------------------------------------

    def start_recording(self, save_dir: str) -> None:
        with self._state_lock:
            if self._root_follows_session and save_dir:
                # Queued rather than assigned: _root is read on the writer thread,
                # which may still be encoding the previous episode. FIFO ordering
                # guarantees the switch is seen before this episode's frames.
                new_root = str(Path(save_dir).parent / self._session_dataset_dirname)
                if new_root != self._root and self._q is not None:
                    self._q.put((_CMD_ROOT, {"root": new_root}))
            self._last_primary_ts = None
            self._episode_t0 = None
            self._n_sampled = 0
            self._n_gaps = 0
            self._max_gap_s = 0.0
            self._n_queue_drops = 0
            self._n_incomplete = 0
            self._save_dir = save_dir
            self._episode_active = True
            self._recording = True

    def discard_recording(self) -> str:
        """Throw the in-flight episode away instead of saving it.

        The raw episode directory is deleted by the session, but this node
        appends to a dataset that lives elsewhere — without this, an operator's
        [d] / "Stop & discard" left the rejected episode in the training data
        (and the summary write then failed against the deleted directory).
        """
        self._end_episode(_CMD_DISCARD)
        return ""

    def stop_recording(self) -> str:
        self._end_episode(_CMD_END)
        return ""

    def _end_episode(self, cmd: str) -> None:
        """Stop sampling and queue ``cmd`` right behind the episode's last frame."""
        with self._state_lock:
            self._recording = False
            if not self._episode_active or self._q is None:
                return
            self._episode_active = False
            # Snapshot the counters into the command. The writer thread may not
            # reach it for tens of seconds (it could still be encoding the
            # previous episode), and the operator can start the next episode in
            # the meantime — which resets these. Reading them later attributed
            # episode N+1's in-flight counts to episode N.
            self._q.put((cmd, {
                "save_dir": self._save_dir,
                "sampled": self._n_sampled,
                "gaps": self._n_gaps,
                "max_gap_s": self._max_gap_s,
                "queue_drops": self._n_queue_drops,
                "incomplete": self._n_incomplete,
            }))

    # ------------------------------------------------------------------
    # Sampling loop
    # ------------------------------------------------------------------

    def _publish_status(self) -> None:
        """Report writer backlog on ``{name}/status``, a few times a second.

        Throttled here rather than through ``publish_freq``: poll_freq is 4x fps
        (120 Hz by default) and this is a human-facing display, but the frame
        path must not be slowed down to match it.
        """
        now = time.time()
        if now - self._last_status_pub < 0.2:
            return
        self._last_status_pub = now
        queued = self._q.qsize() if self._q is not None else 0
        self.publish(
            "status",
            {
                "queued": queued,
                "backlog_s": queued / float(self._fps),
                "saving": bool(self._saving),
                # Frames still in the queue are as blocking as an in-flight
                # encode: either way the next episode's frames would pile up.
                "busy": bool(self._saving) or queued > 0,
                "recording": bool(self._recording),
                "last_save_s": self._last_save_s,
                "episodes_saved": self._episodes_saved,
                "queue_drops": self._n_queue_drops,
                "max_queue": self._max_queue,
            },
            # This node owns a NullWriter and appends to a LeRobotDataset instead;
            # there is nothing for a per-node writer to record.
            record=False,
        )

    def step(self) -> None:
        # Before the recording gate: "is the writer finished?" is exactly the
        # question asked while *not* recording.
        self._publish_status()

        # Held for the whole sample, not just the put: a frame that is still
        # being assembled when the episode ends must land before the end command,
        # or the writer would open the next episode with it.
        with self._state_lock:
            self._sample()

    def _sample(self) -> None:
        """Queue one dataset frame if the primary camera has a new one."""
        if not self._recording or self._q is None:
            return

        ts = self.get_timestamp(self._primary_camera)
        if ts is None or ts == self._last_primary_ts:
            return  # no new primary frame yet

        if self._last_primary_ts is not None:
            gap = ts - self._last_primary_ts
            # >1.5 frame periods means at least one primary frame never
            # reached us — ZMQ PUB drops silently, so this is the only signal.
            if gap > 1.5 / self._fps:
                self._n_gaps += 1
                self._max_gap_s = max(self._max_gap_s, gap)
        self._last_primary_ts = ts

        frame = self._assemble_frame(ts)
        if frame is None:
            # A stream hasn't published yet (normal for the first ticks of a
            # session). The primary timestamp has already advanced, so this
            # frame is skipped rather than deferred — counted so it shows up
            # in the episode summary instead of silently shortening the episode.
            self._n_incomplete += 1
            return

        if self._q.qsize() >= self._max_queue:
            # Never block the sampling loop; count and move on so the failure
            # is reported rather than silently absorbed as latency.
            self._n_queue_drops += 1
            if self._n_queue_drops % 30 == 1:
                logger.error(
                    "[%s] writer backlog full (%d) — dropped %d frames this episode",
                    self.name, self._max_queue, self._n_queue_drops,
                )
            return

        self._q.put((_CMD_FRAME, frame))
        self._n_sampled += 1

    def _assemble_frame(self, primary_ts: float) -> dict | None:
        """Snapshot the latest value of every stream into one LeRobot frame."""
        if self._episode_t0 is None:
            self._episode_t0 = primary_ts

        images: dict[str, np.ndarray] = {}
        source_ts: list[float] = []

        for key, topic in self._cameras.items():
            data = self.get_latest(topic)
            if data is None:
                return None  # not all cameras up yet — skip this tick
            imgs = data.get("images")
            if not isinstance(imgs, dict) or not imgs:
                return None
            sub = self._image_keys.get(key)
            if sub is None:
                sub = next(iter(imgs)) if len(imgs) == 1 else "rgb"
            img = imgs.get(sub)
            if img is None:
                return None
            images[key] = np.ascontiguousarray(img)
            t = self.get_timestamp(topic)
            source_ts.append(float(t) - self._episode_t0 if t is not None else np.nan)

        state_names: list[str] = []
        action_names: list[str] = []
        state = self._gather(self._state_topics, source_ts, state_names)
        if state is None:
            return None
        action = self._gather(self._action_topics, source_ts, action_names)
        if action is None:
            return None
        if self._state_names is None:
            self._state_names, self._action_names = state_names, action_names

        frame: dict = {
            "observation.state": state,
            "action": action,
            "source_ts": np.asarray(source_ts, dtype=np.float64),
            "task": self._task,
        }
        for key, img in images.items():
            frame[f"observation.images.{key}"] = img
        return frame

    def _gather(
        self, specs: list[dict], source_ts: list[float], names: list[str]
    ) -> np.ndarray | None:
        """Concatenate the configured keys from each topic, in order.

        Appends one label per dimension to ``names``. Widths come from the data
        rather than the YAML — the arms already tell us how many joints they
        have, and a hand-maintained count could silently disagree with them.
        """
        parts: list[np.ndarray] = []
        for spec in specs:
            topic = spec["topic"]
            data = self.get_latest(topic)
            if data is None:
                return None
            for key in spec["keys"]:
                val = data.get(key)
                if val is None:
                    return None
                part = np.atleast_1d(np.asarray(val, dtype=np.float32)).ravel()
                parts.append(part)
                label = f"{topic.split('/')[0]}.{key}"
                names.extend([label] if part.size == 1 else [f"{label}.{i}" for i in range(part.size)])
            t = self.get_timestamp(topic)
            source_ts.append(float(t) - self._episode_t0 if t is not None else np.nan)
        return np.concatenate(parts).astype(np.float32) if parts else None

    # ------------------------------------------------------------------
    # Writer thread
    # ------------------------------------------------------------------

    def _writer_loop(self) -> None:
        assert self._q is not None
        # Load lerobot (and torch) now rather than on the first frame: the import
        # holds the GIL long enough to cost the first episode of every session
        # several frames. A failure is reported by _create_dataset().
        try:
            import lerobot.datasets.lerobot_dataset  # noqa: F401, PLC0415
        except Exception:
            logger.exception("[%s] lerobot is not importable", self.name)

        n_written = 0
        while True:
            cmd, payload = self._q.get()

            if cmd == _CMD_STOP:
                break

            if cmd == _CMD_ROOT:
                new_root = payload["root"]
                if new_root != self._root:
                    if self._dataset is not None:
                        try:
                            self._dataset.finalize()
                            logger.info(
                                "[%s] dataset finalized at %s (destination changed)",
                                self.name, self._dataset.root,
                            )
                        except Exception:
                            logger.exception("[%s] dataset finalize failed", self.name)
                        self._dataset = None
                    self._root = new_root
                    # A fresh destination deserves a fresh attempt: a create
                    # that failed for the old path (e.g. unwritable disk) must
                    # not disable recording for the new one.
                    self._create_failed = False
                    logger.info("[%s] dataset root now %s", self.name, new_root)
                continue

            if cmd == _CMD_FRAME:
                if self._create_failed:
                    continue
                try:
                    if self._dataset is None:
                        self._create_dataset(payload)
                    self._dataset.add_frame(payload)
                    n_written += 1
                except Exception:
                    if self._dataset is None:
                        self._create_failed = True
                        logger.exception(
                            "[%s] dataset creation failed — recording disabled for this "
                            "session (raw MCAP/MP4 writers are unaffected)", self.name,
                        )
                    else:
                        logger.exception("[%s] add_frame failed — frame dropped", self.name)
                continue

            if cmd == _CMD_DISCARD:
                try:
                    if self._dataset is not None:
                        # Drops the staged frames and their PNGs; the dataset's
                        # own episode index is untouched because nothing was
                        # ever committed for this episode.
                        self._dataset.clear_episode_buffer()
                        logger.info(
                            "[%s] discarded episode (%d frames staged)", self.name, n_written,
                        )
                except Exception:
                    logger.exception("[%s] clear_episode_buffer failed", self.name)
                n_written = 0
                continue

            if cmd == _CMD_END:
                saved, encoder_drops = self._save_episode(n_written)
                self._write_summary(payload, n_written, saved, encoder_drops)
                n_written = 0

        try:
            if self._dataset is not None:
                self._dataset.finalize()
                logger.info("[%s] dataset finalized at %s", self.name, self._dataset.root)
        except Exception:
            logger.exception("[%s] dataset finalize failed", self.name)

    def _save_episode(self, n_written: int) -> tuple[bool, dict[str, int]]:
        """Commit the staged episode.  Returns (saved, video frames dropped per camera)."""
        t0 = time.time()
        self._saving = True
        saved = False
        encoder_drops: dict[str, int] = {}
        try:
            if self._dataset is None or n_written == 0:
                logger.warning("[%s] episode had no frames — nothing saved", self.name)
                if self._dataset is not None:
                    # add_frame() can fail with the frame half staged.
                    self._dataset.clear_episode_buffer()
                return saved, encoder_drops
            # The streaming encoder does not raise when it falls behind: it skips
            # the frame and counts it here, until the next episode starts.
            encoder = getattr(self._dataset, "_streaming_encoder", None)
            encoder_drops = {k: n for k, n in getattr(encoder, "_dropped_frames", {}).items() if n}
            # parallel_encoding spawns a ProcessPoolExecutor, and ProcessHost
            # runs every node as a daemonic process ("daemonic processes are not
            # allowed to have children"). Daemonic is what guarantees nodes die
            # with the session — a safety property worth more than a faster
            # encode — so encode the cameras sequentially here on the writer
            # thread instead.
            self._dataset.save_episode(parallel_encoding=False)
            saved = True
            self._episodes_saved += 1
            logger.info(
                "[%s] saved episode (%d frames) in %.1fs", self.name, n_written, time.time() - t0
            )
        except Exception:
            logger.exception("[%s] save_episode failed — this episode is lost", self.name)
            self._undo_failed_save()
        finally:
            # Cleared even on failure: leaving it latched would tell the
            # operator the writer is busy forever and block the panel's
            # start button for the rest of the session.
            self._last_save_s = time.time() - t0
            self._saving = False
        return saved, encoder_drops

    def _undo_failed_save(self) -> None:
        """Leave the dataset as if the failed episode had never been recorded.

        Clearing the staged frames is enough if save_episode() failed early. But
        it writes the table rows first, then the videos, and the metadata last:
        after a video failure the rows are on disk while the metadata does not
        count them, and every later episode would be read from the wrong rows.
        So drop those rows, and reopen the dataset for the next episode, which
        makes lerobot continue in new table and video files.
        """
        ds = self._dataset
        try:
            ds.clear_episode_buffer()
            written = getattr(ds, "latest_episode", None)
            if written is None or written["dataset_to_index"] <= ds.meta.total_frames:
                return
            ds.finalize()
            self._dataset = None
            if ds.meta.total_episodes == 0:
                # Nothing was ever saved in it, so this session created it.
                shutil.rmtree(ds.root)
                return
            import pyarrow.compute as pc  # noqa: PLC0415
            import pyarrow.parquet as pq  # noqa: PLC0415

            path = Path(ds.root) / ds.meta.data_path.format(
                chunk_index=written["data/chunk_index"], file_index=written["data/file_index"]
            )
            table = pq.read_table(path)
            kept = table.filter(pc.less(table["episode_index"], ds.meta.total_episodes))
            if kept.num_rows:
                tmp = path.with_suffix(".tmp")
                pq.write_table(kept, tmp)
                tmp.replace(path)
            else:
                path.unlink()
        except Exception:
            self._dataset = None
            self._create_failed = True
            logger.exception(
                "[%s] could not undo the failed save — dataset recording disabled for this "
                "session (raw MCAP/MP4 writers are unaffected)", self.name,
            )

    def _create_dataset(self, first_frame: dict) -> None:
        """Build the feature spec from the first real frame, then create/resume."""
        import inspect  # noqa: PLC0415

        from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415
        from lerobot.utils.constants import HF_LEROBOT_HOME  # noqa: PLC0415

        features: dict = {
            "observation.state": {
                "dtype": "float32",
                "shape": (first_frame["observation.state"].shape[0],),
                "names": list(self._state_names),
            },
            "action": {
                "dtype": "float32",
                "shape": (first_frame["action"].shape[0],),
                "names": list(self._action_names),
            },
            # Deliberately NOT prefixed "observation." — dataset_to_policy_features
            # classifies every observation.* key as FeatureType.STATE, which would
            # feed these timestamps to the policy as robot state. They rise
            # monotonically within an episode, so a model could learn to predict
            # actions from elapsed time instead of from what it observes. Without
            # the prefix the mapper hits its `else: continue` and skips the column,
            # while it stays in the parquet for auditing.
            "source_ts": {
                "dtype": "float64",
                "shape": (len(self._stream_names),),
                "names": list(self._stream_names),
            },
        }
        for key in self._cameras:
            img = first_frame[f"observation.images.{key}"]
            h, w, c = img.shape
            features[f"observation.images.{key}"] = {
                "dtype": "video",
                "shape": (c, h, w),
                "names": ["channels", "height", "width"],
            }

        root = Path(self._root).expanduser() if self._root else HF_LEROBOT_HOME / self._repo_id
        info = root / "meta" / "info.json"
        exists = info.exists()
        if exists and [p for p in root.rglob("*") if p.is_file()] == [info]:
            # An earlier session created it and saved no episode (all discarded,
            # say). It cannot be appended to, so start it afresh rather than
            # sharding beside an empty dataset.
            logger.info("[%s] %s holds no episode yet — recreating it", self.name, root)
            shutil.rmtree(root)
            exists = False

        # LeRobot's dataset API has moved under a stable v3.0 on-disk format:
        # 0.4.3 has no resume()/streaming_encoding and takes `vcodec`; 0.4.4 adds
        # streaming_encoding but still no resume() and still only `vcodec`, while
        # newer checkouts take `rgb_encoder` and can encode during capture.
        # Pass only what the installed version actually accepts.
        def _supported(fn, **kw) -> dict:
            allowed = set(inspect.signature(fn).parameters)
            return {k: v for k, v in kw.items() if k in allowed and v is not None}

        common = dict(repo_id=self._repo_id, root=root)
        common.update(self._encoder_kwargs(LeRobotDataset))

        if not exists and root.exists():
            # LeRobotDataset.create() does root.mkdir(exist_ok=False), so it
            # aborts if the directory merely exists — even when empty. An
            # operator pre-creating the path, or any tooling that mkdir -p's it,
            # would otherwise cost a whole session's dataset while the TUI looks
            # healthy. Clear an empty directory out of the way; if it holds
            # something we don't recognise, leave it alone and shard beside it.
            if not any(root.iterdir()):
                logger.info("[%s] clearing empty %s so create() can claim it", self.name, root)
                root.rmdir()
            else:
                logger.warning(
                    "[%s] %s exists and is not a LeRobot dataset — sharding beside it",
                    self.name, root,
                )
                exists = True  # force the sharding branch below

        if exists and not hasattr(LeRobotDataset, "resume"):
            # 0.4.x has no resume() classmethod, but its writer already knows how
            # to append: both _save_episode_data and _save_episode_video branch on
            # "self.meta.episodes is non-empty" to continue the chunk/file indices
            # instead of starting at zero. The only thing create() does wrong for
            # our purposes is build fresh metadata. So keep create() — it is what
            # initialises every internal field correctly for whichever version is
            # installed — and swap in the loaded metadata afterwards.
            resumed = self._resume_in_place(LeRobotDataset, root, common, _supported, features)
            if resumed is not None:
                self._dataset = resumed
                return
            # Incompatible on-disk dataset: appending would corrupt it, so fall
            # back to sharding beside it and merge later with
            # lerobot.datasets.aggregate.aggregate_datasets().
            base = root
            n = 1
            # create() needs a path that does not exist at all, not merely one
            # without meta/info.json — so skip any occupied sibling.
            while root.exists():
                n += 1
                root = base.parent / f"{base.name}_{n:03d}"
            logger.warning(
                "[%s] %s holds an incompatible dataset — recording this session to "
                "%s instead. Merge the shards with "
                "lerobot.datasets.aggregate.aggregate_datasets().",
                self.name, base, root,
            )
            common["root"] = root
            exists = False

        if exists:
            logger.info("[%s] resuming existing dataset at %s", self.name, root)
            self._dataset = LeRobotDataset.resume(
                **common,
                **_supported(
                    LeRobotDataset.resume,
                    video_backend=self._video_backend,
                    encoder_threads=self._encoder_threads,
                    streaming_encoding=self._streaming_encoding,
                    image_writer_processes=0,
                    image_writer_threads=self._image_writer_threads,
                ),
            )
        else:
            logger.info("[%s] creating dataset at %s", self.name, root)
            self._dataset = LeRobotDataset.create(
                fps=self._fps,
                features=features,
                use_videos=True,
                **common,
                **_supported(
                    LeRobotDataset.create,
                    robot_type=self._robot_type,
                    video_backend=self._video_backend,
                    encoder_threads=self._encoder_threads,
                    streaming_encoding=self._streaming_encoding,
                    image_writer_processes=0,
                    image_writer_threads=self._image_writer_threads,
                ),
            )

    def _resume_in_place(self, dataset_cls, root, common, supported, features):
        """Append to the dataset already at ``root`` on lerobot versions without resume().

        Returns the dataset, or None when the on-disk features do not match what
        this session would record — appending then would interleave frames of a
        different shape into one parquet/video series and corrupt both.

        create() is run against a throwaway directory rather than reimplemented,
        so every internal field is initialised the way the installed version
        expects; only ``meta`` (and the episode buffer derived from it) is then
        repointed at the real dataset. The append logic itself is lerobot's.
        """
        import tempfile  # noqa: PLC0415

        from lerobot.datasets.lerobot_dataset import (  # noqa: PLC0415
            LeRobotDatasetMetadata,
        )

        if not (root / "meta" / "tasks.parquet").exists():
            # Not a dataset, or one without a single saved episode. Loading it
            # would make lerobot look for the missing files on the Hugging Face Hub.
            return None

        try:
            meta = LeRobotDatasetMetadata(repo_id=self._repo_id, root=root)
        except Exception:
            logger.exception("[%s] could not read the dataset at %s", self.name, root)
            return None

        mismatch = self._feature_mismatch(meta.features, features)
        if mismatch:
            logger.warning("[%s] cannot append to %s: %s", self.name, root, mismatch)
            return None
        if int(meta.fps) != self._fps:
            logger.warning(
                "[%s] cannot append to %s: fps %s on disk, %s configured",
                self.name, root, meta.fps, self._fps,
            )
            return None

        staging = Path(tempfile.mkdtemp(prefix="rr_lerobot_resume_"))
        try:
            probe = dict(common)
            probe["root"] = staging / "ds"
            dataset = dataset_cls.create(
                fps=self._fps,
                features=features,
                use_videos=True,
                **probe,
                **supported(
                    dataset_cls.create,
                    robot_type=self._robot_type,
                    video_backend=self._video_backend,
                    encoder_threads=self._encoder_threads,
                    streaming_encoding=self._streaming_encoding,
                    image_writer_processes=0,
                    image_writer_threads=self._image_writer_threads,
                ),
            )
        finally:
            shutil.rmtree(staging, ignore_errors=True)

        dataset.meta = meta
        dataset.repo_id = meta.repo_id
        dataset.root = meta.root
        # Built from the throwaway metadata, so it carries episode_index 0. Rebuild
        # it now that meta knows how many episodes are already on disk, or the
        # first episode of this session would overwrite episode 0.
        dataset.episode_buffer = dataset.create_episode_buffer()
        # Left as None deliberately: _save_episode_data treats "no latest episode
        # yet, but meta.episodes is non-empty" as the resume case and picks up the
        # chunk/file indices from the last episode on disk.
        dataset.latest_episode = None
        dataset._current_file_start_frame = None

        logger.info(
            "[%s] resuming dataset at %s — %d episode(s), %d frame(s) already recorded",
            self.name, root, meta.total_episodes, meta.total_frames,
        )
        return dataset

    # Columns LeRobot adds to every dataset itself, so they appear in the
    # on-disk feature spec but never in the one we hand to create().
    _LEROBOT_BOOKKEEPING_FEATURES = frozenset(
        {"timestamp", "frame_index", "episode_index", "index", "task_index"}
    )

    @classmethod
    def _feature_mismatch(cls, on_disk: dict, wanted: dict) -> str:
        """Describe the first incompatibility between two feature specs, or "".

        Extra keys on disk still block: an existing dataset with a camera this
        session is not recording would get episodes missing that video key.
        """
        missing = set(wanted) - set(on_disk)
        extra = set(on_disk) - set(wanted) - cls._LEROBOT_BOOKKEEPING_FEATURES
        if missing or extra:
            return (
                f"feature keys differ (missing on disk: {sorted(missing)}, "
                f"only on disk: {sorted(extra)})"
            )
        for key, want in wanted.items():
            have = on_disk[key]
            if tuple(have["shape"]) != tuple(want["shape"]):
                return f"{key} shape {tuple(have['shape'])} on disk, {tuple(want['shape'])} configured"
            if have["dtype"] != want["dtype"]:
                return f"{key} dtype {have['dtype']} on disk, {want['dtype']} configured"
        return ""

    def _encoder_kwargs(self, dataset_cls) -> dict:
        """Translate the codec settings to whichever encoder API this lerobot has.

        Newer checkouts take a full ``RGBEncoderConfig`` (codec, CRF, GOP,
        preset); the 0.4.x line accepts only ``vcodec`` and hardcodes crf=30 / g=2 inside
        encode_video_frames(), so quality and GOP are not reachable there.
        Note LeRobot validates against its own codec names — "h264", not
        "libx264" — even though both resolve to the same encoder.
        """
        import inspect  # noqa: PLC0415

        create_params = set(inspect.signature(dataset_cls.create).parameters)

        if "rgb_encoder" in create_params:
            from lerobot.configs import RGBEncoderConfig  # noqa: PLC0415

            return {
                "rgb_encoder": RGBEncoderConfig(
                    vcodec=self._vcodec,
                    pix_fmt=self._pix_fmt,
                    crf=self._crf,
                    g=self._gop,
                    preset=self._preset,
                )
            }

        if "vcodec" in create_params:
            self._patch_legacy_encoder()
            return {"vcodec": self._vcodec}

        logger.warning("[%s] installed lerobot exposes no encoder settings", self.name)
        return {}

    def _patch_legacy_encoder(self) -> None:
        """Make crf/gop reachable on the 0.4.x line, which hardcodes them.

        0.4.x's ``_encode_video_worker`` calls ``encode_video_frames(img_dir,
        temp_path, fps, vcodec=..., overwrite=True)`` and never forwards crf or
        g, so the function's own defaults (crf=30, g=2) always win — a keyframe
        every other frame, which is what makes the stock files ~4x larger than
        they need to be.

        The version ceiling is real: this venv is Python 3.11 (pyproject pins
        ``>=3.11,<3.12``, and the ZED wheel in dependencies/ is cp311-only),
        while lerobot >=0.5 requires >=3.12 and numpy>=2. 0.4.4 is the last
        release that fits, and it exposes no encoder config either — only
        ``vcodec`` — so inject the settings at the call boundary instead.

        Two paths need it, because 0.4.4 added streaming encoding:

        * staged  — ``_encode_video_worker`` resolves ``encode_video_frames``
          from module globals at call time, and we pass parallel_encoding=False,
          so the call stays in this process where the patch applies. Under
          parallel encoding it would run in a subprocess and silently revert.
        * streaming — ``StreamingVideoEncoder`` is constructed inside
          ``create()``/``resume()`` with g=2, crf=30 written in literally.
          Patched below, otherwise turning on streaming_encoding would quietly
          undo the file-size win this method exists to deliver.
        """
        import functools  # noqa: PLC0415

        import lerobot  # noqa: PLC0415
        from lerobot.datasets import lerobot_dataset as _ld  # noqa: PLC0415

        self._patch_streaming_encoder()

        orig = getattr(_ld, "encode_video_frames", None)
        if orig is None or getattr(orig, "_rr_patched", False):
            return

        crf, gop, pix_fmt, preset = self._crf, self._gop, self._pix_fmt, self._preset

        @functools.wraps(orig)
        def _patched(*args, **kwargs):
            if crf is not None:
                kwargs.setdefault("crf", crf)
            if gop is not None:
                kwargs.setdefault("g", gop)
            kwargs.setdefault("pix_fmt", pix_fmt)
            # 0.4.x only forwards `preset` for libsvtav1 (int scale); x264's
            # string presets are ignored there, and "medium" is its default.
            if isinstance(preset, int):
                kwargs.setdefault("preset", preset)
            return orig(*args, **kwargs)

        _patched._rr_patched = True
        _ld.encode_video_frames = _patched
        logger.info(
            "[%s] patched lerobot %s encoder defaults -> vcodec=%s crf=%s g=%s",
            self.name, getattr(lerobot, "__version__", "?"), self._vcodec, crf, gop,
        )

    def _patch_streaming_encoder(self) -> None:
        """Apply crf/gop to the streaming encoder, which also hardcodes them.

        ``create()`` builds ``StreamingVideoEncoder(..., g=2, crf=30,
        preset=None)`` with the numbers written in literally, so without this a
        streaming session writes a keyframe every second frame. On this rig the
        recordings land on a spinning disk, so those extra bytes come straight
        out of the capture headroom that streaming encoding was enabled to win
        back.

        Patched on the class rather than at the construction site because the
        call happens inside lerobot's own ``create()``, which we do not wrap.
        """
        import functools  # noqa: PLC0415

        try:
            from lerobot.datasets import video_utils as _vu  # noqa: PLC0415
        except Exception:
            return
        cls = getattr(_vu, "StreamingVideoEncoder", None)
        if cls is None or getattr(cls.__init__, "_rr_patched", False):
            return

        orig_init = cls.__init__
        crf, gop, pix_fmt = self._crf, self._gop, self._pix_fmt

        @functools.wraps(orig_init)
        def _init(self_enc, *args, **kwargs):
            # Overwrite rather than setdefault: create() passes the hardcoded
            # values positionally-by-keyword, so a default would never win.
            if crf is not None:
                kwargs["crf"] = crf
            if gop is not None:
                kwargs["g"] = gop
            kwargs["pix_fmt"] = pix_fmt
            return orig_init(self_enc, *args, **kwargs)

        _init._rr_patched = True
        cls.__init__ = _init
        logger.info(
            "[%s] patched StreamingVideoEncoder defaults -> crf=%s g=%s", self.name, crf, gop
        )

    def _write_summary(
        self, snap: dict | None, n_written: int, saved: bool, encoder_drops: dict[str, int]
    ) -> None:
        """Drop a per-episode report next to the MCAP files for drop auditing.

        ``snap`` is the counter snapshot taken in stop_recording(), not live
        state — see the note there.
        """
        snap = snap or {}
        save_dir = snap.get("save_dir")
        if not save_dir:
            return
        summary = {
            "lerobot_repo_id": self._repo_id,
            "fps": self._fps,
            "frames_sampled": snap.get("sampled", 0),
            "frames_written": n_written,
            "primary_camera": self._primary_camera,
            "primary_gaps": snap.get("gaps", 0),
            "incomplete_frames": snap.get("incomplete", 0),
            "max_gap_s": round(snap.get("max_gap_s", 0.0), 6),
            "writer_queue_drops": snap.get("queue_drops", 0),
            # Frames missing from a camera's video but not from the table: from
            # the first one on, that video runs ahead of the states and actions.
            "encoder_drops": encoder_drops,
            "saved": saved,
            "clean": (
                saved
                and n_written == snap.get("sampled", 0)
                and not encoder_drops
                and snap.get("gaps", 0) == 0
                and snap.get("queue_drops", 0) == 0
                and snap.get("incomplete", 0) == 0
            ),
            "verify_hint": (
                "Compare frames_written against len(np.load('"
                f"{self._primary_camera.split('/')[0]}-rgb-timestamp.npy')) — the MP4 "
                "sidecar is written in-process and cannot drop, so it is ground truth "
                "for how many frames the sensor actually produced."
            ),
        }
        try:
            path = Path(save_dir) / "lerobot_recorder_summary.json"
            path.write_text(json.dumps(summary, indent=2))
            if not summary["clean"]:
                logger.error("[%s] episode NOT clean: %s", self.name, summary)
        except Exception:
            logger.exception("[%s] failed to write episode summary", self.name)

    # ------------------------------------------------------------------

    @classmethod
    def build_kwargs(cls, params: dict) -> dict:
        return {
            "name": params["name"],
            # Per-task, supplied by a leaf under configs/yam/tasks/. Absent here
            # rather than KeyError-ing so __init__ can raise the message that
            # says where it belongs.
            "repo_id": params.get("repo_id", ""),
            "root": params.get("root"),
            "root_follows_session": bool(params.get("root_follows_session", False)),
            "session_dataset_dirname": params.get("session_dataset_dirname", "lerobot_dataset"),
            "task": params.get("task", ""),
            "fps": params.get("fps", 30),
            "robot_type": params.get("robot_type"),
            "primary_camera": params.get("primary_camera", ""),
            "cameras": params.get("cameras"),
            "image_keys": params.get("image_keys"),
            "state_topics": params.get("state_topics"),
            "action_topics": params.get("action_topics"),
            "poll_freq": params.get("poll_freq"),
            "max_queue": params.get("max_queue", 1800),
            "streaming_encoding": params.get("streaming_encoding", True),
            "video_backend": params.get("video_backend"),
            "encoder_threads": params.get("encoder_threads"),
            "vcodec": params.get("vcodec", "h264"),
            "crf": params.get("crf", 18),
            "gop": params.get("gop", 15),
            "preset": params.get("preset", "medium"),
            "pix_fmt": params.get("pix_fmt", "yuv420p"),
            "image_writer_threads": params.get("image_writer_threads"),
        }
