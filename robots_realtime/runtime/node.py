"""Node base class and ProcessHost.

A Node is the unit of independent execution in the ZMQ node graph.  Each node:
  - Owns one piece of hardware (or a sim backend, or agent logic)
  - Runs its own loop — either flat-out (poll_freq=None) or at a fixed rate
  - Publishes state to the bus AND writes to its injected Writer at every call
  - Optionally subscribes to commands

ProcessHost spawns a Node in its own OS process and exposes a thin REQ/REP
control socket so the Session can start, stop, and query it.  The control loop
handles START_RECORDING / STOP_RECORDING while node.run() is executing.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import sys
import threading
import time
from abc import ABC, abstractmethod
from enum import Enum, auto
from pathlib import Path

import zmq

from robots_realtime.runtime.perf import PerfStats
from robots_realtime.runtime.transport.message_bus import DEFAULT_PUB_PORT, DEFAULT_SUB_PORT
from robots_realtime.runtime.transport.publisher import Publisher
from robots_realtime.runtime.transport.subscriber import Subscriber

logger = logging.getLogger(__name__)


# ── NodeRole ──────────────────────────────────────────────────────────────────


class NodeRole(Enum):
    CONTROLLER = auto()
    ROBOT      = auto()
    SENSOR     = auto()
    EVENT      = auto()


# ── Node ──────────────────────────────────────────────────────────────────────


class Node(ABC):
    """Abstract base for all nodes.

    Subclasses declare:
        name            : str               unique node name on the bus
        role            : NodeRole          semantic role (default ROBOT)
        published_topics: list[str]         topic suffixes this node produces
        subscribed_topics: list[str]        full topic strings this node consumes
        poll_freq       : float | None      inner loop rate; None = flat-out
        publish_freq    : float | None      ZMQ send rate; None = every step
        subscriber_driven: bool             if True, block on sub instead of sleeping
    """

    name: str = ""
    role: NodeRole = NodeRole.ROBOT
    published_topics: list[str] = []
    subscribed_topics: list[str] = []
    poll_freq: float | None = None
    publish_freq: float | None = None
    subscriber_driven: bool = False
    # Seconds ProcessHost waits for a clean exit before SIGKILL. Hardware nodes
    # want this short so a wedged driver can't hang shutdown; nodes that must
    # flush expensive work in cleanup() (e.g. LeRobotRecorderNode encoding an
    # episode's video) raise it, or that work is killed half-written.
    stop_timeout: float = 3.0
    # Seconds a home() that is still running at shutdown may keep going before
    # it is aborted. 0 suits a node whose cleanup() moves the hardware itself.
    home_finish_s: float = 0.0

    _step_count: int = 0
    _step_hz: float = 0.0
    _last_stats_t: float = 0.0
    _stats_interval: float = 1.0

    def __init__(
        self,
        name: str | None = None,
        writer=None,
        pub_host: str = "127.0.0.1",
        pub_port: int = DEFAULT_PUB_PORT,
        sub_host: str = "127.0.0.1",
        sub_port: int = DEFAULT_SUB_PORT,
    ) -> None:
        if name is not None:
            self.name = name
        assert self.name, "Node.name must be set"

        self._pub_host = pub_host
        self._pub_port = pub_port
        self._sub_host = sub_host
        self._sub_port = sub_port

        # Injected writer — stored for pickling; passed to Publisher in run()
        self._writer = writer  # Writer | None

        self._publisher: Publisher | None = None
        self._subscriber: Subscriber | None = None
        # Per-loop perf accumulator. Subclasses call self._perf.record(label, ms)
        # inside step(); the base loop records loop period + step() duration and
        # flushes a summary once per interval via _tick().
        self._perf = PerfStats(self.name)
        self._stop = False
        self._recording: bool = False
        # Session-level gate toggled via `session.toggle_pause()` (space in TUI).
        # Base behaviour is a no-op; RobotNode overrides to stop issuing joint
        # commands while paused so the motors hold their last pose.
        self._paused: bool = False
        # home() runs on its own thread. It is only accepted between setup() and
        # cleanup(), so it never shares the driver with a startup or shutdown move.
        self._home_thread: threading.Thread | None = None
        self._accepts_home = False
        self._home_abort = False

    # ------------------------------------------------------------------
    # Subclass interface
    # ------------------------------------------------------------------

    @abstractmethod
    def setup(self) -> None:
        """Open hardware handles, allocate resources."""

    @abstractmethod
    def step(self) -> None:
        """Called at poll_freq (or flat-out).  Read hardware, publish."""

    def cleanup(self) -> None:
        """Release hardware handles.  Called after the loop exits."""

    @property
    def web_endpoints(self) -> list[str]:
        """Return human-readable localhost URLs this node exposes (e.g. viser)."""
        return []

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def start_recording(self, save_dir: str) -> None:
        """Open the writer and start recording."""
        if self._writer is not None:
            self._writer.open(save_dir, self.name)
        self._recording = True

    def stop_recording(self) -> str:
        """Close the writer and stop recording.  Returns the output path."""
        self._recording = False
        if self._writer is not None and self._writer.is_open:
            return self._writer.close()
        return ""

    def discard_recording(self) -> str:
        """Stop recording and throw the episode away.

        Default is a plain stop: the session deletes the episode directory, so
        anything a Writer put there goes with it. Nodes that write *outside*
        that directory — LeRobotRecorderNode appends to a dataset elsewhere —
        must override this, or a discarded episode survives in their output.
        """
        return self.stop_recording()

    # ------------------------------------------------------------------
    # Pause / resume — session-level gate driven by the TUI (space key)
    # ------------------------------------------------------------------

    def pause(self) -> None:
        """Called when the session enters pause. Default: set the flag only.

        RobotNode overrides this to stop issuing joint commands so the motors
        hold their last pose. Other node types are free to ignore it.
        """
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    @property
    def is_paused(self) -> bool:
        return self._paused

    # ------------------------------------------------------------------
    # Home — move to the configured home pose (h key in the TUI)
    # ------------------------------------------------------------------

    def home(self) -> None:
        """Move to the configured home pose.  Default: no-op.

        RobotNode and AgentNode override this; cameras and recorders ignore it.
        Called on a background thread inside the node subprocess (see
        start_home), so implementations may block for the whole motion, but
        they must return promptly once abort_home() has been called.
        Session.home() pauses every node first, so RobotNode.step() is not
        issuing joint commands while the interpolation runs.
        """

    def start_home(self) -> None:
        """Run home() on a background thread, one at a time."""
        if not self._accepts_home:
            logger.warning(f"[{self.name}] starting up or shutting down — home ignored")
            return
        if self._home_thread is not None and self._home_thread.is_alive():
            logger.warning(f"[{self.name}] home already in progress — ignoring")
            return

        def _run() -> None:
            try:
                self.home()
            except Exception:
                logger.exception(f"[{self.name}] home failed")

        self._home_thread = threading.Thread(target=_run, daemon=True, name="Home")
        self._home_thread.start()

    def abort_home(self) -> None:
        """Make a running home() return, and any later one do nothing (shutdown only)."""
        self._home_abort = True

    def _end_home(self) -> None:
        """Get home() off the hardware, so that cleanup() has it to itself."""
        self._accepts_home = False
        thread = self._home_thread
        if thread is not None and self.home_finish_s > 0:
            thread.join(timeout=self.home_finish_s)
        self.abort_home()
        if thread is not None:
            thread.join(timeout=1.0)
            if thread.is_alive():
                logger.error(f"[{self.name}] home did not stop — cleaning up regardless")

    def home_duration_estimate(self) -> float:
        """Seconds home() will take, or 0.0 if this node doesn't move.

        Read in the parent process (before the node is forked) so the TUI can
        size the window during which [q] and [space] are ignored. An estimate
        is enough: it only gates keys, and erring long merely holds those keys
        a moment past the motion.
        """
        return 0.0

    # ------------------------------------------------------------------
    # Transport helpers (available inside step())
    # ------------------------------------------------------------------

    def publish(
        self,
        topic_suffix: str,
        data: dict,
        ts: float | None = None,
        record: bool = True,
        record_data: dict | None = None,
    ) -> bool:
        """Publish data on ``"{self.name}/{topic_suffix}"``.

        Also writes to self._writer at every call (full poll rate), and sends
        on the ZMQ bus throttled by publish_freq. Pass ``record=False`` to
        skip the writer for this call (the message still goes on the bus).
        Pass ``record_data`` to write a different (e.g. full-fidelity) payload
        to disk than the one shipped on the wire.
        """
        assert self._publisher is not None, "publish() called before run()"
        return self._publisher.publish(
            topic_suffix, data, ts=ts, record=record, record_data=record_data
        )

    def get_latest(self, topic: str) -> dict | None:
        """Return latest data dict for a subscribed topic, or None."""
        assert self._subscriber is not None, "get_latest() called before run()"
        return self._subscriber.get_data(topic)

    def get_timestamp(self, topic: str) -> float | None:
        assert self._subscriber is not None
        return self._subscriber.get_timestamp(topic)

    # ------------------------------------------------------------------
    # YAML config classmethod
    # ------------------------------------------------------------------

    @classmethod
    def build_kwargs(cls, params: dict) -> dict:
        """Build constructor kwargs from a YAML params dict.

        Subclasses should override this to extract their specific parameters.
        Default implementation returns {"name": params["name"]}.
        """
        return {"name": params["name"]}

    # ------------------------------------------------------------------
    # Main loop (called by ProcessHost worker)
    # ------------------------------------------------------------------

    def run(self) -> None:
        self._publisher = Publisher(
            node_name=self.name,
            writer=self._writer,
            publish_freq=self.publish_freq,
            host=self._pub_host,
            port=self._pub_port,
        )
        if self.subscribed_topics:
            self._subscriber = Subscriber(
                topics=self.subscribed_topics,
                host=self._sub_host,
                port=self._sub_port,
            )

        self.setup()

        self._step_count = 0
        self._last_stats_t = time.perf_counter()
        self._perf.reset()
        self._accepts_home = True

        try:
            if self.subscriber_driven:
                self._run_subscriber_driven()
            elif self.poll_freq is None:
                self._run_flat_out()
            else:
                self._run_fixed_rate()
        finally:
            try:
                self._end_home()
            finally:
                self.cleanup()
            if self._publisher:
                self._publisher.close()
            if self._subscriber:
                self._subscriber.close()

    def _tick(self) -> None:
        """Count one step and publish step_hz once per _stats_interval seconds."""
        self._step_count += 1
        now = time.perf_counter()
        elapsed = now - self._last_stats_t
        if elapsed >= self._stats_interval:
            self._step_hz = self._step_count / elapsed
            self._step_count = 0
            self._last_stats_t = now
            if self._publisher is not None:
                self.publish("_step_hz", {"step_hz": self._step_hz})
        self._perf.maybe_log()

    def _timed_step(self, prev_loop_t: float | None) -> float:
        """Run step() once, recording loop period and step() duration (ms).

        Returns the perf_counter timestamp taken just before step() so the
        caller can thread it back in as ``prev_loop_t`` next iteration.
        """
        t0 = time.perf_counter()
        if prev_loop_t is not None:
            self._perf.record("loop_ms", (t0 - prev_loop_t) * 1e3)
        self.step()
        self._perf.record("step_ms", (time.perf_counter() - t0) * 1e3)
        return t0

    def _run_flat_out(self) -> None:
        prev = None
        while not self._stop:
            prev = self._timed_step(prev)
            self._tick()

    def _run_fixed_rate(self) -> None:
        period = 1.0 / self.poll_freq  # type: ignore[operator]
        next_t = time.perf_counter()
        prev = None
        while not self._stop:
            prev = self._timed_step(prev)
            self._tick()
            next_t += period
            now = time.perf_counter()
            if next_t < now - period:
                next_t = now
            remaining = next_t - now
            if remaining > 3e-4:
                time.sleep(remaining - 1e-4)

    def _run_subscriber_driven(self) -> None:
        """Block on incoming messages; call step() for each batch received."""
        assert self._subscriber is not None
        # If poll_freq is also set, use it as the timeout for the blocking poll.
        timeout_ms = int(1000.0 / self.poll_freq) if self.poll_freq else 50
        prev = None
        while not self._stop:
            self._subscriber.drain_one(timeout_ms=timeout_ms)
            self._subscriber.drain()   # consume any burst that arrived
            prev = self._timed_step(prev)
            self._tick()

    def stop(self) -> None:
        self._stop = True


# ── ProcessHost ───────────────────────────────────────────────────────────────

_CTRL_READY = b"READY"
_CTRL_STOP  = b"STOP"
_CTRL_OK    = b"OK"


def _host_worker(
    node: Node,
    ctrl_addr: str,
    ready_event: mp.Event,
    log_path: Path | None = None,
) -> None:
    """Entry point for the subprocess spawned by ProcessHost.

    Control loop runs in a background thread while node.run() executes in the
    main thread.  The control loop handles:
        START               — signal main thread to start node.run()
        STOP                — call node.stop(), break out of control loop
        START_RECORDING:<d> — call node.start_recording(d)
        STOP_RECORDING      — call node.stop_recording()
        DISCARD_RECORDING   — call node.discard_recording()
        PAUSE / RESUME      — call node.pause() / node.resume()
        HOME                — launch node.home() on a background thread and ack
    """
    # Detach from the parent's terminal: redirect stdin so that
    # libraries using input() / readline don't get the TUI's setcbreak stdin.
    sys.stdin = open(os.devnull, "r")

    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        _log_file = open(log_path, "w", buffering=1)
        sys.stdout = _log_file
        sys.stderr = _log_file

    import logging as _logging
    _logging.basicConfig(
        stream=sys.stderr,
        level=_logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    ctx = zmq.Context()
    ctrl = ctx.socket(zmq.REP)
    ctrl.bind(ctrl_addr)

    # Signal that the process is alive and the control socket is bound.
    ready_event.set()

    # Event to signal the main thread that it should start node.run()
    start_event = threading.Event()
    # Event to signal that we should stop (set by STOP command)
    stop_event = threading.Event()

    def _watch_ctrl():
        """Persistent control loop — handles multiple commands."""
        while True:
            try:
                msg = ctrl.recv()
            except zmq.ZMQError:
                break

            if msg == b"START":
                ctrl.send(_CTRL_OK)
                start_event.set()
            elif msg == _CTRL_STOP:
                ctrl.send(_CTRL_OK)
                node.stop()
                stop_event.set()
                start_event.set()  # STOP may precede START if initial pause fails
                break
            elif msg.startswith(b"START_RECORDING:"):
                save_dir = msg[len(b"START_RECORDING:"):].decode()
                try:
                    node.start_recording(save_dir)
                except Exception:
                    logging.exception(f"[{node.name}] start_recording failed")
                ctrl.send(_CTRL_OK)
            elif msg == b"STOP_RECORDING":
                try:
                    node.stop_recording()
                except Exception:
                    logging.exception(f"[{node.name}] stop_recording failed")
                ctrl.send(_CTRL_OK)
            elif msg == b"DISCARD_RECORDING":
                try:
                    node.discard_recording()
                except Exception:
                    logging.exception(f"[{node.name}] discard_recording failed")
                ctrl.send(_CTRL_OK)
            elif msg == b"PAUSE":
                try:
                    node.pause()
                except Exception:
                    logging.exception(f"[{node.name}] pause failed")
                    ctrl.send(b"ERROR")
                else:
                    ctrl.send(_CTRL_OK)
            elif msg == b"CHECK_HOME":
                busy = node._home_thread is not None and node._home_thread.is_alive()
                ctrl.send(b"BUSY" if busy else _CTRL_OK)
            elif msg == b"RESUME":
                try:
                    node.resume()
                except Exception:
                    logging.exception(f"[{node.name}] resume failed")
                    ctrl.send(b"ERROR")
                else:
                    ctrl.send(_CTRL_OK)
            elif msg == b"HOME":
                # Register the thread before acknowledging so CHECK_HOME
                # cannot miss a move that has already been accepted.
                if not node.is_paused:
                    ctrl.send(b"ERROR")
                    continue
                node.start_home()
                ctrl.send(_CTRL_OK)
            else:
                # Unknown command — send OK to unblock the requester
                ctrl.send(_CTRL_OK)

    ctrl_thread = threading.Thread(target=_watch_ctrl, daemon=True, name="CtrlWatcher")
    ctrl_thread.start()

    # Block main thread until START arrives
    start_event.wait()

    if not stop_event.is_set():
        node.run()

    # Wait for the control thread to finish
    ctrl_thread.join(timeout=2.0)
    ctx.destroy(linger=0)


class ProcessHost:
    """Manages a Node running in a dedicated subprocess.

    Usage:
        host = ProcessHost(my_node)
        host.start()           # spawns subprocess, waits for ready
        host.send_start()      # tells the node to begin its loop
        ...
        host.start_recording(save_dir)  # delegate recording to node
        host.stop_recording()           # stop recording in node
        host.stop()            # sends STOP, waits for clean exit
    """

    def __init__(self, node: Node, ctrl_port: int | None = None) -> None:
        self._node = node
        self._ctrl_port = ctrl_port or _find_free_port()
        self._ctrl_addr = f"tcp://127.0.0.1:{self._ctrl_port}"
        self._proc: mp.Process | None = None
        self._ctx = zmq.Context.instance()
        self._ctrl: zmq.Socket | None = None
        # A REQ socket must alternate send/recv strictly, and the session drives
        # hosts from several threads at once (TUI keys, the record topic, the
        # episode timer). Two interleaved requests would desync it, so every
        # exchange holds this lock.
        self._ctrl_lock = threading.Lock()

    def start(self, timeout: float = 10.0, log_path: Path | None = None) -> None:
        """Spawn subprocess and wait until its control socket is bound."""
        ready = mp.Event()
        self._proc = mp.Process(
            target=_host_worker,
            args=(self._node, self._ctrl_addr, ready, log_path),
            daemon=True,
            name=f"Node-{self._node.name}",
        )
        self._proc.start()
        if not ready.wait(timeout):
            raise RuntimeError(f"ProcessHost for '{self._node.name}' timed out on start")
        self._ctrl = self._ctx.socket(zmq.REQ)
        self._ctrl.connect(self._ctrl_addr)

    def send_start(self) -> None:
        """Tell the node subprocess to begin its loop."""
        self._request(b"START")

    def _request(self, msg: bytes, timeout_ms: int = 2000) -> None:
        """Send a control message and wait for the reply, bounded by timeout_ms.

        A dead/unresponsive subprocess (e.g. crashed after a hardware fault)
        would otherwise hang this REQ socket's recv() forever — and these
        calls run synchronously on the TUI's keyboard-reading thread, so an
        unbounded hang here freezes all keyboard input session-wide.
        """
        with self._ctrl_lock:
            if self._ctrl is None:
                raise RuntimeError(f"[{self._node.name}] control socket closed; {msg!r} not sent")
            self._ctrl.setsockopt(zmq.RCVTIMEO, timeout_ms)
            self._ctrl.send(msg)
            try:
                reply = self._ctrl.recv()
                if reply != _CTRL_OK:
                    raise RuntimeError(f"[{self.node_name}] {msg!r} rejected: {reply!r}")
            except zmq.ZMQError as e:
                logger.error(f"[{self._node.name}] control request {msg!r} timed out: {e}")
                # A REQ socket that times out mid-reply is left desynced (it still
                # expects the matching recv()) — every later send() on it would
                # raise EFSM. Recreate it so subsequent calls (including the final
                # stop()) fail cleanly instead of erroring immediately.
                self._ctrl.close(linger=0)
                self._ctrl = self._ctx.socket(zmq.REQ)
                self._ctrl.connect(self._ctrl_addr)
                raise RuntimeError(f"[{self._node.name}] node did not respond to {msg!r}") from e

    def start_recording(self, save_dir: str) -> None:
        """Tell the node subprocess to start recording into save_dir."""
        self._request(f"START_RECORDING:{save_dir}".encode())

    def stop_recording(self) -> str:
        """Tell the node subprocess to stop recording.  Returns empty string."""
        self._request(b"STOP_RECORDING")
        return ""

    def discard_recording(self) -> str:
        """Tell the node subprocess to stop and throw the episode away."""
        self._request(b"DISCARD_RECORDING")
        return ""

    def pause(self) -> None:
        """Tell the node subprocess to enter its paused state."""
        self._request(b"PAUSE")

    def resume(self) -> None:
        """Tell the node subprocess to exit its paused state."""
        self._request(b"RESUME")

    def check_home_finished(self) -> None:
        self._request(b"CHECK_HOME")

    def home(self) -> None:
        """Tell the node subprocess to move to its home pose.

        Returns as soon as the node acks — the motion itself runs on a
        background thread over there, so this never blocks the TUI key thread
        for the duration of the move.
        """
        self._request(b"HOME")

    @property
    def is_alive(self) -> bool:
        """True while the node subprocess is still running."""
        return self._proc is not None and self._proc.is_alive()

    @property
    def home_duration_estimate(self) -> float:
        """How long this node's home() will run, per the node itself."""
        try:
            return float(self._node.home_duration_estimate())
        except Exception:
            return 0.0

    @property
    def manages_own_writer(self) -> bool:
        """True for nodes that write their own output (LeRobotRecorderNode)."""
        return bool(getattr(self._node, "manages_own_writer", False))

    @property
    def stop_timeout(self) -> float:
        return float(getattr(self._node, "stop_timeout", 3.0))

    def stop(self, timeout: float | None = None) -> None:
        if timeout is None:
            timeout = self.stop_timeout
        with self._ctrl_lock:
            if self._ctrl is not None:
                self._ctrl.setsockopt(zmq.RCVTIMEO, 2000)  # 2 s receive timeout
                self._ctrl.send(_CTRL_STOP)
                try:
                    self._ctrl.recv()
                except zmq.ZMQError:
                    pass  # timeout or error — proceed to kill
                self._ctrl.close(linger=0)
                self._ctrl = None
        if self._proc is not None and self._proc.is_alive():
            self._proc.join(timeout=timeout)
            if self._proc.is_alive():
                self._proc.kill()  # SIGKILL — cleanup already had its chance
            self._proc = None

    @property
    def node_name(self) -> str:
        return self._node.name

    @property
    def node_names(self) -> list[str]:
        return [self._node.name]

    @property
    def video_node_names(self) -> list[str]:
        """Node names whose writer is video-based (kept for Session compatibility)."""
        return []


def _find_free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]
