"""RobotNode — wraps any robot driver and bridges it onto the ZMQ bus.

Works with any robot that implements:
    robot.command_joint_pos(joint_pos: np.ndarray) -> None
    robot.get_observations() -> dict  # must contain "joint_pos"

Examples: i2rt MotorChainRobot (YAM), FrankaPanda (OSC torque control).

Published topics:
    ``{name}/joint_state``  — dict from robot.get_observations()

Subscribed topics (configured at construction):
    ``{cmd_topic}``         — e.g. "gello_left/joint_pos"

Command tracing (``debug_trace``)
---------------------------------
Set ``debug_trace: true`` on the node (or ``RR_TRACE=1`` in the environment to
turn it on for every RobotNode) to append one CSV row per poll tick with the
commanded and the achieved joint positions side by side. This is the highest
rate at which those two are observable: the node's ``poll_freq``, capped by the
i2rt motor-chain loop at 250 Hz (4 ms) which is what actually refreshes state
and pushes commands onto CAN. Sampling faster than that just re-logs the same
cached values.

Each row carries the raw target from the bus, the *applied* target (after the
handoff ramp — this is what reached ``command_joint_pos``), the measured
position/velocity/effort, and the age + freshness of the command message, so a
stepped command stream can be told apart from a laggy follower.
"""

from __future__ import annotations

import importlib
import os
import threading
import time
from pathlib import Path

import numpy as np
import yaml as _yaml

from robots_realtime.robots.utils import interpolate_joints
from robots_realtime.runtime.node import Node, NodeRole

# Longest time step the speed cap may move the arm by at once. The loop runs at 200 Hz; after a
# stall the arm continues at the capped speed instead of catching up in a single command.
_MAX_LIMITER_DT_S = 0.05


def _parse_max_joint_speed(value: float | list[float] | None) -> np.ndarray | None:
    if value is None:
        return None
    try:
        speed = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        speed = np.array(np.nan)
    if speed.ndim > 1 or speed.size == 0 or not np.isfinite(speed).all() or (speed < 0).any():
        raise ValueError(
            f"max_joint_speed must be one number, or one per command element, all finite and >= 0; got {value!r}"
        )
    return speed


def _resolve(obj):
    """Recursively instantiate any dict containing a ``_target_`` key."""
    if isinstance(obj, dict):
        if "_target_" in obj:
            obj = dict(obj)
            target: str = obj.pop("_target_")
            kwargs = {k: _resolve(v) for k, v in obj.items()}
            module_path, cls_name = target.rsplit(".", 1)
            mod = importlib.import_module(module_path)
            return getattr(mod, cls_name)(**kwargs)
        return {k: _resolve(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve(item) for item in obj]
    return obj


def _instantiate_from_target_yaml(config_path: str):
    """Load a YAML config and recursively instantiate all ``_target_`` objects."""
    with open(config_path) as f:
        cfg = _yaml.safe_load(f)
    return _resolve(cfg)


class RobotNode(Node):
    """Generic robot arm node.

    When loaded from YAML, ``robot`` is omitted and must be injected before
    ``setup()`` is called (or a subclass / factory overrides ``setup()``).
    The ``robot_config`` param is stored for reference but robot instantiation
    is left to the caller for hardware configs.

    Args:
        robot:        Any object implementing ``command_joint_pos()`` and
                      ``get_observations()``. Optional when loading from YAML.
        name:      Node name on the bus.
        cmd_topic: Full topic to subscribe to for joint position commands.
                   If None the node runs in read-only mode.
        command_timeout_s: Maximum age in seconds of a published command.
                   None disables the watchdog. Publisher and robot must share a clock.
        max_tracking_error_deg: Optional per-joint position error bound in degrees.
                   Excludes the gripper identified by the driver.
        home_joint_pos: Pose the TUI's [h] key drives to. Falls back to
                   startup_joint_pos; homing is skipped when both are None.
        writer:    Optional Writer injected at construction for recording.
    """

    role = NodeRole.ROBOT
    published_topics: list[str] = ["joint_state"]
    poll_freq: float | None = None
    subscriber_driven: bool = True

    def __init__(
        self,
        robot=None,
        name: str = "robot",
        cmd_topic: str | None = None,
        robot_config: str | None = None,
        poll_freq: float | None = None,
        startup_joint_pos: list[float] | None = None,
        startup_duration_s: float = 2.0,
        # Default to parking at the zero pose on shutdown; override in YAML with
        # a custom list, or set `shutdown_joint_pos: null` to skip parking.
        shutdown_joint_pos: list[float] | None = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        shutdown_duration_s: float = 2.0,
        # Pose the [h] key drives to mid-session. Defaults to startup_joint_pos
        # so homing reproduces exactly what the node did on start.
        home_joint_pos: list[float] | None = None,
        home_duration_s: float = 3.0,
        ramp_duration_s: float = 1.5,
        resume_gap_s: float = 0.2,
        max_joint_speed: float | list[float] | None = None,
        command_timeout_s: float | None = None,
        debug_trace: bool | str | None = None,
        writer=None,
        max_tracking_error_deg: float | None = None,
        **kwargs,
    ) -> None:
        self.subscribed_topics = [cmd_topic] if cmd_topic else []
        # Explicitly set poll_freq and subscriber_driven before calling super().__init__
        if poll_freq is not None:
            self.poll_freq = poll_freq
            self.subscriber_driven = False  # switch to fixed_rate mode
        super().__init__(name=name, writer=writer, **kwargs)
        self._robot = robot
        self._cmd_topic = cmd_topic
        if command_timeout_s is not None and (not np.isfinite(command_timeout_s) or command_timeout_s <= 0):
            raise ValueError("command_timeout_s must be finite and positive")
        self._command_timeout_s = command_timeout_s
        self._command_shape = None
        self._command_fault = False
        self._robot_config = robot_config  # stored for reference; instantiation is caller's job
        self._startup_joint_pos = startup_joint_pos
        self._startup_duration_s = startup_duration_s
        self._shutdown_joint_pos = shutdown_joint_pos
        self._shutdown_duration_s = shutdown_duration_s
        self._home_joint_pos = home_joint_pos
        self._home_duration_s = home_duration_s
        # True while home() interpolates on the control thread. step() must not
        # command during that window or two sources drive the arm at once,
        # which shows up as the arm juddering instead of settling.
        self._homing = False
        # Safe-handoff ramp state. On the first command and after any gap
        # longer than resume_gap_s, seed _ramp_seed from the robot's actual
        # joint_pos and blend smoothly from seed → target over ramp_duration_s
        # seconds. After the window closes, commands pass through directly so
        # the leader has full tracking authority — unlike a velocity-capped
        # ramp, this is guaranteed to terminate even if the leader is moving
        # faster than the ramp rate during the handoff window.
        self._ramp_duration_s = float(ramp_duration_s)
        self._resume_gap_s = float(resume_gap_s)
        self._ramp_seed: np.ndarray | None = None
        self._ramp_start_time: float = 0.0
        self._ramping: bool = False
        self._last_msg_ts: float = 0.0
        # Optional speed cap on what is sent to the robot, per command element
        # per second (arm joints in rad/s, gripper in strokes/s). None = no cap,
        # 0 = that element never moves.
        self._max_joint_speed = _parse_max_joint_speed(max_joint_speed)
        self._tracking_band: np.ndarray | None = None
        self._max_tracking_error_deg = max_tracking_error_deg
        if max_tracking_error_deg is not None:
            if not np.isfinite(max_tracking_error_deg) or max_tracking_error_deg <= 0:
                raise ValueError("max_tracking_error_deg must be finite and positive")
        if self._max_joint_speed is not None and shutdown_joint_pos is not None:
            # Allow a speed-limited park to outlast the default 3 s process timeout.
            self.stop_timeout = max(30.0, shutdown_duration_s + 2.0)
        if startup_joint_pos is not None:
            self._check_speed_length(len(startup_joint_pos), "startup_joint_pos")
        self._limited_cmd: np.ndarray | None = None  # None = start from the actual pose
        self._limited_t: float = 0.0
        self._joint_limits: np.ndarray | None = None  # (n_arm, 2), read from the driver in setup()
        self._pose_warned = False
        # Timestamp of the newest command seen while paused or homing. That command
        # predates the resume, so it is never executed.
        self._gated_cmd_ts: float | None = None

        # ── Command/state trace ───────────────────────────────────────────────
        # debug_trace: True / a path / None. RR_TRACE=1 forces it on everywhere.
        if debug_trace is None and os.environ.get("RR_TRACE", "0") != "0":
            debug_trace = True
        self._trace_path: Path | None = None
        if debug_trace:
            if isinstance(debug_trace, str):
                self._trace_path = Path(debug_trace)
            else:
                root = Path(os.environ.get("RR_TRACE_DIR", "debug_traces"))
                self._trace_path = root / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self._trace_file = None
        self._trace_rows: list[str] = []
        self._trace_last_flush: float = 0.0
        self._last_applied: np.ndarray | None = None

    # ── Command/state trace helpers ───────────────────────────────────────────

    def _trace_open(self) -> None:
        if self._trace_path is None:
            return
        self._trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._trace_file = open(self._trace_path, "w", buffering=1024 * 1024)
        n_cmd = 7
        n_arm = 6
        cols = ["t", "cmd_ts", "cmd_age_ms", "cmd_fresh", "ramping"]
        cols += [f"target_{i}" for i in range(n_cmd)]
        cols += [f"applied_{i}" for i in range(n_cmd)]
        cols += [f"meas_{i}" for i in range(n_arm)] + ["meas_gripper"]
        cols += [f"vel_{i}" for i in range(n_arm)]
        cols += [f"eff_{i}" for i in range(n_arm)]
        self._trace_file.write(",".join(cols) + "\n")
        print(f"[{self.name}] command trace -> {self._trace_path}")

    def _trace_row(
        self,
        ts: float,
        cmd_ts: float | None,
        fresh: bool,
        target: np.ndarray | None,
        applied: np.ndarray | None,
        obs: dict,
    ) -> None:
        """Append one row. Formatting is deferred string work — no I/O here."""
        if self._trace_file is None:
            return

        def _fmt(arr: object, n: int) -> list[str]:
            if arr is None:
                return [""] * n
            flat = np.asarray(arr, dtype=np.float64).ravel()
            out = [f"{v:.6f}" for v in flat[:n]]
            return out + [""] * (n - len(out))

        age = "" if cmd_ts is None else f"{(ts - cmd_ts) * 1e3:.3f}"
        parts = [
            f"{ts:.6f}",
            "" if cmd_ts is None else f"{cmd_ts:.6f}",
            age,
            "1" if fresh else "0",
            "1" if self._ramping else "0",
        ]
        parts += _fmt(target, 7)
        parts += _fmt(applied, 7)
        parts += _fmt(obs.get("joint_pos"), 6)
        parts += _fmt(obs.get("gripper_pos"), 1)
        parts += _fmt(obs.get("joint_vel"), 6)
        parts += _fmt(obs.get("joint_eff"), 6)
        self._trace_rows.append(",".join(parts))

        # Flush off the hot path, at most twice a second.
        if ts - self._trace_last_flush >= 0.5:
            self._trace_file.write("\n".join(self._trace_rows) + "\n")
            self._trace_rows.clear()
            self._trace_last_flush = ts

    def _trace_close(self) -> None:
        if self._trace_file is None:
            return
        if self._trace_rows:
            self._trace_file.write("\n".join(self._trace_rows) + "\n")
            self._trace_rows.clear()
        self._trace_file.close()
        self._trace_file = None
        print(f"[{self.name}] command trace written: {self._trace_path}")

    def setup(self) -> None:
        self._motion_lock = threading.Lock()
        if self._robot is None:
            if self._robot_config is None:
                raise RuntimeError(
                    f"[{self.name}] RobotNode.robot is None — inject a robot driver before starting. "
                    f"(robot_config={self._robot_config!r})"
                )
            self._robot = _instantiate_from_target_yaml(self._robot_config)

        if (self._cmd_topic or self._max_tracking_error_deg is not None) and hasattr(self._robot, "get_joint_pos"):
            self._command_shape = np.shape(self._robot.get_joint_pos())
        if self._max_joint_speed is not None or self._max_tracking_error_deg is not None:
            if self._command_shape:
                self._check_speed_length(self._command_shape[0], "the robot's joint vector")
            info = self._robot.get_robot_info() if hasattr(self._robot, "get_robot_info") else {}
            if self._max_tracking_error_deg is not None:
                if not self._command_shape or len(self._command_shape) != 1:
                    raise ValueError("Tracking limits require a joint position vector")
                self._tracking_band = np.full(self._command_shape, np.deg2rad(self._max_tracking_error_deg))
                if info.get("gripper_index") is not None:
                    self._tracking_band[info["gripper_index"]] = np.inf
            if info.get("joint_limits") is not None:
                self._joint_limits = np.asarray(info["joint_limits"], dtype=np.float64)

        if self._startup_joint_pos is not None:
            print(f"[{self.name}] Moving to startup pose over {self._startup_duration_s:.1f}s")
            try:
                interpolate_joints(
                    self._robot, self._startup_joint_pos, self._startup_duration_s,
                    max_joint_speed=self._max_joint_speed, tracking_band=self._tracking_band,
                )
            except Exception:
                # Node.run only enters its cleanup block after setup succeeds.
                if hasattr(self._robot, "stop"):
                    self._robot.stop()
                raise
            print(f"[{self.name}] Startup pose reached")

        self._trace_open()

    def pause(self) -> None:
        super().pause()
        # PAUSE can arrive before setup. Once running, drain any step that
        # passed the gate before acknowledging the request.
        if hasattr(self, "_motion_lock"):
            with self._motion_lock:
                self._reset_motion()

    def _reset_motion(self) -> None:
        self._ramping = False
        self._last_msg_ts = 0.0
        self._limited_cmd = None

    def step(self) -> None:
        with self._motion_lock:
            self._step_locked()

    def _step_locked(self) -> None:
        ts = time.time()
        now = time.monotonic()

        # Paused or homing: don't issue joint commands. i2rt's internal control
        # loop keeps the motors at the last commanded position. Skip
        # _last_msg_ts updates so that on resume the gap > resume_gap_s
        # triggers a fresh ramp seed.
        #
        # _homing is checked independently of _paused so a resume that lands
        # mid-home cannot start the ramp on top of the running interpolation —
        # correctness here must not depend on the TUI's key-gate timing.
        if self._paused or self._homing:
            # Cancel any in-flight ramp and force the next command to seed a
            # fresh one. Resetting _last_msg_ts (rather than relying on the
            # resume_gap_s heuristic) makes the handoff unconditional: even a
            # pause shorter than resume_gap_s, or one landing mid-ramp, still
            # gets a ramp seeded from the arm's actual position. Without it the
            # first command after the gate would pass straight through and the
            # arm would snap to the leader's pose.
            self._reset_motion()
            # A policy stops publishing while paused, so its last command stays in
            # the subscriber. Executing it on resume would send the arm back to
            # where it was before the pause (or before homing).
            if self._cmd_topic:
                self._gated_cmd_ts = self.get_timestamp(self._cmd_topic)
            self.publish("joint_state", self._robot.get_observations(), ts=ts)
            return

        target: np.ndarray | None = None
        applied: np.ndarray | None = None
        cmd_ts: float | None = None
        is_new = False

        if self._cmd_topic:
            # Read both fields under the same subscriber lock. A new timestamp
            # must never make an older target appear fresh.
            envelope = self._subscriber.get_latest(self._cmd_topic)
            cmd = envelope["data"] if envelope is not None else None
            cmd_ts = envelope["ts"] if envelope is not None else None
            if cmd_ts is not None and cmd_ts == self._gated_cmd_ts:
                cmd = cmd_ts = None
            if cmd is not None:
                try:
                    target = np.array(cmd["joint_pos"], dtype=np.float64)
                except (KeyError, TypeError, ValueError, OverflowError):
                    target = None
                timeout = self._command_timeout_s
                received = time.time()
                age = received - cmd_ts if cmd_ts is not None else None
                stale = timeout is not None and (age is None or not 0 <= age <= timeout)
                invalid = (
                    target is None or target.ndim != 1 or not target.size
                    or (self._command_shape is not None and target.shape != self._command_shape)
                    or not np.isfinite(target).all()
                )
                if stale or invalid:
                    if not self._command_fault:
                        print(f"[{self.name}] stale or invalid command, holding position", flush=True)
                    self._command_fault = True
                    # Hold without sending anything. Only a brief expiry of the
                    # last accepted, speed-limited command can resume in place.
                    short_hold = (
                        not invalid
                        and self._max_joint_speed is not None
                        and cmd_ts == self._last_msg_ts
                        and age is not None
                        and 0 <= age <= self._resume_gap_s
                    )
                    if not short_hold:
                        self._reset_motion()
                    self.publish("joint_state", self._robot.get_observations(), ts=ts)
                    return
                if self._command_fault and self._limited_cmd is not None:
                    if cmd_ts <= self._last_msg_ts or received - self._last_msg_ts > self._resume_gap_s:
                        self._reset_motion()
                    else:
                        # Freeze the ramp and spend no motion budget for held
                        # time. The tracking bound still applies on this tick.
                        if self._ramping:
                            self._ramp_start_time += now - self._limited_t
                        self._limited_t = now
                self._command_fault = False
                # End-to-end latency from the agent's publish timestamp to this
                # poll consuming the command. Captures CAN freshness + publish +
                # serialization + transport + however long this cmd sat in the
                # subscriber's latest-buffer waiting for the next 200 Hz tick.
                if cmd_ts is not None:
                    self._perf.record("cmd_age_ms", (ts - cmd_ts) * 1e3)
                is_new = cmd_ts is not None and cmd_ts != self._last_msg_ts

                # Trigger a handoff ramp on first message ever or after a cmd-stream gap.
                # Seed from get_joint_pos() (full 7-element vector in command space) —
                # NOT get_observations()["joint_pos"] which omits the gripper on i2rt
                # MotorChainRobot and would cause a shape mismatch.
                if is_new and (self._last_msg_ts == 0.0 or (cmd_ts - self._last_msg_ts) > self._resume_gap_s):
                    seed = self._actual_joint_pos(target.shape)
                    if seed is None and hasattr(self._robot, "get_joint_pos"):
                        self._reset_motion()
                        self.publish("joint_state", self._robot.get_observations(), ts=ts)
                        return
                    self._ramp_seed = seed if seed is not None else target.copy()
                    self._ramp_start_time = now
                    self._ramping = self._ramp_duration_s > 0.0
                if is_new:
                    self._last_msg_ts = cmd_ts

                _t_cmd = time.perf_counter()
                applied = target
                if self._ramping and self._ramp_seed is not None:
                    alpha = (now - self._ramp_start_time) / self._ramp_duration_s
                    if alpha >= 1.0:
                        self._ramping = False
                    else:
                        alpha = max(0.0, alpha)
                        applied = (1.0 - alpha) * self._ramp_seed + alpha * target
                if self._max_joint_speed is not None or self._tracking_band is not None:
                    applied = self._limit_speed(applied, now)
                if applied is not None:
                    self._robot.command_joint_pos(applied)
                self._perf.record("robot_cmd_ms", (time.perf_counter() - _t_cmd) * 1e3)

                # Steppiness metrics. "cmd_fresh" is only recorded when a new
                # message actually arrived, so PerfStats' n/s for it is the
                # *effective* command rate reaching the arm — which is the
                # number to compare against the poll rate when motion looks
                # stepped. cmd_step_mrad is how far each fresh command jumps.
                if is_new and applied is not None:
                    self._perf.record("cmd_fresh_ms", (ts - cmd_ts) * 1e3 if cmd_ts else 0.0)
                    if self._last_applied is not None:
                        self._perf.record(
                            "cmd_step_mrad",
                            float(np.abs(applied - self._last_applied).max()) * 1e3,
                        )
                    self._last_applied = applied.copy()

        _t_obs = time.perf_counter()
        obs = self._robot.get_observations()
        self._perf.record("robot_obs_ms", (time.perf_counter() - _t_obs) * 1e3)

        if applied is not None:
            meas = obs.get("joint_pos")
            if meas is not None:
                n = min(len(meas), len(applied))
                self._perf.record(
                    "track_err_mrad",
                    float(np.abs(np.asarray(meas[:n]) - applied[:n]).max()) * 1e3,
                )

        self._trace_row(ts, cmd_ts, is_new, target, applied, obs)
        self.publish("joint_state", obs, ts=ts)

    def _check_speed_length(self, n: int, what: str) -> None:
        speed = self._max_joint_speed
        if speed is not None and speed.size not in (1, n):
            raise ValueError(f"[{self.name}] max_joint_speed has {speed.size} values but {what} has {n}")

    def _actual_joint_pos(self, shape: tuple[int, ...]) -> np.ndarray | None:
        """The robot's pose in command space, or None if it cannot be read in that shape."""
        try:
            pos = np.array(self._robot.get_joint_pos(), dtype=np.float64)
        except (AttributeError, TypeError, ValueError, OverflowError):
            return None
        return pos if pos.shape == shape and np.isfinite(pos).all() else None

    def _limit_speed(self, target: np.ndarray, now: float) -> np.ndarray | None:
        """Move from the previous command toward ``target`` at no more than max_joint_speed.

        Returns None, i.e. send nothing and let the arm hold, while the starting pose is
        unknown: without it the first command would be an uncapped jump.
        """
        if not np.isfinite(target).all():
            self._reset_motion()
            return None
        if self._joint_limits is not None:
            # The driver clips to the same limits, but only after this. Integrating past
            # them would keep the arm at the limit for a while after the target is back.
            n = len(self._joint_limits)
            target = target.copy()
            target[:n] = np.clip(target[:n], self._joint_limits[:, 0], self._joint_limits[:, 1])
        dt = min(now - self._limited_t, _MAX_LIMITER_DT_S)
        # Feedback is needed every tick when tracking is bounded, even
        # when the policy is still publishing the same target.
        if self._limited_cmd is None or self._tracking_band is not None:
            measured = self._actual_joint_pos(target.shape)
            if measured is None:
                self._reset_motion()
                if not self._pose_warned:
                    self._pose_warned = True
                    print(f"[{self.name}] invalid joint feedback, holding position")
                return None
            if self._limited_cmd is None:
                self._limited_cmd = measured
                dt = 0.0
        limited = target
        if self._max_joint_speed is not None:
            step = self._max_joint_speed * dt
            limited = self._limited_cmd + np.clip(target - self._limited_cmd, -step, step)
        if self._tracking_band is not None:
            # As in LeRobot, the measured-position bound takes precedence
            # if an external displacement puts the old command out of band.
            limited = np.clip(limited, measured - self._tracking_band, measured + self._tracking_band)
        if not np.isfinite(limited).all():
            self._reset_motion()
            return None
        self._limited_cmd = limited
        self._limited_t = now
        return self._limited_cmd.copy()

    def _home_target(self) -> list[float] | None:
        return self._home_joint_pos if self._home_joint_pos is not None else self._startup_joint_pos

    def home_duration_estimate(self) -> float:
        return self._home_duration_s if self._home_target() is not None else 0.0

    def home(self) -> None:
        """Interpolate to the home pose.  Session.home() pauses us first, so
        step() is not commanding the leader's pose at the same time."""
        target = self._home_target()
        if target is None or self._robot is None:
            return
        print(f"[{self.name}] Homing over {self._home_duration_s:.1f}s")
        self._homing = True
        try:
            reached = interpolate_joints(
                self._robot, target, self._home_duration_s, should_stop=lambda: self._home_abort,
                max_joint_speed=self._max_joint_speed, tracking_band=self._tracking_band,
            )
            print(f"[{self.name}] {'Home pose reached' if reached else 'Homing cut short by shutdown'}")
        finally:
            # Cleared even on failure, or step() would stay gated forever and
            # the arm would never respond to the leader again.
            self._homing = False

    def cleanup(self) -> None:
        if self._shutdown_joint_pos is not None and self._robot is not None:
            print(f"[{self.name}] Parking at shutdown pose over {self._shutdown_duration_s:.1f}s")
            try:
                interpolate_joints(
                    self._robot, self._shutdown_joint_pos, self._shutdown_duration_s,
                    max_joint_speed=self._max_joint_speed, tracking_band=self._tracking_band,
                )
                print(f"[{self.name}] Shutdown pose reached")
            except Exception as exc:
                print(f"[{self.name}] Failed to park at shutdown pose: {exc}")

        if hasattr(self._robot, "stop"):
            self._robot.stop()

        self._trace_close()

    @classmethod
    def build_kwargs(cls, params: dict) -> dict:
        kwargs = {
            "name": params["name"],
            "cmd_topic": params.get("cmd_topic"),
            "robot_config": params.get("robot_config"),
        }
        # Pass through poll_freq if specified
        if "poll_freq" in params:
            kwargs["poll_freq"] = params["poll_freq"]
        for key in (
            "startup_joint_pos",
            "startup_duration_s",
            "shutdown_joint_pos",
            "shutdown_duration_s",
            "home_joint_pos",
            "home_duration_s",
            "ramp_duration_s",
            "resume_gap_s",
            "max_joint_speed",
            "max_tracking_error_deg",
            "command_timeout_s",
            "debug_trace",
        ):
            if key in params:
                kwargs[key] = params[key]
        return kwargs
