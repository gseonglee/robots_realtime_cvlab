import logging
import signal
import sys
import time
from typing import Any, Callable, Optional

import numpy as np

TIMEOUT_INIT = False


class Timeout:
    def __init__(self, seconds: float, name: Optional[str] = None, mode: str = "error"):
        """
        Initialize the Timeout context manager.

        :param seconds: Timeout duration in seconds.
        :param name: Optional name for the operation.
        :param mode: Timeout mode. Either 'error' to raise an exception or 'warning' to print a warning.
        """
        self.seconds = seconds
        self.name = name
        self.mode = mode.lower()
        if self.mode not in {"error", "warning"}:
            raise ValueError("Mode must be either 'error' or 'warning'")

    def handle_timeout(self, signum: int, frame: Optional[object]) -> None:
        """
        Handle the timeout event.
        """
        if self.mode == "error":
            if self.name:
                raise TimeoutError(f"Operation '{self.name}' timed out after {self.seconds} seconds")
            else:
                raise TimeoutError(f"Operation timed out after {self.seconds} seconds")
        elif self.mode == "warning":
            message = "\033[91m[WARNING]\033[0m Operation"
            if self.name:
                message += f" '{self.name}'"
            message += f" exceeded {self.seconds} seconds but continues."
            print(message, file=sys.stderr)

    def __enter__(self):
        """
        Enter the context and set the timeout alarm.
        """
        global TIMEOUT_INIT
        if not TIMEOUT_INIT:
            TIMEOUT_INIT = True
        else:
            raise NotImplementedError("Nested timeouts are not supported")
        signal.signal(signal.SIGALRM, self.handle_timeout)
        signal.alarm(self.seconds)  # type: ignore

    def __exit__(self, exc_type, exc_value, traceback):
        """
        Exit the context and clear the timeout alarm.
        """
        global TIMEOUT_INIT
        TIMEOUT_INIT = False
        signal.alarm(0)  # Disable the alarm


class Rate:
    def __init__(self, rate: Optional[float], rate_name: Optional[str] = None):
        self.last = time.time()
        self.rate = rate  # when rate is None, it means we are not using rate control
        self.rate_name = rate_name

    @property
    def dt(self) -> float:
        if self.rate is None:
            return 0.0
        return 1.0 / self.rate

    def sleep(self) -> None:
        if self.rate is None:
            return
        if self.last + self.dt < time.time() - 0.001:
            logging.warning(
                f"Already behind schedule {self.rate_name} by {time.time() - (self.last + self.dt)} seconds"
            )
        else:
            needed_sleep = max(0, self.last + self.dt - time.time() - 0.0001)  # 0.0001 is the time it takes to sleep
            time.sleep(needed_sleep)
        self.last = time.time()


def interpolate_joints(
    robot: Any,
    target: Any,
    duration_s: float,
    should_stop: Optional[Callable[[], bool]] = None,
    max_joint_speed: np.ndarray | None = None,
    tracking_band: np.ndarray | None = None,
) -> bool:
    """Drive ``robot`` in a straight joint-space line from where it is to ``target``.

    The same motion as i2rt's MotorChainRobot.move_joints(), which cannot be
    interrupted. ``should_stop`` is polled before every command; once it returns
    True nothing more is sent and the arm stays at the last commanded point.

    Returns True if the target was commanded, False if the motion was cut short.
    """
    target = np.asarray(target, dtype=np.float64)
    start = np.array(robot.get_joint_pos(), dtype=np.float64)
    if start.shape != target.shape:
        raise ValueError(f"target has shape {target.shape}, the robot reports {start.shape}")
    if start.ndim != 1 or not np.isfinite(start).all() or not np.isfinite(target).all():
        raise ValueError("Joint poses must be finite vectors")
    if not np.isfinite(duration_s) or duration_s < 0:
        raise ValueError("Invalid move duration")
    if max_joint_speed is not None:
        speed = np.broadcast_to(max_joint_speed, start.shape)
        if not np.isfinite(speed).all() or np.any(speed < 0):
            raise ValueError("Invalid joint speed")
        # A locked axis stays at its initial position throughout this move.
        target = np.where(speed == 0, start, target)
        required = np.abs(target - start) / np.where(speed == 0, 1, speed)
        duration_s = max(duration_s, float(required.max()))
    steps = max(50, int(duration_s * 25))
    command = start
    dt = duration_s / steps
    # A blocked arm must neither accumulate unexecuted steps nor jump
    # straight to the target when released. Allow up to 1 s for settling.
    extra = int(1 / dt) if tracking_band is not None and dt > 0 else 0
    for i in range(steps + 1 + extra):
        if should_stop is not None and should_stop():
            return False
        alpha = min(i / steps, 1.0)
        desired = (1.0 - alpha) * start + alpha * target
        if tracking_band is not None:
            measured = np.asarray(robot.get_joint_pos(), dtype=np.float64)
            if measured.shape != start.shape or not np.isfinite(measured).all():
                raise RuntimeError("Invalid joint feedback during pose move")
            if max_joint_speed is not None:
                step = speed * dt
                desired = command + np.clip(desired - command, -step, step)
            desired = np.clip(desired, measured - tracking_band, measured + tracking_band)
        command = desired
        robot.command_joint_pos(command.copy())
        time.sleep(dt)
        if i >= steps and (tracking_band is None or np.allclose(command, target, atol=1e-9, rtol=0)):
            return True
    raise RuntimeError("Tracking limit prevented reaching the requested pose")


def easeInOutQuad(t):
    t *= 2
    if t < 1:
        return t * t / 2
    else:
        t -= 1
        return -(t * (t - 2) - 1) / 2
