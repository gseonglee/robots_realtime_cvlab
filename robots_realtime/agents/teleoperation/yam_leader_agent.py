"""YAM Leader agent that reads joint positions from a YAM arm with teaching handle.

This agent interfaces with the i2rt MotorChainRobot to read joint positions and
gripper commands from a YAM leader arm equipped with a teaching handle.

The teaching handle has:
- A trigger that controls the follower gripper (encoder position)
- Top buttons for enable/disable and user-programmable functions (io_inputs)

Bilateral Control:
------------------
When bilateral_kp > 0, the agent implements position-position bilateral control:
    leader  ──pos──►  follower
    leader  ◄──pos──  follower

The follower's joint positions are read from observations and commanded back to
the leader motors as position targets. The motor's internal PD controller
generates a restoring torque proportional to: τ ∝ Kp × (q_follower − q_leader)

This provides haptic feedback to the operator, allowing them to feel forces and
collisions experienced by the follower arm.
"""

import importlib
import logging
import threading
from typing import Any, Dict, List, Optional

import numpy as np
import yaml as _yaml
from dm_env.specs import Array

from robots_realtime.agents.agent import Agent
from robots_realtime.robots.utils import interpolate_joints

logger = logging.getLogger(__name__)

NUM_ARM_JOINTS = 6


def _resolve(obj):
    """Recursively instantiate any dict containing a ``_target_`` key.

    Special handling for ``_callable_`` key which returns a function reference
    without calling it (used for callback parameters like get_same_bus_device_driver).
    """
    if isinstance(obj, dict):
        if "_callable_" in obj:
            # Return function reference without calling it
            obj = dict(obj)
            target: str = obj.pop("_callable_")
            module_path, func_name = target.rsplit(".", 1)
            mod = importlib.import_module(module_path)
            return getattr(mod, func_name)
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


class YamLeaderAgent(Agent):
    """Teleoperation agent for YAM leader arm with teaching handle.

    Reads the leader's 6 joint positions from the YAM arm and the gripper
    command from the teaching handle encoder (trigger position).

    The robot config should specify a MotorChainRobot with:
    - 6 DM motors for the arm (0x01-0x06)
    - get_same_bus_device_driver configured to read the passive encoder (0x50E)

    Args:
        robot_config: Path to the robot config YAML file
        robot_name: Key used in the returned action dict (must match follower robot)
        joint_signs: Per-joint sign multipliers (length 6). Use -1 to flip a joint.
        joint_offsets: Per-joint offsets in radians added after sign flip.
        include_gripper: If True, include the gripper value as a 7th element.
        gripper_open_pos: Encoder position corresponding to fully open gripper (default 0.0)
        gripper_close_pos: Encoder position corresponding to fully closed gripper (default ~1.0)
        enable_button_index: Which button (0 or 1) enables/disables synchronization.
            When not enabled, returns None for actions to prevent follower movement.
        bilateral_kp: Bilateral control stiffness factor (0.0 to 1.0).
            0.0 disables bilateral feedback (pass-through teleoperation).
            Higher values increase haptic feedback strength.
        warmup_steps: Number of control steps to skip bilateral feedback at startup,
            allowing the follower to converge to the leader's initial position.
    """

    def __init__(
        self,
        robot_config: str,
        robot_name: str = "yam_left",
        joint_signs: Optional[List[int]] = None,
        joint_offsets: Optional[List[float]] = None,
        include_gripper: bool = True,
        gripper_open_pos: float = 0.0,
        gripper_close_pos: float = 1.0,
        enable_button_index: int = 0,
        bilateral_kp: float = 0.0,
        warmup_steps: int = 5,
        start_enabled: bool = True,
        startup_joint_pos: Optional[List[float]] = None,
        startup_duration_s: float = 2.0,
    ) -> None:
        self.robot_name = robot_name
        self.joint_signs = np.array(joint_signs or [1] * NUM_ARM_JOINTS, dtype=np.float64)
        self.joint_offsets = np.array(joint_offsets or [0.0] * NUM_ARM_JOINTS, dtype=np.float64)
        self.include_gripper = include_gripper
        self.gripper_open_pos = gripper_open_pos
        self.gripper_close_pos = gripper_close_pos
        self.enable_button_index = enable_button_index
        self.bilateral_kp = bilateral_kp
        self._warmup_steps = warmup_steps
        self._step = 0
        self._bilateral_enabled = bilateral_kp > 0.0
        # Set while home() interpolates. act() runs concurrently on the node's
        # main thread; without this, bilateral feedback would keep writing
        # command_joint_pos at loop rate and overpower the homing motion.
        self._homing = False
        # True while home(hold=True) has left the arm in PD position-hold.
        self._holding = False
        self._home_abort = False
        # act() checks the two flags above and writes feedback under this lock, so
        # home() cannot start between the check and the write and then run on the
        # feedback gains.
        self._feedback_lock = threading.Lock()
        self._use_button = enable_button_index >= 0
        self._start_enabled = start_enabled
        self._encoder_failed = False  # Track if encoder setup failed

        # Instantiate the i2rt MotorChainRobot from YAML config
        # The YAML config includes get_same_bus_device_driver which sets up the encoder chain
        print(f"\n{'='*60}")
        print(f"[{robot_name}] YamLeaderAgent.__init__() starting")
        print(f"[{robot_name}] robot_config: {robot_config}")
        print(f"{'='*60}\n")
        self.robot = _instantiate_from_target_yaml(robot_config)
        print(f"[{robot_name}] Robot instantiated successfully")

        # Store original gains for bilateral control scaling. Captured before
        # the startup move below, because home() restores them and is called
        # from there as well as from the TUI's [h] key.
        if self._bilateral_enabled and hasattr(self.robot, '_kp') and hasattr(self.robot, '_kd'):
            self._original_kp = self.robot._kp.copy()
            self._original_kd = self.robot._kd.copy()
        else:
            self._original_kp = None
            self._original_kd = None

        # Same pose is reused by home() for the TUI's [h] key mid-session.
        self._startup_joint_pos = startup_joint_pos
        self._startup_duration_s = startup_duration_s
        if startup_joint_pos is not None:
            self.home()

        # Check if encoder chain was set up (it should be from YAML config)
        if hasattr(self.robot.motor_chain, 'same_bus_device_driver') and self.robot.motor_chain.same_bus_device_driver:
            print(f"[{robot_name}] Teaching handle encoder configured from YAML")
            logger.info(f"Teaching handle encoder configured for {robot_name}")
            self._encoder_failed = False
        else:
            print(f"[{robot_name}] WARNING: No encoder chain found - gripper control will not work")
            logger.warning(f"No encoder chain configured for {robot_name}")
            self._encoder_failed = True

        logger.info(f"YamLeaderAgent initialized for {robot_name} (bilateral_kp={bilateral_kp})")

        # Track enable state
        self._enabled = start_enabled
        self._last_button_state = 0

        if start_enabled:
            logger.info(f"YamLeaderAgent {robot_name}: Starting ENABLED")

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """Read leader arm and teaching handle, return follower command.

        If bilateral control is enabled, also reads the follower's position from
        observations and commands it back to the leader motors for haptic feedback.

        Returns:
            {robot_name: {"pos": np.ndarray}} - 6 arm joints in radians
            (+ 1 gripper value if include_gripper is True)

            Returns empty dict if not enabled by button press.
        """
        # Get joint positions from the robot
        robot_obs = self.robot.get_observations()
        joint_pos = robot_obs["joint_pos"][:NUM_ARM_JOINTS]  # Only arm joints, not gripper

        # Apply transformations
        joint_pos = self.joint_signs * joint_pos + self.joint_offsets

        # Get encoder state (teaching handle trigger and buttons)
        # The motor chain thread reads encoder states and caches them in same_bus_device_states
        encoder_states = self.robot.motor_chain.get_same_bus_device_states()

        if encoder_states and len(encoder_states) > 0:
            encoder = encoder_states[0]
            # encoder.position is the trigger position (0.0 = open, ~1.0 = closed)
            gripper_cmd = np.clip(encoder.position, self.gripper_open_pos, self.gripper_close_pos)
            if self._step % 100 == 0:  # Log every 100 steps to avoid spam
                print(f"[{self.robot_name}] encoder position: {encoder.position:.3f}, gripper_cmd: {gripper_cmd:.3f}")

            # Check button state for enable/disable toggle (if enabled)
            if self._use_button:
                button_state = encoder.io_inputs[self.enable_button_index] if len(encoder.io_inputs) > self.enable_button_index else 0

                # Detect button press (transition from 0 to 1)
                if button_state > 0.5 and self._last_button_state < 0.5:
                    self._enabled = not self._enabled
                    state_str = 'ENABLED' if self._enabled else 'DISABLED'
                    logger.info(f"YamLeaderAgent {self.robot_name}: {state_str}")

                self._last_button_state = button_state
        else:
            # No encoder data available, use default
            gripper_cmd = self.gripper_open_pos
            if self._step % 100 == 0:
                print(f"[{self.robot_name}] WARNING: No encoder data from teaching handle")

        # Bilateral control: apply follower position to leader motors.
        # Suppressed while homing, when home() owns the leader's command stream,
        # and while holding, which needs the full gains until release().
        if self._bilateral_enabled and self._enabled and self._step >= self._warmup_steps:
            follower_pos = self._extract_follower_pos(obs)
            if follower_pos is not None:
                with self._feedback_lock:
                    if not self._homing and not self._holding:
                        self._send_bilateral_feedback(follower_pos[:NUM_ARM_JOINTS])

        self._step += 1

        # If not enabled, return empty action (follower won't move)
        if not self._enabled:
            return {}

        # Build output action
        if self.include_gripper:
            # Encoder: 0.0=open, 1.0=closed (trigger position)
            # YAM gripper motor: expects normalized [0, 1] where 0=closed, 1=open
            # (JointMapper will convert to raw joint space based on gripper_limits)

            # Normalize encoder reading to [0, 1]
            encoder_normalized = (gripper_cmd - self.gripper_open_pos) / (self.gripper_close_pos - self.gripper_open_pos)

            # Invert: encoder 0 (open trigger) → gripper 1 (open), encoder 1 (closed trigger) → gripper 0 (closed)
            gripper_pos_normalized = 1.0 - encoder_normalized

            pos = np.concatenate([joint_pos, [gripper_pos_normalized]])
            if self._step % 100 == 0:  # Log every 100 steps to avoid spam
                print(f"[{self.robot_name}] encoder: {gripper_cmd:.3f}, encoder_norm: {encoder_normalized:.3f}, gripper_norm: {gripper_pos_normalized:.3f}")
        else:
            pos = joint_pos

        # Return simple format for single-arm agent (AgentNode will publish to {name}/joint_pos)
        return {"pos": pos.astype(np.float32)}

    def action_spec(self) -> Dict[str, Dict[str, Array]]:
        n = NUM_ARM_JOINTS + (1 if self.include_gripper else 0)
        return {self.robot_name: {"pos": Array(shape=(n,), dtype=np.float32)}}

    # ------------------------------------------------------------------ #
    # Bilateral control helpers
    # ------------------------------------------------------------------ #

    def _extract_follower_pos(self, obs: Dict[str, Any]) -> Optional[np.ndarray]:
        """Extract follower arm joint positions (radians) from observations."""
        robot_obs = obs.get(self.robot_name)
        if robot_obs is None:
            return None
        return robot_obs.get("joint_pos")

    def _send_bilateral_feedback(self, follower_pos_rad: np.ndarray) -> None:
        """Write follower positions to leader motors as position targets.

        The inverse coordinate transform is applied:
            leader_cmd = (follower_pos - offsets) * signs

        The motors are commanded with scaled kp gains to generate restoring
        torque proportional to: τ ∝ Kp × (q_follower − q_leader)
        """
        # Inverse transform: remove offsets, then apply signs
        leader_cmd_rad = (follower_pos_rad - self.joint_offsets) * self.joint_signs

        # Update kp/kd for bilateral control
        if self._original_kp is not None:
            scaled_kp = self._original_kp * self.bilateral_kp
            scaled_kd = np.zeros(NUM_ARM_JOINTS)  # No damping for position mode
            self.robot.update_kp_kd(kp=scaled_kp, kd=scaled_kd)

        # Command the leader to follow the follower position
        self.robot.command_joint_pos(leader_cmd_rad)

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def home(self, hold: bool = False) -> None:
        """Drive the leader to its startup pose.

        Called once from __init__ (hold=False) and again whenever the operator
        presses [h] in the TUI (hold=True). Safe to run alongside act(): the
        _homing flag stops bilateral feedback from writing to the leader for
        the duration, and MotorChainRobot guards its command/state with locks.

        Args:
            hold: keep the arm under PD position-hold at the pose instead of
                releasing to gravity-comp idle. Gravity comp cannot hold a
                teaching handle still — it is deliberately backdrivable, so the
                arm sags off the pose within seconds and the follower tracks it
                straight back out on resume. Holding makes [h] stick until
                release() is called (which AgentNode does on resume).
        """
        if self._startup_joint_pos is None:
            return
        print(f"[{self.robot_name}] Moving to startup pose over {self._startup_duration_s:.1f}s")
        with self._feedback_lock:
            self._homing = True
            # A hold left over from an earlier home() ends here. If this one
            # fails, the finally below must release the arm.
            self._holding = False
        try:
            # Bilateral scales _kp down (x bilateral_kp) and zeroes _kd, and
            # the move commands through those same gains — at 5% stiffness
            # the arm would sag instead of reaching the pose. Restore the
            # configured gains first; act() re-scales them when it resumes.
            if self._original_kp is not None:
                # .copy() — update_kp_kd assigns by reference, and an aliased
                # _original_kp would be corrupted by any in-place gain edit.
                self.robot.update_kp_kd(
                    kp=self._original_kp.copy(), kd=self._original_kd.copy()
                )
            if not interpolate_joints(
                self.robot,
                self._startup_joint_pos,
                self._startup_duration_s,
                should_stop=lambda: self._home_abort,
            ):
                print(f"[{self.robot_name}] Homing cut short by shutdown")
                return
            print(f"[{self.robot_name}] Startup pose reached")
            if hold:
                # The move already left the arm under full PD hold at the
                # pose — leave it there. release() drops it back to compliant
                # gravity comp when the operator resumes.
                self._holding = True
                print(f"[{self.robot_name}] Holding pose (released on resume)")
        finally:
            if not self._holding:
                # A leader teaching handle must stay backdrivable, and
                # the move leaves it under full PD position-hold (kp/kd
                # from config). Drop back to compliant gravity-comp idle.
                # In finally, not after the move: a move that fails partway
                # would otherwise strand the handle in stiff hold with no way
                # to grab it.
                self.robot.enter_gravity_comp_idle()
            self._homing = False

    def abort_home(self) -> None:
        """Make a running home() return and release the arm (shutdown only)."""
        self._home_abort = True

    def release(self) -> None:
        """Drop a held arm back to backdrivable gravity-comp idle.

        No-op unless home(hold=True) actually left the arm holding, so a plain
        [space] resume during normal teleop cannot stomp bilateral feedback.
        """
        if not self._holding:
            return
        # In this order, or feedback from act() could be wiped by the idle command.
        self.robot.enter_gravity_comp_idle()
        self._holding = False
        print(f"[{self.robot_name}] Released to gravity comp")

    def close(self) -> None:
        """Close the robot connection."""
        # Never shut down with the handle stiff — e.g. [h] then [q] without an
        # intervening resume.
        self.release()
        if hasattr(self.robot, 'close'):
            self.robot.close()
        logger.info(f"YamLeaderAgent {self.robot_name} closed")

    def reset(self) -> None:
        """Reset the agent state."""
        self._step = 0
