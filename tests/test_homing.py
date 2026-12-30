"""[h] homing: the leader's hold, shutdown in the middle of a move, and the session's key gate.

Run without any hardware:  .venv/bin/python -m unittest discover -s tests -v
"""

import logging
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

from robots_realtime.agents.teleoperation import yam_leader_agent
from robots_realtime.runtime import tui
from robots_realtime.runtime.agent_node import AgentNode
from robots_realtime.runtime.environment.robot_node import RobotNode
from robots_realtime.runtime.session import Session

KP, KD = np.full(6, 80.0), np.full(6, 5.0)


class FakeArm:
    """The parts of i2rt's MotorChainRobot that homing uses.  Logs every command."""

    def __init__(self, n: int = 6) -> None:
        self.pos = np.full(n, 0.5)
        self._kp, self._kd = KP.copy(), KD.copy()
        self.stiff = False  # under PD control, as opposed to gravity-comp idle
        self.log: list[tuple[str, float, float]] = []  # (thread, time, first joint)
        self.after_close = 0
        self.closed = False
        self.fail_at: int | None = None
        encoder = types.SimpleNamespace(position=0.0, io_inputs=[0, 0])
        self.motor_chain = types.SimpleNamespace(
            same_bus_device_driver=object(), get_same_bus_device_states=lambda: [encoder]
        )

    def get_joint_pos(self) -> np.ndarray:
        return self.pos.copy()

    def get_observations(self) -> dict:
        return {"joint_pos": self.pos.copy()}

    def command_joint_pos(self, pos: np.ndarray) -> None:
        if self.fail_at is not None and len(self.log) >= self.fail_at:
            raise RuntimeError("simulated CAN fault")
        self.after_close += self.closed
        self.log.append((threading.current_thread().name, time.monotonic(), float(pos[0])))
        self.pos, self.stiff = np.array(pos, dtype=np.float64), True

    def move_joints(self, target: np.ndarray, time_interval_s: float = 2.0) -> None:
        start = self.pos.copy()
        for i in range(51):
            self.command_joint_pos(start + (target - start) * i / 50)
            time.sleep(time_interval_s / 50)

    def update_kp_kd(self, kp: np.ndarray, kd: np.ndarray) -> None:
        self._kp, self._kd = kp, kd

    def enter_gravity_comp_idle(self) -> None:
        self.stiff = False

    def close(self) -> None:
        self.closed = True


def make_leader(duration: float = 0.05, **kwargs) -> tuple[yam_leader_agent.YamLeaderAgent, FakeArm]:
    arm = FakeArm()
    with mock.patch.object(yam_leader_agent, "_instantiate_from_target_yaml", lambda _: arm):
        agent = yam_leader_agent.YamLeaderAgent(
            "unused.yaml", startup_joint_pos=[0.0] * 6, startup_duration_s=duration, warmup_steps=0, **kwargs
        )
    arm.pos[:] = 0.5
    arm.log.clear()
    return agent, arm


OBS = {"yam_left": {"joint_pos": np.full(6, 0.3)}}


class LeaderHold(unittest.TestCase):
    def test_startup_leaves_the_handle_free(self) -> None:
        self.assertFalse(make_leader()[1].stiff)

    def test_hold_survives_bilateral_feedback(self) -> None:
        agent, arm = make_leader(bilateral_kp=0.05)
        agent.act(OBS)
        np.testing.assert_allclose(arm._kp, KP * 0.05)  # feedback is on
        agent.home(hold=True)
        for _ in range(20):
            agent.act(OBS)
        np.testing.assert_allclose(arm._kp, KP)
        np.testing.assert_allclose(arm._kd, KD)
        np.testing.assert_allclose(arm.pos, 0.0)
        self.assertTrue(arm.stiff)

    def test_feedback_returns_after_release(self) -> None:
        agent, arm = make_leader(bilateral_kp=0.05)
        agent.home(hold=True)
        agent.release()
        self.assertFalse(arm.stiff)
        agent.act(OBS)
        np.testing.assert_allclose(arm._kp, KP * 0.05)
        np.testing.assert_allclose(arm.pos, 0.3)

    def test_failed_second_home_releases_the_arm(self) -> None:
        agent, arm = make_leader()
        agent.home(hold=True)
        self.assertTrue(arm.stiff)
        arm.fail_at = len(arm.log) + 10
        with self.assertRaises(RuntimeError):
            agent.home(hold=True)
        self.assertFalse(arm.stiff)
        self.assertFalse(agent._holding or agent._homing)

    def test_homing_never_runs_on_feedback_gains(self) -> None:
        """act() at 200 Hz or faster, against home() starting at any moment."""
        agent, arm = make_leader(duration=0.01, bilateral_kp=0.05)
        soft = []
        command = arm.command_joint_pos

        def watch(pos: np.ndarray) -> None:
            if threading.current_thread().name == "Home" and not np.allclose(arm._kp, KP):
                soft.append(arm._kp[0])
            command(pos)

        arm.command_joint_pos = watch
        done = threading.Event()

        def act() -> None:
            while not done.is_set():
                agent.act(OBS)

        actor = threading.Thread(target=act)
        actor.start()
        for _ in range(60):
            home = threading.Thread(target=agent.home, args=(True,), name="Home")
            home.start()
            home.join()
            agent.release()
        done.set()
        actor.join()
        self.assertEqual(soft, [])


class ShutdownWhileHoming(unittest.TestCase):
    """Node.run() is left with a KeyboardInterrupt (Ctrl-C) or stop() while home() moves."""

    def setUp(self) -> None:
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        for name in ("Publisher", "Subscriber"):
            patch = mock.patch(f"robots_realtime.runtime.node.{name}")
            patch.start()
            self.addCleanup(patch.stop)

    def run_node(self, node, home_after: float, stop_after: float, ctrl_c: bool) -> float:
        """Returns how long the node took to finish once told to."""
        step, t0 = node.step, time.monotonic()
        state = {}

        def scripted() -> None:
            t = time.monotonic() - t0
            if t > home_after and "home" not in state:
                state["home"] = t
                node.pause()
                if hasattr(node, "start_home"):
                    node.start_home()
                else:  # the previous _host_worker
                    threading.Thread(target=node.home, name="Home", daemon=True).start()
            if t > home_after + stop_after:
                state["stop"] = time.monotonic()
                if ctrl_c:
                    raise KeyboardInterrupt
                node.stop()
            step()

        node.step = scripted
        try:
            node.run()
        except KeyboardInterrupt:
            pass
        took = time.monotonic() - state["stop"]
        time.sleep(0.3)  # a leaked Home thread would still be commanding
        return took

    def assert_one_driver_at_a_time(self, arm: FakeArm) -> None:
        threads = [name for name, _, _ in arm.log]
        last_home = max((i for i, n in enumerate(threads) if n == "Home"), default=-1)
        self.assertNotIn("MainThread", threads[threads.index("Home"):last_home + 1])
        steps = np.abs(np.diff([p for _, _, p in arm.log]))
        self.assertLess(steps.max(), 0.05, "the arm was sent back and forth")
        self.assertEqual(arm.after_close, 0)

    def test_follower_parks_alone(self) -> None:
        for ctrl_c in (True, False):
            with self.subTest(ctrl_c=ctrl_c):
                arm = FakeArm(7)
                node = RobotNode(name="yam_left", robot=arm, home_joint_pos=[1.0] * 7, home_duration_s=1.5,
                                 shutdown_joint_pos=[0.0] * 7, shutdown_duration_s=0.5)
                node.subscriber_driven, node.poll_freq = False, 200
                took = self.run_node(node, 0.05, 0.5, ctrl_c)
                self.assert_one_driver_at_a_time(arm)
                np.testing.assert_allclose(arm.pos, 0.0)
                self.assertLess(took, 1.0)

    def _leader_node(self, duration: float) -> tuple[AgentNode, FakeArm]:
        agent, arm = make_leader(duration=0.02)
        agent._startup_duration_s = duration
        return AgentNode(agent=agent, name="leader", loop_mode="fixed_rate", poll_freq=200), arm

    def test_leader_comes_down_before_the_torque_is_cut(self) -> None:
        for ctrl_c in (True, False):
            with self.subTest(ctrl_c=ctrl_c):
                node, arm = self._leader_node(1.0)
                self.run_node(node, 0.05, 0.3, ctrl_c)
                self.assertTrue(arm.closed)
                self.assertEqual(arm.after_close, 0)
                np.testing.assert_allclose(arm.pos, 0.0)

    def test_leader_with_a_long_move_still_exits_in_time(self) -> None:
        node, arm = self._leader_node(30.0)
        took = self.run_node(node, 0.05, 0.2, True)
        self.assertTrue(arm.closed)
        self.assertEqual(arm.after_close, 0)
        self.assertLess(took, node.stop_timeout)

    def test_home_is_ignored_outside_the_loop(self) -> None:
        arm = FakeArm(7)
        node = RobotNode(name="yam_left", robot=arm, home_joint_pos=[0.0] * 7, home_duration_s=0.05)
        node.start_home()  # setup() has not finished
        self.assertIsNone(node._home_thread)
        node._accepts_home = True
        node._end_home()
        node.start_home()
        node.home()  # a thread that was just about to start
        self.assertEqual(arm.log, [])


class FakeHost:
    manages_own_writer = False
    stop_timeout = 3.0
    home_duration_estimate = 0.4

    def __init__(self, reply_s: float = 0.0) -> None:
        self.node_name, self.reply_s = "arm", reply_s
        self.calls: list[str] = []
        self.home_ends = 0.0

    def __getattr__(self, name: str):
        def call(*args, **kwargs) -> None:
            self.calls.append(name)
            time.sleep(self.reply_s)
            if name == "home":
                self.home_ends = time.monotonic() + self.home_duration_estimate
        return call


class SessionHome(unittest.TestCase):
    def setUp(self) -> None:
        import tempfile  # noqa: PLC0415

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch("robots_realtime.runtime.session.MessageBus"):
            self.session = Session(nodes=[], save_root=tmp.name)
        self.host = FakeHost()
        self.session._hosts = [self.host]

    def line(self) -> str:
        return tui._recording_line(self.session).plain

    def test_keys_stay_gated_until_the_last_arm_is_done(self) -> None:
        self.session._hosts = [FakeHost(0.5), FakeHost(0.5)]
        self.session.home()
        self.assertGreaterEqual(self.session._home_until, max(h.home_ends for h in self.session._hosts))
        self.assertTrue(self.session.is_homing)

    def test_home_is_refused_while_recording(self) -> None:
        self.session.start_episode()
        self.session.home()
        self.assertNotIn("home", self.host.calls)
        self.assertFalse(self.session.is_paused or self.session.is_homing)
        self.assertIn("[r] to save or [d] to discard", self.session.notice)
        self.session.toggle_recording()
        self.session.home()
        self.assertIn("home", self.host.calls)

    def test_recording_cannot_be_started_while_homing(self) -> None:
        self.session.home()
        self.session.toggle_recording()
        self.assertFalse(self.session.is_recording)
        self.assertIn("[r] ignored", self.session.notice)

    def test_banners_keep_showing_the_recording(self) -> None:
        self.assertNotIn("REC", self.line())
        self.session.start_episode()
        self.assertIn("● REC 00:0", self.line())
        self.session.pause()
        self.assertRegex(self.line(), r"● REC 00:0\d .*PAUSED")
        self.session._home_until = time.monotonic() + 5  # e.g. started by the record topic
        self.assertRegex(self.line(), r"● REC 00:0\d .*HOMING")

    def test_keys(self) -> None:
        """r, h (refused), r, h, r (refused), q (queued until homing is done)."""
        keys, notices = iter("rhrhrq"), []

        def read(_: int) -> str:
            notices.append(self.session.notice[:11])
            return next(keys)

        with mock.patch.object(tui, "_stdin_ready", lambda: time.sleep(0.01) or len(notices) < 6), mock.patch.object(
            tui.sys, "stdin", types.SimpleNamespace(read=read)
        ):
            tui._read_keys(self.session, threading.Event())
        self.assertEqual(notices, ["", "", "[h] ignored", "", "", "[r] ignored"])
        self.assertEqual(self.host.calls, ["start_recording", "stop_recording", "pause", "home"])
        self.assertFalse(self.session.is_homing)

    def test_failed_start_stops_the_nodes_that_did_start(self) -> None:
        bad = FakeHost()
        bad.send_start = mock.Mock(side_effect=RuntimeError("no reply"))
        self.session._hosts.append(bad)
        with self.assertRaises(RuntimeError):
            self.session.start()
        self.assertEqual(self.host.calls, ["start", "send_start", "stop"])
        self.assertIn("stop", bad.calls)


if __name__ == "__main__":
    unittest.main()
