"""Fault injection without a robot, camera or policy server."""

import importlib.util
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from robots_realtime.agents.policy_learning.async_pi0_agent import AsyncDiffusionAgent
from robots_realtime.runtime.config import _load_yaml_tree
from robots_realtime.runtime.environment.robot_node import RobotNode
from robots_realtime.runtime.session import Session


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.arm = Mock(spec=["get_joint_pos", "get_observations", "command_joint_pos"])
        self.arm.get_joint_pos.return_value = np.zeros(2)
        self.arm.get_observations.return_value = {}
        self.node = RobotNode(
            robot=self.arm,
            cmd_topic="policy",
            ramp_duration_s=0,
            max_joint_speed=[1, 0],
            command_timeout_s=0.15,
            shutdown_joint_pos=[2, 2],
            shutdown_duration_s=0.1,
        )
        self.node._subscriber = Mock()
        self.node.publish = Mock()
        self.node.setup()

    def send(self, pos, age=0):
        self.node._subscriber.get_latest.return_value = {"ts": time.time() - age, "data": {"joint_pos": pos}}
        self.node.step()

    def test_watchdog_and_invalid_target_reseed(self):
        for pos, age in [([1, 1], 1), ([np.nan, 0], 0), ([np.inf, 0], 0), ([1], 0)]:
            self.send([1, 1])
            self.arm.command_joint_pos.reset_mock()
            self.send(pos, age)
            self.arm.command_joint_pos.assert_not_called()
            self.assertIsNone(self.node._limited_cmd)
            self.arm.get_joint_pos.return_value = np.array([0.3, 0.1])
            self.send([1, 1])
            np.testing.assert_allclose(self.arm.command_joint_pos.call_args.args[0], [0.3, 0.1])

    def test_bad_seed_never_reaches_driver(self):
        self.arm.get_joint_pos.return_value = np.array([np.nan, 0])
        self.send([1, 1])
        self.arm.command_joint_pos.assert_not_called()

    @patch("robots_realtime.robots.utils.time.sleep")
    def test_speed_cap_and_locked_axis_for_all_moves(self, sleep):
        self.node._startup_joint_pos = self.node._home_joint_pos = [2, 2]
        self.node._startup_duration_s = self.node._home_duration_s = 0.1
        for move in (self.node.setup, self.node.home, self.node.cleanup):
            self.arm.command_joint_pos.reset_mock()
            sleep.reset_mock()
            move()
            commands = np.array([c.args[0] for c in self.arm.command_joint_pos.call_args_list])
            dt = sleep.call_args.args[0]
            self.assertLessEqual(np.abs(np.diff(commands[:, 0])).max(), dt + 1e-12)
            np.testing.assert_allclose(commands[:, 1], 0)
            np.testing.assert_allclose(commands[-1], [2, 0])


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.arm = Mock()
        self.arm.get_robot_info.return_value = {"gripper_index": 6}
        self.arm.get_observations.return_value = {}
        self.arm.get_joint_pos.return_value = np.zeros(7)
        self.node = RobotNode(
            robot=self.arm,
            cmd_topic="policy",
            max_joint_speed=[np.deg2rad(17)] * 6 + [4.0],
            max_tracking_error_deg=8.5,
            ramp_duration_s=0,
            home_joint_pos=[1.0] * 7,
        )
        self.node.setup()
        self.band = np.deg2rad(8.5)

    def tick(self, t, stamp):
        self.node._subscriber.get_latest.return_value = {
            "ts": 100 + stamp, "data": {"joint_pos": np.ones(7) if stamp >= 2 else np.zeros(7)}
        }
        with patch("robots_realtime.runtime.environment.robot_node.time", wraps=time) as clock:
            clock.time.return_value = 100 + t
            clock.monotonic.return_value = t
            self.node.step()

    def start_watchdog_hold(self, ramp_duration=1.5):
        self.node._subscriber = Mock()
        self.node.publish = Mock()
        self.node._command_timeout_s = 0.15
        self.node._ramp_duration_s = ramp_duration
        for i in range(20):
            self.tick(i / 10, i / 10)
        self.tick(2, 2)
        for i in range(1, 30):
            self.tick(2 + i / 200, 2)
        held = self.arm.command_joint_pos.call_args.args[0]
        self.arm.command_joint_pos.reset_mock()
        for t in (2.155, 2.160, 2.165):
            self.tick(t, 2)
        self.arm.command_joint_pos.assert_not_called()
        return held

    def test_short_watchdog_hold_preserves_command_and_speed_budget(self):
        held = self.start_watchdog_hold()
        self.assertGreater(held[0], 0)
        self.tick(2.170, 2.170)
        np.testing.assert_allclose(self.arm.command_joint_pos.call_args.args[0], held)
        self.assertFalse(self.node._ramping)
        self.tick(2.175, 2.170)
        delta = self.arm.command_joint_pos.call_args.args[0] - held
        np.testing.assert_allclose(delta, np.array([np.deg2rad(17)] * 6 + [4]) / 200)

    def test_cvlab_rtc_gaps_and_late_recovery(self):
        path = Path(__file__).resolve().parents[1] / "configs/yam/yam_bimanual_molmoact2_policy_cvlab.yaml"
        arms = [n for n in _load_yaml_tree(path)["nodes"] if n["type"] == "RobotNode"]
        self.assertEqual({n["name"] for n in arms}, {"yam_left", "yam_right"})
        for arm in arms:
            for gap_ms in (200, 233, 237, 310):
                with self.subTest(arm=arm["name"], gap_ms=gap_ms):
                    kwargs = RobotNode.build_kwargs(arm)
                    self.assertEqual(kwargs["command_timeout_s"], 0.15)
                    self.assertEqual(kwargs["resume_gap_s"], 0.30)
                    kwargs.pop("startup_joint_pos", None)
                    self.node = RobotNode(robot=self.arm, **kwargs)
                    self.node.setup()
                    held = self.start_watchdog_hold()
                    for ms in range(170, gap_ms, 5):
                        self.tick(2 + ms / 1000, 2)
                    self.arm.command_joint_pos.assert_not_called()
                    stamp = 2 + gap_ms / 1000
                    self.tick(stamp + 0.004, stamp)
                    restart = gap_ms == 310
                    self.assertEqual(self.node._ramping, restart)
                    expected = np.zeros(7) if restart else held
                    np.testing.assert_allclose(self.arm.command_joint_pos.call_args.args[0], expected)

    def test_short_hold_freezes_active_ramp(self):
        held = self.start_watchdog_hold(ramp_duration=3)
        self.tick(2.170, 2.170)
        self.assertTrue(self.node._ramping)
        self.assertAlmostEqual(self.node._ramp_start_time, 0.025)
        np.testing.assert_allclose(self.arm.command_joint_pos.call_args.args[0], held)

    def test_short_hold_still_enforces_tracking_bound(self):
        held = self.start_watchdog_hold()
        self.arm.get_joint_pos.return_value = np.full(7, 0.5)
        self.tick(2.170, 2.170)
        cmd = self.arm.command_joint_pos.call_args.args[0]
        np.testing.assert_allclose(cmd[:6], 0.5 - self.band)
        self.assertEqual(cmd[6], held[6])

    def test_pause_during_short_hold_restarts_handoff(self):
        self.start_watchdog_hold()
        self.node.pause()
        self.node.resume()
        self.arm.get_joint_pos.return_value = np.full(7, 0.3)
        self.tick(2.170, 2.170)
        self.assertTrue(self.node._ramping)
        np.testing.assert_allclose(self.arm.command_joint_pos.call_args.args[0], 0.3)

    def test_late_delivery_after_hold_restarts_handoff(self):
        self.start_watchdog_hold()
        self.arm.get_joint_pos.return_value = np.full(7, 0.3)
        self.tick(2.210, 2.190)
        self.assertTrue(self.node._ramping)
        np.testing.assert_allclose(self.arm.command_joint_pos.call_args.args[0], 0.3)

    def test_blocked_arm_tracks_both_bounds_and_gripper_remains_free(self):
        target = np.array([1, -1] * 3 + [1])
        for i in range(201):
            cmd = self.node._limit_speed(target, i / 200)
            np.testing.assert_allclose(cmd[:6], target[:6] * min(i / 200 * np.deg2rad(17), self.band))
            self.assertAlmostEqual(cmd[6], min(4 * i / 200, 1))
        self.arm.get_joint_pos.return_value = cmd.copy()
        next_cmd = self.node._limit_speed(target, 1.005)
        np.testing.assert_allclose(next_cmd[:6] - cmd[:6], target[:6] * np.deg2rad(17) / 200)

    def test_invalid_feedback_during_tracking_stops_and_reseeds(self):
        self.node._subscriber = Mock()
        self.node.publish = Mock()
        self.node._subscriber.get_latest.return_value = {"ts": time.time(), "data": {"joint_pos": np.ones(7)}}
        self.node.step()
        self.arm.command_joint_pos.reset_mock()
        self.arm.get_joint_pos.return_value = np.full(7, np.nan)
        self.node.step()
        self.arm.command_joint_pos.assert_not_called()
        self.arm.get_joint_pos.return_value = np.full(7, 0.4)
        self.node.step()
        np.testing.assert_allclose(self.arm.command_joint_pos.call_args.args[0], 0.4)

    @patch("robots_realtime.robots.utils.time.sleep")
    def test_blocked_home_stays_bounded_and_reports_failure(self, sleep):
        with self.assertRaisesRegex(RuntimeError, "Tracking limit"):
            self.node.home()
        commands = np.array([c.args[0] for c in self.arm.command_joint_pos.call_args_list])
        self.assertAlmostEqual(commands[:, :6].max(), self.band)
        self.assertAlmostEqual(commands[-1, 6], 1.0)

    def test_invalid_tracking_limit(self):
        for value in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                RobotNode(max_tracking_error_deg=value)


class SessionTests(unittest.TestCase):
    @patch("robots_realtime.runtime.session.MessageBus")
    def test_pause_failure_blocks_home_and_can_retry(self, bus):
        session = Session(nodes=[])
        left, right = Mock(home_duration_estimate=1), Mock(home_duration_estimate=1)
        session._hosts = [left, right]
        right.pause.side_effect = TimeoutError()
        with self.assertLogs(level="ERROR"):
            session.home()
        self.assertFalse(session.is_paused or session.is_homing)
        left.home.assert_not_called()
        right.home.assert_not_called()
        right.pause.side_effect = None
        session.home()
        right.home.assert_called_once()
        session._home_until = 0
        right.check_home_finished.side_effect = RuntimeError("busy")
        session.resume()
        left.resume.assert_not_called()
        self.assertTrue(session.is_paused)


@unittest.skipUnless(importlib.util.find_spec("openpi_client"), "requires optional OpenPI client")
class PolicyTests(unittest.TestCase):
    @patch("openpi_client.websocket_client_policy.WebsocketClientPolicy")
    def test_disconnect_clears_plan_and_requires_pause(self, client):
        agent = AsyncDiffusionAgent(inference_mode="async_rtc", inference_timeout_s=1)
        self.addCleanup(agent.close)
        agent.last_actions = np.ones((20, 14))
        agent._on_infer_error(TimeoutError())
        self.assertIsNone(agent.last_actions)
        self.assertIsNone(agent.select_action())
        self.assertFalse(agent._reconnect())
        agent.set_paused(True)
        self.assertTrue(agent._reconnect())
        self.assertIsNone(agent.select_action())

    def test_unresponsive_server_times_out(self):
        from openpi_client.msgpack_numpy import packb  # noqa: PLC0415
        from websockets.sync.server import serve  # noqa: PLC0415

        release = threading.Event()

        def silent_server(ws):
            ws.send(packb({}))
            ws.recv()
            release.wait(3)

        with serve(silent_server, "127.0.0.1", 0) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                agent = AsyncDiffusionAgent(
                    ip="127.0.0.1",
                    port=server.socket.getsockname()[1],
                    inference_mode="async_rtc",
                    inference_timeout_s=0.1,
                )
                self.addCleanup(agent.close)
                agent._obs = {"state": [0] * 14}
                deadline = time.monotonic() + 2
                while not agent._server_lost and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(agent._server_lost)
                self.assertIsNone(agent.select_action())
            finally:
                release.set()
                server.shutdown()
