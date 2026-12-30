"""Fault injection without a robot, camera or policy server."""

import importlib.util
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from robots_realtime.agents.policy_learning.async_pi0_agent import AsyncDiffusionAgent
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
