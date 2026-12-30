"""RTC scheduling and queue regression tests without a policy server or robot."""

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import yaml

from robots_realtime.agents.policy_learning.async_pi0_agent import AsyncDiffusionAgent


def chunk(length: int, offset: int = 0) -> np.ndarray:
    return np.repeat(np.arange(offset, offset + length, dtype=np.float32)[:, None], 14, axis=1)


@unittest.skipUnless(importlib.util.find_spec("openpi_client"), "requires optional OpenPI client")
class RTCQueueTests(unittest.TestCase):
    def setUp(self):
        config = Path(__file__).resolve().parents[1] / "configs/yam/yam_bimanual_molmoact2_policy_cvlab.yaml"
        nodes = yaml.safe_load(config.read_text())["nodes"]
        kwargs = next(n["agent_kwargs"] for n in nodes if n["name"] == "molmoact2_policy")
        with patch("openpi_client.websocket_client_policy.WebsocketClientPolicy") as client:
            self.agent = AsyncDiffusionAgent(**kwargs)
            self.client = client.return_value
        # No observation has been sent. Stop the worker and drive it synchronously.
        self.agent.close()
        self.agent._stop.clear()
        self.agent._server_lost = False

    def test_last_action_committed_once_then_no_stale_command(self):
        a = self.agent
        a.last_actions = chunk(15)
        with patch("builtins.print") as log:
            for i in range(15):
                np.testing.assert_array_equal(a.select_action(), np.full(14, i))
            log.assert_not_called()
            self.assertEqual(a.action_counter, 15)
            self.assertIsNone(a._snapshot_chunk())
            self.assertIsNone(a.select_action())
            self.assertIsNone(a.select_action())
            log.assert_called_once()
        self.assertEqual(a.action_counter, 15)
        a._merge_chunk(chunk(30, 100), 0, 0.57)
        self.assertEqual(a.select_action()[0], 115)
        self.assertEqual(a._empty_polls, 0)

    def test_trim_limited_by_elapsed_ticks_and_replaces_old_tail(self):
        a = self.agent
        a.last_actions = chunk(30)
        a.action_counter = 21
        a._merge_chunk(chunk(30, 100), 10, 0.299)
        self.assertEqual(a.action_counter, 0)
        np.testing.assert_array_equal(a.last_actions, chunk(21, 109))

    def test_short_continuation_and_expired_plan(self):
        a = self.agent
        a.last_actions = chunk(15)
        a.action_counter = 15
        a._merge_chunk(chunk(16, 100), 0, 0.55)
        self.assertEqual(a.select_action()[0], 115)
        a._merge_chunk(chunk(1, 200), 0, 0.1)
        self.assertIsNone(a.select_action())

    def test_guidance_excludes_padding_and_consumed_actions(self):
        a = self.agent
        a._obs = {"state": np.zeros(14)}
        a._rtc_trigger_remaining = 30

        def infer(obs):
            a._stop.set()
            return {"actions": chunk(30, 100)}

        self.client.infer = Mock(side_effect=infer)
        for consumed, horizon in [(4, 20), (15, 15), (30, 0)]:
            a._stop.clear()
            a.last_actions = chunk(30)
            a.action_counter = consumed
            a._action_loop()
            obs = self.client.infer.call_args.args[0]
            self.assertEqual(obs.get("execution_horizon", 0), horizon)
            if horizon:
                self.assertEqual(obs["action_prefix"].shape, (30, 14))
                self.assertEqual(obs["action_prefix"][0, 0], consumed)
            else:
                self.assertNotIn("action_prefix", obs)

    def test_pause_drops_inflight_result(self):
        a = self.agent
        a._obs = {"state": np.zeros(14)}
        a.last_actions = chunk(15)

        def infer(obs):
            a.set_paused(True)
            a._stop.set()
            return {"actions": chunk(30)}

        self.client.infer = Mock(side_effect=infer)
        a._action_loop()
        self.assertIsNone(a.last_actions)
        self.assertEqual(a.action_counter, 0)
