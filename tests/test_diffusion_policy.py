"""Regression tests for Diffusion Policy deployment plumbing (no hardware required)."""

import importlib.util
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from robots_realtime.agents.policy_learning.async_pi0_agent import AsyncDiffusionAgent
from robots_realtime.runtime.agent_node import AgentNode
from robots_realtime.runtime.config import _load_yaml_tree

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs/yam/yam_bimanual_diffusion_policy_cvlab.yaml"


def _load_serve_diffusion_module():
    spec = importlib.util.spec_from_file_location(
        "serve_diffusion_under_test", REPO_ROOT / "scripts/serve_diffusion.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_obs(step: int, h: int = 8, w: int = 12) -> dict:
    return {
        "left": {
            "joint_pos": np.full(6, float(step), dtype=np.float32),
            "gripper_pos": np.array([0.5], dtype=np.float32),
        },
        "right": {
            "joint_pos": np.full(6, float(step + 10), dtype=np.float32),
            "gripper_pos": np.array([0.9], dtype=np.float32),
        },
        "left_camera": {"images": {"rgb": np.full((h, w, 3), step, dtype=np.uint8)}},
        "right_camera": {"images": {"rgb": np.full((h, w, 3), step + 1, dtype=np.uint8)}},
        "top_camera": {"images": {"rgb": np.full((h, w, 3), step + 2, dtype=np.uint8)}},
    }


@unittest.skipUnless(importlib.util.find_spec("openpi_client"), "requires optional OpenPI client")
class ObsHistoryTests(unittest.TestCase):
    def _build_agent(self, **overrides):
        nodes = _load_yaml_tree(CONFIG_PATH)["nodes"]
        kwargs = dict(next(n["agent_kwargs"] for n in nodes if n["name"] == "diffusion_policy"))
        kwargs.update(overrides)
        with patch("openpi_client.websocket_client_policy.WebsocketClientPolicy"):
            agent = AsyncDiffusionAgent(**kwargs)
        agent.close()
        agent._stop.clear()
        agent._server_lost = False
        return agent

    def test_invalid_obs_history_steps_rejected(self):
        with self.assertRaises(ValueError):
            self._build_agent(obs_history_steps=0)

    def test_history_pads_first_frame_then_rolls_at_30hz(self):
        agent = self._build_agent(obs_history_steps=2)

        m0 = agent.obs_to_model_input(_make_obs(1))
        self.assertEqual(m0["state"].shape, (2, 14))
        self.assertEqual(m0["top_camera-images-rgb"].shape, (2, 3, 8, 12))
        np.testing.assert_array_equal(m0["state"][0], m0["state"][1])
        np.testing.assert_array_equal(m0["top_camera-images-rgb"][0], m0["top_camera-images-rgb"][1])
        # Viewer display snapshot stays single-frame HWC uint8.
        self.assertEqual(agent._last_display_images["top_camera"].shape, (8, 12, 3))

        m1 = agent.obs_to_model_input(_make_obs(2))
        self.assertEqual(m1["state"][0, 0], 1.0)
        self.assertEqual(m1["state"][1, 0], 2.0)
        self.assertEqual(int(m1["left_camera-images-rgb"][0, 0, 0, 0]), 1)
        self.assertEqual(int(m1["left_camera-images-rgb"][1, 0, 0, 0]), 2)

        m2 = agent.obs_to_model_input(_make_obs(3))
        self.assertEqual(m2["state"][0, 0], 2.0)
        self.assertEqual(m2["state"][1, 0], 3.0)

    def test_pause_and_reset_clear_obs_history(self):
        agent = self._build_agent(obs_history_steps=2)
        agent.obs_to_model_input(_make_obs(1))
        agent.obs_to_model_input(_make_obs(2))

        agent.set_paused(True)
        m_paused = agent.obs_to_model_input(_make_obs(9))
        self.assertEqual(m_paused["state"][0, 0], 9.0)
        self.assertEqual(m_paused["state"][1, 0], 9.0)

        agent.obs_to_model_input(_make_obs(10))
        agent.reset()
        m_reset = agent.obs_to_model_input(_make_obs(20))
        self.assertEqual(m_reset["state"][0, 0], 20.0)
        self.assertEqual(m_reset["state"][1, 0], 20.0)

    def test_single_step_history_keeps_unstacked_schema(self):
        agent = self._build_agent(obs_history_steps=1)
        m = agent.obs_to_model_input(_make_obs(5))
        self.assertEqual(m["state"].shape, (14,))
        self.assertEqual(m["top_camera-images-rgb"].shape, (3, 8, 12))

    def test_async_exhausted_buffer_stops_emitting_for_watchdog(self):
        """F15: exhausted async buffer must return None instead of repeating last_actions[-1]."""
        agent = self._build_agent(inference_mode="async")
        agent.last_actions = np.full((1, 14), 0.25, dtype=np.float32)

        first = agent.select_action()
        self.assertIsNotNone(first)
        np.testing.assert_allclose(first, 0.25)

        for _ in range(30):
            self.assertIsNone(agent.select_action())
        self.assertEqual(agent.act(_make_obs(1)), {})

    def test_reset_clears_obs_and_prevents_stale_reinference(self):
        """F17: reset() must clear _obs as well as _obs_history and prevent stale re-inference."""
        agent = self._build_agent(inference_mode="async", obs_history_steps=2)
        agent._obs = agent.obs_to_model_input(_make_obs(1))
        agent.last_actions = np.ones((10, 14), dtype=np.float32)
        agent._websocket_client_policy.infer = Mock(
            return_value={"actions": np.ones((10, 14), dtype=np.float32)}
        )

        agent.reset()
        self.assertIsNone(agent._obs)
        self.assertEqual(len(agent._obs_history), 0)
        self.assertIsNone(agent.last_actions)

        # Let the background loop spin briefly; it must NOT re-infer from pre-reset obs.
        worker = threading.Thread(target=agent._action_loop, daemon=True)
        worker.start()
        time.sleep(0.05)
        agent._stop.set()
        worker.join(timeout=1.0)
        agent._websocket_client_policy.infer.assert_not_called()
        self.assertIsNone(agent.last_actions)

    def test_reset_during_inflight_inference_discards_chunk(self):
        """F17 race: reset() while infer() is in flight must drop the returned chunk."""
        agent = self._build_agent(inference_mode="async", obs_history_steps=2)
        agent._obs = agent.obs_to_model_input(_make_obs(1))

        def slow_infer(_obs):
            agent.reset()
            agent._stop.set()
            return {"actions": np.ones((10, 14), dtype=np.float32)}

        agent._websocket_client_policy.infer = Mock(side_effect=slow_infer)
        agent._action_loop()
        self.assertIsNone(agent.last_actions)
        self.assertIsNone(agent._obs)


class AgentNodeFreshnessTests(unittest.TestCase):
    def test_invalid_obs_timeout_rejected(self):
        for bad in (0, -0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                AgentNode(agent=Mock(), name="policy", obs_timeout_s=bad)

    def test_frozen_camera_resets_agent_and_holds_commands(self):
        """F16: a single frozen camera topic must reset the agent and stop publishing commands."""
        agent = Mock()
        agent.act.return_value = {
            "left": {"pos": np.zeros(7, dtype=np.float32)},
            "right": {"pos": np.zeros(7, dtype=np.float32)},
        }
        node = AgentNode(
            agent=agent,
            name="diffusion_policy",
            state_topics={"left": "yam_left/joint_state", "right": "yam_right/joint_state"},
            image_topics={
                "top_camera": "camera_top/rgb",
                "left_camera": "camera_left/rgb",
                "right_camera": "camera_right/rgb",
            },
            loop_mode="fixed_rate",
            poll_freq=30,
            obs_timeout_s=0.5,
        )
        node._subscriber = Mock()
        node.publish = Mock()

        now = 1000.0
        envelopes = {
            "yam_left/joint_state": {"ts": now - 0.01, "data": {"joint_pos": np.zeros(6)}},
            "yam_right/joint_state": {"ts": now - 0.01, "data": {"joint_pos": np.zeros(6)}},
            "camera_top/rgb": {"ts": now - 0.02, "data": {"images": {"rgb": np.zeros((4, 4, 3), np.uint8)}}},
            "camera_left/rgb": {"ts": now - 0.02, "data": {"images": {"rgb": np.zeros((4, 4, 3), np.uint8)}}},
            "camera_right/rgb": {"ts": now - 0.02, "data": {"images": {"rgb": np.zeros((4, 4, 3), np.uint8)}}},
        }
        node._subscriber.get_latest.side_effect = lambda topic: envelopes.get(topic)

        with patch("robots_realtime.runtime.agent_node.time.time", return_value=now):
            node.step()
        agent.act.assert_called_once()
        self.assertEqual(node.publish.call_count, 2)

        # Freeze only camera_left/rgb (> 0.5s old); others remain fresh.
        agent.act.reset_mock()
        agent.reset.reset_mock()
        node.publish.reset_mock()
        envelopes["camera_left/rgb"]["ts"] = now - 0.65

        with patch("robots_realtime.runtime.agent_node.time.time", return_value=now):
            node.step()
            node.step()
        agent.reset.assert_called_once()
        agent.act.assert_not_called()
        node.publish.assert_not_called()

        # Once camera_left recovers, act() and publish() resume.
        envelopes["camera_left/rgb"]["ts"] = now - 0.01
        with patch("robots_realtime.runtime.agent_node.time.time", return_value=now):
            node.step()
        agent.act.assert_called_once()
        self.assertEqual(node.publish.call_count, 2)


class DiffusionConfigAndServerHelperTests(unittest.TestCase):
    def test_cvlab_diffusion_config_matches_training_and_safety_settings(self):
        cfg = _load_yaml_tree(CONFIG_PATH)
        self.assertTrue(cfg["session"]["start_paused"])
        self.assertTrue(cfg["session"]["record_on_unpause"])

        by_name = {n["name"]: n for n in cfg["nodes"]}
        agent = by_name["diffusion_policy"]
        self.assertEqual(agent["poll_freq"], 30)
        self.assertEqual(agent["obs_timeout_s"], 0.5)
        built = AgentNode.build_kwargs(agent)
        self.assertEqual(built["obs_timeout_s"], 0.5)
        built_node = AgentNode(**built)
        self.assertEqual(built_node._obs_timeout_s, 0.5)
        self.assertEqual(agent["agent_kwargs"]["action_horizon"], 63)
        self.assertEqual(agent["agent_kwargs"]["obs_history_steps"], 2)
        self.assertEqual(agent["agent_kwargs"]["image_preprocess"], "none")
        self.assertEqual(agent["agent_kwargs"]["inference_mode"], "async")

        for cam_name in ("camera_top", "camera_left", "camera_right"):
            cam = by_name[cam_name]
            self.assertEqual(cam["publish_resize"], [480, 854])
            self.assertEqual(cam["publish_resize_mode"], "crop_to_aspect")
            self.assertEqual(cam["fps"], 30)

        for arm_name, topic in (("yam_left", "diffusion_policy/left_pos"), ("yam_right", "diffusion_policy/right_pos")):
            arm = by_name[arm_name]
            self.assertEqual(arm["cmd_topic"], topic)
            self.assertEqual(arm["command_timeout_s"], 0.15)
            self.assertEqual(arm["resume_gap_s"], 0.30)
            self.assertEqual(arm["max_tracking_error_deg"], 8.5)
            self.assertEqual(len(arm["max_joint_speed"]), 7)

        viz = by_name["viz"]
        self.assertEqual(viz["chunk_topic"], "diffusion_policy/chunk")

    def test_serve_diffusion_helpers(self):
        mod = _load_serve_diffusion_module()
        self.assertEqual(
            mod.default_policy_name("/tmp/runs/r1_per1/checkpoints/050000/pretrained_model_ema"),
            "r1_per1_050000_ema",
        )
        self.assertEqual(
            mod.default_policy_name("/tmp/runs/r1_per3/checkpoints/050000/pretrained_model"),
            "r1_per3_050000",
        )
        matched = mod.DiffusionServerPolicy._match_cameras(
            [
                "observation.images.top",
                "observation.images.wrist_left",
                "observation.images.wrist_right",
            ]
        )
        self.assertEqual(
            matched,
            {
                "top_camera-images-rgb": "observation.images.top",
                "left_camera-images-rgb": "observation.images.wrist_left",
                "right_camera-images-rgb": "observation.images.wrist_right",
            },
        )
        with self.assertRaises(ValueError):
            mod.DiffusionServerPolicy._match_cameras(["observation.images.cam0"])

        payload = {
            "state": np.arange(28, dtype=np.float32).reshape(2, 14),
            "top_camera-images-rgb": np.zeros((2, 3, 4, 6), dtype=np.uint8),
        }
        roundtrip = mod.unpackb(mod.packb(payload))
        np.testing.assert_array_equal(roundtrip["state"], payload["state"])
        np.testing.assert_array_equal(roundtrip["top_camera-images-rgb"], payload["top_camera-images-rgb"])
