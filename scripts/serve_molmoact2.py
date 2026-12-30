"""Serve a MolmoAct2 bimanual-YAM checkpoint over the OpenPI websocket protocol.

rr-session's AsyncDiffusionAgent already speaks this protocol, so MolmoAct2 plugs into the
same node graph as an OpenPI policy (configs/yam/yam_bimanual_molmoact2_policy_cvlab.yaml).

Run it with the Python of a LeRobot (>= 0.5, `molmoact2` extra) environment, NOT this repo's
venv, whose LeRobot is too old to know MolmoAct2:

    <lerobot>/.venv/bin/python scripts/serve_molmoact2.py                      # released base model
    <lerobot>/.venv/bin/python scripts/serve_molmoact2.py --checkpoint <dir>   # LeRobot fine-tune

`--checkpoint` takes either a released HF checkpoint (allenai/MolmoAct2-BimanualYAM) or a
checkpoint saved by `lerobot-train` (a `pretrained_model` directory).

Request  : state (14,) = [left joints 6, left gripper, right joints 6, right gripper], in rad and
           gripper 0 (closed) - 1 (open); {top,left,right}_camera-images-rgb as CHW or HWC uint8
           RGB with the full camera field of view; prompt.
           Real-Time Chunking (docs/rtc.md, inference_mode: async_rtc) adds action_prefix,
           inference_delay, execution_horizon and max_guidance_weight.
Response : actions (30, 14), absolute joint targets at 30 Hz, same layout and units as the state.

The port opens only after the model is loaded and warmed up, so "8012 is listening" means ready.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import msgpack
import numpy as np

logger = logging.getLogger("serve_molmoact2")

STATE_DIM = 14
GRIPPER_DIMS = (6, 13)
# Request key per camera, and the word that identifies the camera in the checkpoint's image keys
# (observation.images.left, observation.images.wrist_left, ...).
CAMERAS = {
    "top": "top_camera-images-rgb",
    "left": "left_camera-images-rgb",
    "right": "right_camera-images-rgb",
}
# The checkpoint's own name for what this server returns. The base model family also has tags with
# "delta end-effector pose"; sent to the arms as joint angles, those would be garbage.
CONTROL_MODE = "absolute joint pose"


# ── msgpack + numpy, wire-compatible with openpi_client.msgpack_numpy ─────────────────────────


def _pack_array(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj: dict) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def packb(obj: Any) -> bytes:
    return msgpack.packb(obj, default=_pack_array)


def unpackb(data: bytes) -> Any:
    return msgpack.unpackb(data, object_hook=_unpack_array)


# ── Policy ────────────────────────────────────────────────────────────────────────────────────


class MolmoAct2:
    def __init__(self, checkpoint: str, norm_tag: str, num_steps: int | None) -> None:
        # Imported here so that --hf-cache is in the environment before huggingface_hub reads it.
        import torch  # noqa: PLC0415
        from huggingface_hub import snapshot_download  # noqa: PLC0415
        from lerobot.configs.policies import PreTrainedConfig  # noqa: PLC0415
        from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: PLC0415
        from lerobot.policies.factory import make_pre_post_processors  # noqa: PLC0415
        from lerobot.policies.molmoact2.configuration_molmoact2 import MolmoAct2Config  # noqa: PLC0415
        from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy  # noqa: PLC0415
        from lerobot.policies.rtc.configuration_rtc import RTCConfig  # noqa: PLC0415
        from lerobot.processor import NormalizerProcessorStep  # noqa: PLC0415

        self._torch = torch
        self._num_steps = num_steps
        # LeRobot ships its own copy of the model code, so the repo's *.py files are not needed.
        path = checkpoint if Path(checkpoint).is_dir() else snapshot_download(checkpoint, ignore_patterns=["*.py"])

        # float32 needs ~24-26 GB, more than an RTX 3090 has. LeRobot's bfloat16 mode keeps the
        # action expert in float32 and only stores the VLM in bfloat16.
        if (Path(path) / "policy_preprocessor.json").exists():
            config = PreTrainedConfig.from_pretrained(path)
            if config.type != "molmoact2":
                raise ValueError(f"{checkpoint} is a {config.type!r} policy, not molmoact2")
            config.device = "cuda"
            config.dtype = torch.bfloat16
            config.gradient_checkpointing = False
            self.policy = MolmoAct2Policy.from_pretrained(path, config=config)
            self._pre, self._post = make_pre_post_processors(
                config, path, preprocessor_overrides={"device_processor": {"device": "cuda"}}
            )
        else:
            image_keys = [f"observation.images.{camera}" for camera in CAMERAS]
            features = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 360, 640)) for k in image_keys}
            features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,))
            config = MolmoAct2Config(
                device="cuda",
                dtype=torch.bfloat16,
                checkpoint_path=path,
                norm_tag=norm_tag,
                train_mode_vlm="fft",  # i.e. do not add (untrained) LoRA adapters
                image_keys=image_keys,
                input_features=features,
                output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(STATE_DIM,))},
            )
            self.policy = MolmoAct2Policy(config)
            self._pre, self._post = make_pre_post_processors(config)
        self.policy.to("cuda").eval()
        # Switched on per request, when the client sends the unexecuted tail of its last chunk. This
        # replaces an rtc_config saved in the checkpoint, as LeRobot's own rollout does: it only holds
        # inference settings, and the client sends the ones that matter.
        self.policy.config.rtc_config = RTCConfig(enabled=False)
        self.policy.init_rtc_processor()
        self._normalizer = next(s for s in self._pre.steps if isinstance(s, NormalizerProcessorStep))

        pack_step = next(s for s in self._pre.steps if hasattr(s, "setup_type"))
        self._image_keys = self._match_cameras(list(pack_step.image_keys))
        self.horizon = int(config.n_action_steps)
        logger.info("Cameras -> model inputs, in model order: %s", self._image_keys)
        logger.info("setup_type=%r control_mode=%r", pack_step.setup_type, pack_step.control_mode)
        if " ".join(pack_step.control_mode.lower().split()) != CONTROL_MODE:
            raise ValueError(
                f"{checkpoint} was trained with control_mode={pack_step.control_mode!r}, but this server and the "
                f"arms only handle {CONTROL_MODE!r}"
            )

    @staticmethod
    def _match_cameras(image_keys: list[str]) -> dict[str, str]:
        """Map each request key to the checkpoint's image key; refuse to guess."""
        matched = {}
        for key in image_keys:
            hits = [camera for camera in CAMERAS if camera in key.rsplit(".", 1)[-1]]
            if len(hits) != 1:
                raise ValueError(f"Cannot tell which of {list(CAMERAS)} the model input {key!r} is")
            matched[CAMERAS[hits[0]]] = key
        if len(matched) != len(image_keys):
            raise ValueError(f"Two model inputs map to the same camera: {image_keys}")
        return matched

    def infer(self, obs: dict[str, Any]) -> np.ndarray:
        """Return (horizon, 14) absolute joint targets."""
        torch = self._torch
        state = np.array(obs["state"], dtype=np.float32).reshape(-1)
        if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
            raise ValueError(f"state must be {STATE_DIM} finite values, got {state}")
        # A fully open gripper can read slightly above 1, which the processor rejects.
        state[list(GRIPPER_DIMS)] = state[list(GRIPPER_DIMS)].clip(0.0, 1.0)
        prompt = str(obs.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("The request has no prompt; set agent_kwargs.prompt in the session config")

        batch: dict[str, Any] = {"observation.state": torch.from_numpy(state), "task": prompt}
        for request_key, model_key in self._image_keys.items():
            image = np.array(obs[request_key])
            if image.dtype != np.uint8 or image.ndim != 3:
                raise ValueError(f"{request_key} must be a uint8 image, got {image.dtype} {image.shape}")
            if image.shape[-1] == 3:
                image = image.transpose(2, 0, 1).copy()
            elif image.shape[0] != 3:
                raise ValueError(f"{request_key} must be RGB, CHW or HWC, got shape {image.shape}")
            batch[model_key] = torch.from_numpy(image)

        rtc_kwargs = self._rtc_kwargs(obs)
        with torch.no_grad():  # not inference_mode: RTC guidance differentiates through the denoiser
            chunk = self.policy.predict_action_chunk(self._pre(batch), num_steps=self._num_steps, **rtc_kwargs)
            actions = self._post(chunk)
        actions = actions.squeeze(0).to(torch.float32).cpu().numpy()
        if actions.shape != (self.horizon, STATE_DIM) or not np.isfinite(actions).all():
            raise RuntimeError(f"Model returned an unusable chunk (shape {actions.shape})")
        return actions

    def _rtc_kwargs(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Turn the client's RTC fields into LeRobot's; the prefix goes back to normalized units."""
        rtc = self.policy.config.rtc_config
        rtc.enabled = obs.get("action_prefix") is not None
        if not rtc.enabled:
            return {}
        prefix = np.array(obs["action_prefix"], dtype=np.float32)
        if prefix.ndim != 2 or prefix.shape[1] != STATE_DIM or not np.isfinite(prefix).all():
            raise ValueError(f"action_prefix must be (T, {STATE_DIM}) finite values, got {prefix.shape}")
        prefix[:, list(GRIPPER_DIMS)] = prefix[:, list(GRIPPER_DIMS)].clip(0.0, 1.0)
        weight = float(obs.get("max_guidance_weight", 10.0))
        if not (np.isfinite(weight) and weight > 0):
            raise ValueError(f"max_guidance_weight must be positive, got {weight}")
        rtc.max_guidance_weight = weight
        # The clamp does not cut anything off a chunk this server produced: whatever the normalization
        # mode, LeRobot clamps the model output to [-1, 1] before it converts it to joint angles.
        return {
            "prev_chunk_left_over": self._normalizer._normalize_action(
                self._torch.from_numpy(prefix).to("cuda"), inverse=False
            ).clamp(-1.0, 1.0),
            "inference_delay": int(obs.get("inference_delay", 0)),
            "execution_horizon": int(obs.get("execution_horizon", len(prefix))),
        }

    def warm_up(self, runs: int = 4) -> None:
        """Compile both code paths with the image size and state the session will send."""
        obs: dict[str, Any] = {key: np.zeros((3, 360, 640), np.uint8) for key in self._image_keys}
        obs |= {"state": np.zeros(STATE_DIM, np.float32), "prompt": "warm up"}
        # The RTC numbers are what the session sends once it runs: ~0.4 s latency, 20 actions left.
        rtc = {
            "action_prefix": np.zeros((self.horizon, STATE_DIM), np.float32),
            "inference_delay": min(12, self.horizon // 2),
            "execution_horizon": min(20, self.horizon - 1),
        }
        for label, extra in (("plain", {}), ("RTC", rtc)):
            for i in range(runs):
                start = time.monotonic()
                self.infer(obs | extra)
                logger.info("Warm-up %s %d/%d: %.0f ms", label, i + 1, runs, (time.monotonic() - start) * 1e3)


# ── Server ────────────────────────────────────────────────────────────────────────────────────


def default_policy_name(checkpoint: str) -> str:
    """Name for the recording folder. lerobot-train saves <run>/checkpoints/<step>/pretrained_model."""
    path = Path(checkpoint)
    if not path.is_dir():
        return path.name  # HF repo id
    path = path.resolve()  # also turns checkpoints/last into the actual step
    if path.name != "pretrained_model":
        return path.name
    step = path.parent
    return f"{step.parent.parent.name}_{step.name}" if step.parent.name == "checkpoints" else step.name


async def serve(model: MolmoAct2, executor: ThreadPoolExecutor, metadata: dict, host: str, port: int) -> None:
    import websockets.asyncio.server  # noqa: PLC0415
    from websockets.exceptions import ConnectionClosed  # noqa: PLC0415

    loop = asyncio.get_running_loop()

    async def handler(ws: Any) -> None:
        logger.info("Client connected: %s", ws.remote_address)
        await ws.send(packb(metadata))
        try:
            async for message in ws:
                start = time.monotonic()
                try:
                    actions = await loop.run_in_executor(executor, model.infer, unpackb(message))
                except Exception:
                    # A text frame is how the OpenPI client recognises a server-side error.
                    logger.exception("Inference failed")
                    await ws.send(traceback.format_exc())
                    continue
                infer_ms = (time.monotonic() - start) * 1e3
                await ws.send(packb({"actions": actions, "server_timing": {"infer_ms": infer_ms}}))
        except ConnectionClosed:
            pass
        logger.info("Client disconnected: %s", ws.remote_address)

    async with websockets.asyncio.server.serve(handler, host, port, compression=None, max_size=None) as server:
        logger.info("Ready: ws://%s:%d", host, port)
        await server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="allenai/MolmoAct2-BimanualYAM", help="HF repo id or local directory")
    parser.add_argument("--norm-tag", default="yam_dual_molmoact2", help="Only used for released HF checkpoints")
    parser.add_argument("--num-steps", type=int, default=None, help="Flow steps (default: checkpoint's, 10)")
    parser.add_argument("--policy-name", default=None, help="Recording folder name (default: from --checkpoint)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument(
        "--hf-cache",
        default=os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub"),
        help="HF hub cache. Default: $HF_HUB_CACHE, else this machine's shared one, which already has the base "
        "model (21 GB)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Only the cache, not HF_HOME: that would also pick up the login stored next to the shared cache.
    os.environ["HF_HUB_CACHE"] = str(Path(args.hf_cache).expanduser())

    # One worker thread runs the model, warm-up included. It keeps the event loop free during an
    # inference and serializes requests, which share the per-request RTC settings in the policy config.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference") as executor:
        model = MolmoAct2(args.checkpoint, args.norm_tag, args.num_steps)
        executor.submit(model.warm_up).result()
        name = args.policy_name or default_policy_name(args.checkpoint)
        logger.info("policy_name=%r", name)
        metadata = {
            "policy_name": name, "checkpoint": args.checkpoint, "action_horizon": model.horizon,
            "num_steps": args.num_steps,
        }
        try:
            asyncio.run(serve(model, executor, metadata, args.host, args.port))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
