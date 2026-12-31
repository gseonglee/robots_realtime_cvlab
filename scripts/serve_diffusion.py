"""Serve a LeRobot Diffusion Policy bimanual-YAM checkpoint over the OpenPI websocket protocol.

rr-session's AsyncDiffusionAgent speaks this protocol, so a LeRobot Diffusion Policy plugs into
the same node graph as OpenPI / MolmoAct2 (configs/yam/yam_bimanual_diffusion_policy_cvlab.yaml).

Run it with the Python of a LeRobot (>= 0.7, `diffusion` extra / `diffusers`) environment, NOT
this repo's venv, whose LeRobot (0.4.4) cannot load LeRobot 0.7 Diffusion Policy checkpoints:

    <lerobot>/.venv/bin/python scripts/serve_diffusion.py --checkpoint <dir>

`--checkpoint` points to a directory saved by `lerobot-train` (e.g. `pretrained_model_ema` or
`pretrained_model`) containing `config.json`, `model.safetensors`, `policy_preprocessor.json`
and `policy_postprocessor.json`.

Request  : state (n_obs_steps, 14) [or (14,) when n_obs_steps == 1] =
           [left joints 6, left gripper, right joints 6, right gripper], in rad and
           gripper 0 (closed) - 1 (open);
           {top,left,right}_camera-images-rgb as (n_obs_steps, C, H, W) or (n_obs_steps, H, W, C)
           uint8 RGB matching the checkpoint's trained resolution (e.g. 480x854).
Response : actions (action_steps, 14), absolute joint targets at 30 Hz, same layout and units as
           the state. By default returns all predicted future steps from the current observation
           (`horizon - n_obs_steps + 1`, e.g. 63) so async execution (~0.67 s latency on RTX 3090)
           never starves between chunks; pass `--action-steps 32` to clip to the checkpoint's
           `n_action_steps`.

The port opens only after the model is loaded and warmed up, so "8012 is listening" means ready.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import msgpack
import numpy as np

logger = logging.getLogger("serve_diffusion")

STATE_DIM = 14
GRIPPER_DIMS = (6, 13)
# Request key per camera, and the word that identifies the camera in the checkpoint's image keys
# (observation.images.top, observation.images.wrist_left, observation.images.wrist_right, ...).
CAMERAS = {
    "top": "top_camera-images-rgb",
    "left": "left_camera-images-rgb",
    "right": "right_camera-images-rgb",
}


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


class DiffusionServerPolicy:
    def __init__(
        self,
        checkpoint: str,
        *,
        device: str = "cuda",
        action_steps: int | None = None,
        scheduler: str | None = None,
        num_steps: int | None = None,
    ) -> None:
        import torch  # noqa: PLC0415
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig  # noqa: PLC0415
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy  # noqa: PLC0415
        from lerobot.policies.factory import make_pre_post_processors  # noqa: PLC0415

        self._torch = torch
        self._device = device
        if device.startswith("cuda") and torch.cuda.is_available():
            # Matches TRAINING_SETTINGS.md ("float32 with TF32 matmul/conv").
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        path = Path(checkpoint)
        if not path.is_dir():
            raise ValueError(f"Checkpoint directory does not exist: {checkpoint}")
        if not (path / "policy_preprocessor.json").exists():
            raise ValueError(f"{checkpoint} is missing policy_preprocessor.json")

        config = DiffusionConfig.from_pretrained(path)
        if config.type != "diffusion":
            raise ValueError(f"{checkpoint} is a {config.type!r} policy, not 'diffusion'")

        state_feature = config.robot_state_feature
        action_feature = config.action_feature
        if state_feature is None or tuple(state_feature.shape) != (STATE_DIM,):
            raise ValueError(f"Expected {STATE_DIM}-dim observation.state, got {state_feature}")
        if action_feature is None or tuple(action_feature.shape) != (STATE_DIM,):
            raise ValueError(f"Expected {STATE_DIM}-dim action, got {action_feature}")

        self.n_obs_steps = int(config.n_obs_steps)
        max_future_steps = int(config.horizon) - self.n_obs_steps + 1
        if action_steps is None:
            resolved_action_steps = max_future_steps
        else:
            resolved_action_steps = int(action_steps)
            if not (1 <= resolved_action_steps <= max_future_steps):
                raise ValueError(
                    f"--action-steps must be in [1, {max_future_steps}] "
                    f"(horizon={config.horizon}, n_obs_steps={self.n_obs_steps}), got {resolved_action_steps}"
                )
        config.n_action_steps = resolved_action_steps

        if scheduler is not None:
            config.noise_scheduler_type = scheduler.upper()
        if num_steps is not None:
            if num_steps < 1:
                raise ValueError(f"--num-steps must be >= 1, got {num_steps}")
            config.num_inference_steps = int(num_steps)

        config.device = device
        self.policy = DiffusionPolicy.from_pretrained(path, config=config)
        self.policy.to(device).eval()
        self._pre, self._post = make_pre_post_processors(
            config,
            path,
            preprocessor_overrides={"device_processor": {"device": device}},
        )

        self._image_keys = self._match_cameras(list(config.image_features.keys()))
        self._image_shapes = {
            request_key: tuple(config.image_features[model_key].shape)
            for request_key, model_key in self._image_keys.items()
        }
        self.horizon = int(config.n_action_steps)
        self.num_steps = int(self.policy.diffusion.num_inference_steps)
        self.scheduler = str(config.noise_scheduler_type)
        logger.info("Cameras -> model inputs, in model order: %s", self._image_keys)
        logger.info("Expected image shapes (C, H, W): %s", self._image_shapes)
        logger.info(
            "n_obs_steps=%d horizon=%d action_steps=%d scheduler=%s num_steps=%d",
            self.n_obs_steps,
            config.horizon,
            self.horizon,
            self.scheduler,
            self.num_steps,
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

    def _prepare_state(self, raw_state: Any) -> np.ndarray:
        state = np.array(raw_state, dtype=np.float32, copy=True)
        if state.ndim == 1:
            if self.n_obs_steps != 1:
                raise ValueError(
                    f"Checkpoint expects n_obs_steps={self.n_obs_steps} stacked states (shape "
                    f"({self.n_obs_steps}, {STATE_DIM})), got single frame {state.shape}; "
                    f"set obs_history_steps: {self.n_obs_steps} in agent_kwargs"
                )
            state = state[None, :]
        if state.shape != (self.n_obs_steps, STATE_DIM) or not np.isfinite(state).all():
            raise ValueError(
                f"state must be finite with shape ({self.n_obs_steps}, {STATE_DIM}), got {state.shape}"
            )
        # A fully open gripper can read slightly above 1.
        state[:, list(GRIPPER_DIMS)] = state[:, list(GRIPPER_DIMS)].clip(0.0, 1.0)
        return state

    def _prepare_image(self, request_key: str, raw_image: Any) -> np.ndarray:
        image = np.asarray(raw_image)
        if image.dtype != np.uint8:
            raise ValueError(f"{request_key} must be uint8, got {image.dtype} {image.shape}")
        if image.ndim == 3:
            if self.n_obs_steps != 1:
                raise ValueError(
                    f"{request_key} expects {self.n_obs_steps} stacked frames, got single frame {image.shape}; "
                    f"set obs_history_steps: {self.n_obs_steps} in agent_kwargs"
                )
            image = image[None, ...]
        if image.ndim != 4 or image.shape[0] != self.n_obs_steps:
            raise ValueError(
                f"{request_key} must have {self.n_obs_steps} frames (T, C, H, W) or (T, H, W, C), "
                f"got {image.shape}"
            )
        if image.shape[-1] == 3 and image.shape[1] != 3:
            image = np.ascontiguousarray(np.transpose(image, (0, 3, 1, 2)))
        elif image.shape[1] != 3:
            raise ValueError(f"{request_key} must be RGB, got shape {image.shape}")
        expected_chw = self._image_shapes[request_key]
        if tuple(image.shape[1:]) != expected_chw:
            raise ValueError(
                f"{request_key} shape {tuple(image.shape[1:])} does not match checkpoint shape {expected_chw}"
            )
        return image

    def infer(self, obs: dict[str, Any]) -> np.ndarray:
        """Return (action_steps, 14) absolute joint targets."""
        torch = self._torch
        state = self._prepare_state(obs["state"])
        batch: dict[str, Any] = {
            # (B=1, T=n_obs_steps, 14)
            "observation.state": torch.from_numpy(state).unsqueeze(0),
        }
        for request_key, model_key in self._image_keys.items():
            images = self._prepare_image(request_key, obs[request_key])
            # Transfer compact uint8 to target device first, then convert to float32 [0, 1]
            # (required by LeRobot DiffusionPolicy's ImageNet normalizer).
            if not images.flags.writeable:
                images = images.copy()
            tensor = torch.from_numpy(images).unsqueeze(0).to(device=self._device)
            batch[model_key] = tensor.to(dtype=torch.float32).div_(255.0)

        with torch.no_grad():
            chunk = self.policy.predict_action_chunk(self._pre(batch))
            actions = self._post(chunk)
        actions = actions.squeeze(0).to(torch.float32).cpu().numpy()
        if actions.shape != (self.horizon, STATE_DIM) or not np.isfinite(actions).all():
            raise RuntimeError(f"Model returned an unusable chunk (shape {actions.shape})")
        return actions

    def warm_up(self, runs: int = 2) -> None:
        """Warm up CUDA kernels with the exact observation shapes the session sends."""
        obs: dict[str, Any] = {
            request_key: np.zeros((self.n_obs_steps, *shape), dtype=np.uint8)
            for request_key, shape in self._image_shapes.items()
        }
        obs["state"] = np.zeros((self.n_obs_steps, STATE_DIM), dtype=np.float32)
        for i in range(runs):
            start = time.monotonic()
            self.infer(obs)
            logger.info("Warm-up %d/%d: %.0f ms", i + 1, runs, (time.monotonic() - start) * 1e3)


# ── Server ────────────────────────────────────────────────────────────────────────────────────


def default_policy_name(checkpoint: str) -> str:
    """Name for the recording folder. lerobot-train saves <run>/checkpoints/<step>/pretrained_model[_ema]."""
    path = Path(checkpoint).resolve()
    if path.name not in ("pretrained_model", "pretrained_model_ema"):
        return path.name
    suffix = "_ema" if path.name == "pretrained_model_ema" else ""
    step = path.parent
    if step.parent.name == "checkpoints":
        return f"{step.parent.parent.name}_{step.name}{suffix}"
    return f"{step.name}{suffix}"


async def serve(model: DiffusionServerPolicy, executor: ThreadPoolExecutor, metadata: dict, host: str, port: int) -> None:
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
    parser.add_argument("--checkpoint", required=True, help="Local LeRobot Diffusion Policy checkpoint directory")
    parser.add_argument("--device", default="cuda", help="Torch device (default: cuda)")
    parser.add_argument(
        "--action-steps",
        type=int,
        default=None,
        help="Future action steps to return per chunk (default: horizon - n_obs_steps + 1)",
    )
    parser.add_argument(
        "--scheduler",
        choices=("ddpm", "ddim"),
        default=None,
        help="Override noise scheduler (default: checkpoint's config)",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Override denoising steps (default: checkpoint's config, 100 for DDPM)",
    )
    parser.add_argument("--policy-name", default=None, help="Recording folder name (default: from --checkpoint)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8012)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference") as executor:
        model = DiffusionServerPolicy(
            args.checkpoint,
            device=args.device,
            action_steps=args.action_steps,
            scheduler=args.scheduler,
            num_steps=args.num_steps,
        )
        executor.submit(model.warm_up).result()
        name = args.policy_name or default_policy_name(args.checkpoint)
        logger.info("policy_name=%r", name)
        metadata = {
            "policy_name": name,
            "checkpoint": args.checkpoint,
            "action_horizon": model.horizon,
            "n_obs_steps": model.n_obs_steps,
            "scheduler": model.scheduler,
            "num_steps": model.num_steps,
        }
        try:
            asyncio.run(serve(model, executor, metadata, args.host, args.port))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
