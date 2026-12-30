"""YAML session loader — maps node type strings to Node classes.

Session YAML schema:
    version: "1"
    session:
      save_root: recordings
      auto_record_duration: 10.0   # optional
      record_topic: null            # optional, e.g. "gello_left/record"
    nodes:
      - type: DummyGelloNode
        name: gello_left
        arm: left
        ...
      - type: MujocoSimNode
        name: yam_sim
        cmd_topics:
          left: gello_left/joint_pos
          right: gello_right/joint_pos
        ...

A config may inherit from another with a top-level `extends:` key, so a
per-task leaf config only has to spell out what differs from its base:

    extends: ../yam_bimanual_yam_leader_lerobot.yaml
    nodes:
      - name: lerobot_recorder
        task: "fold the towel"

The path is relative to the file that declares it (a list applies several
bases left to right). Mappings deep-merge; lists are replaced wholesale,
except the top-level `nodes` list, which merges stanza-by-stanza on `name`.
A stanza naming a node the base does not have adds it (and must carry
`type`); `remove: true` drops an inherited node.

Alternatively, pass a Python module dotted path (no .yaml extension) that
exports a make_session() function — for backward compatibility.
"""

from __future__ import annotations

import importlib
import logging
import os
from pathlib import Path
from typing import Any


# ── Node registry ─────────────────────────────────────────────────────────────

_NODE_REGISTRY: dict[str, str] = {
    "AgentNode":        "robots_realtime.runtime.agent_node:AgentNode",
    "RobotNode":        "robots_realtime.runtime.environment.robot_node:RobotNode",
    "CameraNode":       "robots_realtime.runtime.environment.camera_node:CameraNode",
    "MujocoSimNode":    "robots_realtime.runtime.sim.mujoco_sim_node:MujocoSimNode",
    "ViserTeleopNode":  "robots_realtime.runtime.viser_teleop_node:ViserTeleopNode",
    "ViserMonitorNode": "robots_realtime.runtime.viser_monitor_node:ViserMonitorNode",
    "LeRobotRecorderNode": "robots_realtime.runtime.lerobot_recorder_node:LeRobotRecorderNode",
}


def _resolve_node_cls(type_name: str):
    """Resolve a node class from the registry or a dotted module path."""
    if type_name in _NODE_REGISTRY:
        ref = _NODE_REGISTRY[type_name]
    elif ":" in type_name:
        ref = type_name
    else:
        raise ValueError(
            f"Unknown node type '{type_name}'. "
            f"Known types: {list(_NODE_REGISTRY.keys())}"
        )
    module_path, cls_name = ref.rsplit(":", 1)
    mod = importlib.import_module(module_path)
    return getattr(mod, cls_name)


# ── Writer factory ────────────────────────────────────────────────────────────

def _make_writer_for_node(node_cls, node_params: dict):
    """Return an appropriate Writer for the given node type."""
    from robots_realtime.runtime.recording import McapWriter, AsyncMp4Writer, NullWriter
    from robots_realtime.runtime.node import NodeRole

    # Nodes that own their output (MujocoSimNode's multi-file writers,
    # LeRobotRecorderNode's LeRobotDataset) get a no-op writer.
    type_name = node_params.get("type", "")
    if type_name == "MujocoSimNode" or getattr(node_cls, "manages_own_writer", False):
        return NullWriter()

    # Check role
    role = getattr(node_cls, "role", NodeRole.ROBOT)
    if role == NodeRole.SENSOR:
        fps = float(node_params.get("fps", 30.0))
        return AsyncMp4Writer(fps=fps)

    return McapWriter()


# ── YAML loader ───────────────────────────────────────────────────────────────

def load_session(path: str) -> "Session":
    """Load a Session from a YAML config file or Python module path.

    Args:
        path: Path to a .yaml file, or a dotted Python module path
              containing make_session() (legacy).
    """
    # Python module path (legacy / advanced)
    if not path.endswith(".yaml") and not path.endswith(".yml") and os.path.sep not in path:
        # Try as a Python module first
        try:
            mod = importlib.import_module(path)
            if hasattr(mod, "make_session"):
                return mod.make_session()
        except (ImportError, ModuleNotFoundError):
            pass

    # YAML file
    yaml_path = Path(path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Session config not found: {yaml_path}")

    return _load_from_yaml(yaml_path)


def _resolve_policy_name(save_root_template: str, nodes_cfg: list[dict]) -> str:
    """Replace {policy_name} in save_root by querying the OpenPI server metadata."""
    for node in nodes_cfg:
        if node.get("type") != "AgentNode":
            continue
        kw = node.get("agent_kwargs", {})
        ip = kw.get("ip", "127.0.0.1")
        port = kw.get("port")
        if port is None:
            continue
        try:
            import websockets.sync.client  # noqa: PLC0415
            from openpi_client import msgpack_numpy  # noqa: PLC0415

            uri = f"ws://{ip}:{port}"
            logging.info("Querying policy name from %s ...", uri)
            with websockets.sync.client.connect(uri, compression=None, max_size=None) as ws:
                metadata = msgpack_numpy.unpackb(ws.recv())
            policy_name = metadata.get("policy_name")
            if policy_name:
                resolved = save_root_template.format(policy_name=policy_name)
                logging.info("Resolved save_root to: %s", resolved)
                return resolved
            logging.warning("Server at %s has no policy_name in metadata", uri)
        except Exception as exc:
            logging.warning("Could not query policy name from %s:%s: %s", ip, port, exc)
    return save_root_template


# ── Config inheritance (`extends:`) ───────────────────────────────────────────

def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` onto `base`. Lists are replaced, not concatenated."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _merge_nodes(base_nodes: list[dict], override_nodes: list[dict]) -> list[dict]:
    """Merge node stanzas by `name`, keeping the base ordering.

    Unlike a plain list replace, this lets a leaf config retune one node (say
    the recorder's task string) without restating the whole robot/camera graph.
    """
    merged = [dict(node) for node in base_nodes]
    index = {node["name"]: i for i, node in enumerate(merged) if "name" in node}

    for node in override_nodes:
        name = node.get("name")
        if name is None:
            raise ValueError(
                f"Node stanza in an extending config has no 'name', so there is "
                f"nothing to merge it onto: {node}"
            )
        node = dict(node)
        remove = bool(node.pop("remove", False))
        pos = index.get(name)

        if remove:
            if pos is None:
                raise ValueError(f"Cannot remove node '{name}': no base node has that name")
            merged[pos] = None
            del index[name]  # a later stanza with this name re-adds it as a new node
            continue

        if pos is None:
            if "type" not in node:
                raise ValueError(
                    f"Node '{name}' is not in the base config, so it is a new node "
                    f"and must declare a 'type'"
                )
            index[name] = len(merged)
            merged.append(node)
        else:
            merged[pos] = _deep_merge(merged[pos], node)

    return [node for node in merged if node is not None]


def _load_yaml_tree(yaml_path: Path, _seen: tuple[Path, ...] = ()) -> dict:
    """Load a YAML config, resolving its `extends:` chain into a single dict."""
    import yaml

    resolved = yaml_path.resolve()
    if resolved in _seen:
        chain = " -> ".join(str(p) for p in (*_seen, resolved))
        raise ValueError(f"Circular 'extends' in session configs: {chain}")

    with open(yaml_path) as f:
        cfg = yaml.safe_load(f) or {}

    parents = cfg.pop("extends", None)
    if parents is None:
        return cfg
    if isinstance(parents, str):
        parents = [parents]

    base: dict = {}
    for parent in parents:
        parent_path = Path(parent)
        if not parent_path.is_absolute():
            parent_path = yaml_path.parent / parent_path
        if not parent_path.exists():
            raise FileNotFoundError(
                f"{yaml_path} extends '{parent}', which does not exist "
                f"(resolved to {parent_path})"
            )
        base = _merge_config(base, _load_yaml_tree(parent_path, (*_seen, resolved)))

    return _merge_config(base, cfg)


def _merge_config(base: dict, override: dict) -> dict:
    """Merge two whole session configs — `nodes` by name, everything else deeply."""
    merged = _deep_merge(base, override)
    if isinstance(base.get("nodes"), list) and isinstance(override.get("nodes"), list):
        merged["nodes"] = _merge_nodes(base["nodes"], override["nodes"])
    return merged


def _load_from_yaml(yaml_path: Path) -> "Session":
    try:
        import yaml  # noqa: F401
    except ImportError as e:
        raise ImportError("PyYAML is required to load YAML session configs. "
                          "Install it with: pip install pyyaml") from e

    cfg = _load_yaml_tree(yaml_path)

    if cfg.get("version") != "1":
        raise ValueError(f"Unsupported session config version: {cfg.get('version')}")

    session_cfg: dict = cfg.get("session", {})
    save_root: str = session_cfg.get("save_root", "recordings")
    auto_record_duration: float | None = session_cfg.get("auto_record_duration")
    record_topic: str | None = session_cfg.get("record_topic")
    start_paused: bool = bool(session_cfg.get("start_paused", False))
    record_on_unpause: bool = bool(session_cfg.get("record_on_unpause", False))
    episode_timeout: float | None = session_cfg.get("episode_timeout")

    nodes_cfg: list[dict] = cfg.get("nodes", [])

    if "{policy_name}" in save_root:
        save_root = _resolve_policy_name(save_root, nodes_cfg)
    nodes = []

    for node_params in nodes_cfg:
        node_params = dict(node_params)  # copy to avoid mutation
        type_name: str = node_params.pop("type")
        node_cls = _resolve_node_cls(type_name)

        # Build constructor kwargs via classmethod
        kwargs = node_cls.build_kwargs({**node_params, "type": type_name})

        # Inject writer
        node_params_with_type = {**node_params, "type": type_name}
        writer = _make_writer_for_node(node_cls, node_params_with_type)
        kwargs["writer"] = writer

        try:
            node = node_cls(**kwargs)
        except TypeError as e:
            raise TypeError(
                f"Failed to instantiate {type_name} with kwargs {kwargs}: {e}"
            ) from e

        nodes.append(node)

    from robots_realtime.runtime.session import Session

    return Session(
        nodes=nodes,
        save_root=save_root,
        record_topic=record_topic,
        auto_record_duration=auto_record_duration,
        start_paused=start_paused,
        record_on_unpause=record_on_unpause,
        episode_timeout=episode_timeout,
    )
