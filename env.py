"""CaP-X as a HUD v6 environment — single-turn (S) and multi-turn (M) tiers.

CaP-X is a *code-as-policy* benchmark: the agent gets a task description plus the
docs for a set of robot-control APIs and writes Python that drives a simulated
robot. CaP-X executes that code against the sim and returns a reward in ``[0,1]``.

CaP-Bench spans 8 tiers — **S1–S4** (single-turn) and **M1–M4** (multi-turn) —
which are combinations of three axes that CaP-X already encodes in its YAML
configs, plus the interaction mode:

  • interaction mode  : single-turn  vs  multi-turn         -> ``CAPX_MODE``
  • API abstraction   : full / reduced / reduced+skill-lib  -> the config's ``apis``
  • visual grounding  : privileged-state / perception / VF / VDM -> the config

So a tier = (``CAPX_MODE``) × (``CAPX_CONFIG``). Both map onto exactly two HUD
interaction shapes:

  SINGLE-TURN (S):  a plain text task — yield the prompt, the agent answers with
                    one program, we execute it and grade. No capability needed.

  MULTI-TURN (M):   a **capability** — an in-process MCP "robot REPL" the agent
                    drives over many steps (``execute_code`` to run a block and
                    read the console; ``view_scene`` to look). This *is* the
                    "workspace to iterate in" for a code-as-policy agent: the
                    execution namespace + robot state persist across calls, just
                    like CaP-X's own multi-turn loop. We grade the final state.

Either way it's a standard gateway rollout, so **any** model on the HUD inference
server works (``hud eval tasks.py <model>``) and traces stream to the platform
automatically when ``HUD_API_KEY`` is set.

Run:
    hud eval tasks.py claude                                  # single-turn (default)
    CAPX_MODE=multi hud eval tasks.py claude                  # multi-turn REPL
    CAPX_CONFIG=env_configs/cube_stack/franka_robosuite_cube_stack_reduced_api.yaml \
        hud eval tasks.py claude                              # pick task/abstraction
"""

from __future__ import annotations

import os

# MuJoCo / robosuite must render headless via EGL. Set before any capx import.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import asyncio
import contextlib
import io
import socket
import time
from pathlib import Path
from typing import Any

from fastmcp import FastMCP
from fastmcp.utilities.types import Image as MCPImage

from hud.capabilities import Capability
from hud.environment import Environment

# --- CaP-X imports (capx must be installed in the active env; see pyproject) ---
import capx.integrations  # noqa: F401  (registers the control APIs by import side-effect)
from capx.envs.configs.instantiate import instantiate
from capx.envs.configs.loader import DictLoader

env = Environment(name="capx")

# "single" (S1–S4) or "multi" (M1–M4). One env process serves one interaction mode.
MODE = os.environ.get("CAPX_MODE", "single").lower()

# A privileged single-arm pick task: oracle reward ~0.99, only the PyRoKi server.
DEFAULT_CONFIG = os.environ.get(
    "CAPX_CONFIG",
    "env_configs/cube_lifting/franka_robosuite_cube_lifting_privileged.yaml",
)

# cap-x repo root, derived from the installed package (robust in/out of a checkout).
CAPX_ROOT = Path(capx.__file__).resolve().parent.parent


# =============================================================================
# Config + perception/IK server plumbing
# =============================================================================

_CONFIGS: dict[str, dict[str, Any]] = {}      # config_path -> parsed YAML
_ENVS: dict[str, Any] = {}                     # config_path -> CodeExecutionEnvBase
_SERVER_PROCS: list[Any] = []                  # launched perception/IK servers
_SERVERS_FOR: set[str] = set()                 # config_paths whose servers are up


def _resolve(config_path: str) -> Path:
    """Resolve a config path absolutely or relative to the cap-x repo root."""
    p = Path(config_path)
    return p if p.is_absolute() else (CAPX_ROOT / p)


def _load(config_path: str) -> dict[str, Any]:
    if config_path not in _CONFIGS:
        _CONFIGS[config_path] = DictLoader.load([str(_resolve(config_path))])
    return _CONFIGS[config_path]


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((host, int(port))) == 0


def _ensure_servers(config_path: str, *, wait_timeout: float = 120.0) -> None:
    """Launch the ``api_servers`` a config declares, once per process.

    Ports already serving (e.g. a PyRoKi server pre-launched to share across
    rollouts) are skipped — pre-launching is how you avoid per-rollout startup.
    """
    if config_path in _SERVERS_FOR:
        return
    _SERVERS_FOR.add(config_path)

    api_servers = _load(config_path).get("api_servers") or []
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    waits: list[tuple[str, int]] = []
    for spec in api_servers:
        host = spec.get("host", "127.0.0.1")
        port = spec.get("port")
        if port is not None and _port_open(host, port):
            continue
        proc = ctx.Process(target=instantiate, args=(spec,), daemon=True)
        proc.start()
        _SERVER_PROCS.append(proc)
        if port is not None:
            waits.append((host, int(port)))

    deadline = time.time() + wait_timeout
    for host, port in waits:
        while time.time() < deadline and not _port_open(host, port):
            time.sleep(1.0)


def _get_capx_env(config_path: str) -> Any:
    """Instantiate (and cache) the CaP-X CodeExecutionEnv for a config."""
    if config_path not in _ENVS:
        _ensure_servers(config_path)
        _ENVS[config_path] = instantiate(_load(config_path)["env"])
    return _ENVS[config_path]


def _task_completed(capx_env: Any) -> bool:
    low = capx_env.low_level_env
    return bool(low.task_completed()) if hasattr(low, "task_completed") else False


def _extract_code(content: str) -> str:
    """Pull the Python program out of a single-turn model response (mirrors CaP-X).

    Handles a ```python fenced block, a bare ``` fence, or raw code.
    """
    text = content or ""
    fence = "```python\n"
    if fence in text:
        text = text[text.find(fence) + len(fence) :]
    elif "```" in text:
        text = text[text.find("```") + 3 :]
        if text[:1] == "\n":
            text = text[1:]
    if "```" in text:
        text = text[: text.rfind("```")]
    return text.strip()


# =============================================================================
# Multi-turn (M-tiers): an MCP "robot REPL" capability the agent iterates in
# =============================================================================
# The live CaP-X env for the in-progress rollout. One env process runs one task
# at a time, so a module-global handoff between the task generator (which resets
# it) and the MCP tools (which act on it) is all that's needed.

class _Live:
    env: Any = None


_live = _Live()
_robot_server = FastMCP(name="capx-robot")
_mcp_task: asyncio.Task[Any] | None = None


@_robot_server.tool
async def execute_code(code: str) -> str:
    """Run a Python block against the robot and return its console output.

    The execution namespace persists across calls — variables, imports, and the
    robot's physical state all carry over — and the task's control APIs are
    pre-bound (call them directly, e.g. ``goto_pose(...)``). Iterate: run a
    block, read STDOUT/STDERR, then run the next block. Errors are reported as a
    traceback in STDERR; fix and retry. Stop calling tools when the task is done.
    """
    if _live.env is None:
        return "No active episode."
    _obs, _reward, _term, _trunc, info = await asyncio.to_thread(_live.env.step, code)
    parts = []
    if info.get("stdout"):
        parts.append("STDOUT:\n" + info["stdout"])
    if info.get("stderr"):
        parts.append("STDERR:\n" + info["stderr"])
    return "\n\n".join(parts) if parts else "(no console output)"


@_robot_server.tool
async def view_scene() -> MCPImage:
    """Return the current camera image of the scene (for visual grounding)."""
    arr = await asyncio.to_thread(_live.env.render)
    from PIL import Image as PILImage

    buf = io.BytesIO()
    PILImage.fromarray(arr).save(buf, format="png")
    return MCPImage(data=buf.getvalue(), format="png")


_MULTI_TURN_INSTRUCTIONS = (
    "\n\nYou control the robot through tools, not by returning code:\n"
    "- `execute_code(code)`: run a Python block and read its console output. The "
    "namespace and robot state persist across calls, and the APIs above are "
    "pre-bound — call them directly.\n"
    "- `view_scene()`: get the current camera image.\n"
    "Work step by step: act, observe the result, then decide the next action. "
    "Stop when the task is complete."
)


# =============================================================================
# Lifecycle: perception/IK servers (both modes) + the MCP server (multi only)
# =============================================================================

@env.initialize
async def _start() -> None:
    # Bring up the default config's servers before any client says hello so the
    # first rollout doesn't pay the wait. Other configs spin up lazily on use.
    await asyncio.to_thread(_ensure_servers, DEFAULT_CONFIG)

    if MODE == "multi":
        global _mcp_task
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        _mcp_task = asyncio.create_task(
            _robot_server.run_async(
                transport="http", host="127.0.0.1", port=port, show_banner=False
            )
        )
        await asyncio.sleep(0.3)  # let the server bind
        env.add_capability(Capability.mcp(name="robot", url=f"http://127.0.0.1:{port}/mcp"))


@env.shutdown
async def _stop() -> None:
    global _mcp_task
    if _mcp_task is not None:
        _mcp_task.cancel()
        # CancelledError is a BaseException — suppress it explicitly so a clean
        # teardown of our own server task never escapes the shutdown hook.
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await _mcp_task
        _mcp_task = None
    for proc in _SERVER_PROCS:
        proc.terminate()
        proc.join(timeout=5.0)
    _SERVER_PROCS.clear()


# =============================================================================
# The task
# =============================================================================

@env.template(id="capx")
async def capx(seed: int = 0, config_path: str = DEFAULT_CONFIG):
    """One CaP-X trial.

    ``seed`` selects the scene randomization (a CaP-X "trial"); vary it across a
    Taskset for within-group reward spread. ``config_path`` selects the task and
    its abstraction/visual-grounding tier. ``CAPX_MODE`` selects single vs multi.
    """
    capx_env = await asyncio.to_thread(_get_capx_env, config_path)

    # Reset the sim for this trial; this also builds the prompt (task + API docs).
    obs, _ = await asyncio.to_thread(
        lambda: capx_env.reset(seed=seed, options={"trial": seed})
    )
    _live.env = capx_env
    full_prompt = obs["full_prompt"]
    system = full_prompt[0]["content"]
    user = full_prompt[-1]["content"][0]["text"]

    if MODE == "multi":
        # The agent drives the robot REPL capability; grade the final sim state.
        yield f"{system}\n\n{user}{_MULTI_TURN_INSTRUCTIONS}"
        reward = await asyncio.to_thread(capx_env.compute_reward)
        completed = await asyncio.to_thread(_task_completed, capx_env)
        yield {
            "score": float(reward),
            "done": bool(completed),
            "info": {"task_completed": completed, "mode": "multi"},
        }
    else:
        # Single-turn: the agent's one answer is the program; execute and grade.
        answer = yield f"{system}\n\n{user}"
        code = _extract_code(answer if isinstance(answer, str) else str(answer))
        _obs, reward, terminated, truncated, info = await asyncio.to_thread(
            capx_env.step, code
        )
        yield {
            "score": float(reward),
            "done": bool(terminated or truncated),
            "info": {
                "task_completed": bool(info.get("task_completed") or False),
                "sandbox_rc": info.get("sandbox_rc"),
                "stderr": (info.get("stderr") or "")[:2000],
                "mode": "single",
            },
        }


# =============================================================================
# TEST - single rollout against the HUD inference server
#   uv run python env.py            (set CAPX_MODEL to pick the model)
# =============================================================================

async def _test() -> None:
    from hud import LocalRuntime
    from hud.agents import create_agent

    agent = create_agent(os.environ.get("CAPX_MODEL", "claude-sonnet-4.5"))
    task = capx(seed=0)
    job = await task.run(agent, runtime=LocalRuntime(__file__))
    print("reward:", job.reward)


if __name__ == "__main__":
    asyncio.run(_test())
