# hud-cap-x

CaP-X as a [HUD](https://hud.ai) v6 environment — single-turn (S) and multi-turn (M) tiers.

CaP-X is a *code-as-policy* benchmark: the agent gets a task description plus robot-control API docs and writes Python that drives a simulated robot. CaP-X executes that code against the sim and returns a reward in `[0,1]`.

## Prerequisites

- Python 3.11+
- [CaP-X](https://github.com/cap-x/cap-x) installed in the same environment (see CaP-X setup for the robosuite extra)
- [hud-python](https://github.com/hud-hq/hud-python)

```bash
# In your cap-x checkout:
uv sync --extra robosuite

# Install HUD SDK + this environment:
pip install hud-python
```

## Usage

```bash
# Single-turn (default)
hud eval tasks.py claude

# Multi-turn REPL
CAPX_MODE=multi hud eval tasks.py claude

# Pick a task / abstraction tier
CAPX_CONFIG=env_configs/cube_stack/franka_robosuite_cube_stack_reduced_api.yaml \
  hud eval tasks.py claude
```

Local smoke test:

```bash
uv run python env.py   # set CAPX_MODEL to pick the model
```

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CAPX_MODE` | `single` | `single` (S1–S4) or `multi` (M1–M4) |
| `CAPX_CONFIG` | `env_configs/cube_lifting/franka_robosuite_cube_lifting_privileged.yaml` | CaP-X YAML config path |
| `CAPX_MODEL` | `claude-sonnet-4.5` | Model for local `env.py` test |
| `HUD_API_KEY` | — | Streams traces to the HUD platform when set |

## Docker

For containerized deployment with CUDA + EGL (expects cap-x at `./cap-x` in build context):

```bash
docker build -f Dockerfile.hud -t capx-hud .
```

## Files

- `env.py` — HUD environment definition (single-turn grading + multi-turn MCP robot REPL)
- `tasks.py` — Task set for `hud eval`
- `Dockerfile.hud` — CUDA image for remote serving
