"""CaP-X tasks for HUD — run with: hud eval tasks.py <model>   (e.g. claude).

Each task is one CaP-X trial (a scene-randomization seed) of the configured task.
Running a spread of seeds is what gives within-group reward signal:

    hud eval tasks.py claude                       # evaluate the set
    CAPX_CONFIG=env_configs/cube_stack/franka_robosuite_cube_stack_privileged.yaml \
        hud eval tasks.py claude                   # pick a different task

Set ``CAPX_CONFIG`` to any CaP-X YAML (path relative to the cap-x repo root).
``*_privileged.yaml`` configs are the lightweight ones (PyRoKi IK server only).
"""

from env import capx

# Ten trials of the configured CaP-X task (override the task via CAPX_CONFIG).
tasks = [capx(seed=i) for i in range(10)]
