"""Scenario views (opt-in; docs/tasks/VISUALIZATION.md).

`trace.build_trace` reduces a scenario to a small "scene trace" (a new file kind, not the record format): the
geometry, the eigenrays the simulator uses with their bounce points, the arrivals at each hydrophone and the
models in force. `page2d` draws it with matplotlib; `page3d` writes it into one HTML page drawn with three.js in
the browser (no Python dependency). `view.save_scene_view` / `view.run_scenario_with_view` save that page and a
sidecar JSON from any run, during a simulation rather than from a tool (sonar-0wl2). Nothing here is imported by the
simulator or the live chain (the processing-chain file imports `view` only for its opt-in `scene_view` key), and
nothing here changes what they compute.
"""


def save_scene_view(*args, **kwargs):
    """`viz.view.save_scene_view` (imported on first use)."""
    from .view import save_scene_view as f
    return f(*args, **kwargs)


def run_scenario_with_view(*args, **kwargs):
    """`viz.view.run_scenario_with_view` (imported on first use)."""
    from .view import run_scenario_with_view as f
    return f(*args, **kwargs)


def load_scene_view(path):
    """`viz.view.load_scene_view` (imported on first use)."""
    from .view import load_scene_view as f
    return f(path)
