"""Cell records shared by the experiment matrix (matrix.py, matrix_public.py).

A cell is one simulation: a system, a policy, a model, a trace and a load.
Its ``id`` names the result directory experiments/results/<experiment>/<id>/.
"""

from __future__ import annotations

from systems import POLICIES, System


def renamed(system: System, name: str, **changes) -> System:
    """A copy of ``system`` under a new name, with the given fields changed."""
    return System(**{**system.__dict__, "name": name, **changes})


def cell(
    experiment,
    system,
    policy="dropin",
    *,
    model="qwen3-32b",
    trace="traceA",
    window="full",
    load=1.0,
    extra=None,
    label=None,
    **fields,
):
    """The cell dictionary that run.py turns into TokenSim inputs.

    ``policy`` is a name from systems.POLICIES or a dictionary of store
    options (then ``label`` names it). ``extra`` holds extra TokenSim
    arguments, and ``fields`` adds keys such as ``external`` (a converted
    public trace) or ``hbf_weights`` (weights held in HBF).
    """
    policy_options = dict(POLICIES[policy]) if isinstance(policy, str) else dict(policy)
    policy_name = policy if isinstance(policy, str) else label
    parts = [model, trace, f"w{window}", f"x{load:g}", system.name, policy_name]
    if label and isinstance(policy, str):
        parts.append(label)
    return {
        "experiment": experiment,
        "id": "_".join(str(p) for p in parts).replace("+", "p"),
        "model": model,
        "trace": trace,
        "window": window,
        "full_trace": window == "full",
        "load": load,
        "system": system,
        "policy": policy_options,
        "policy_name": policy_name,
        "label": label,
        "extra_args": list(extra or []),
        **fields,
    }
