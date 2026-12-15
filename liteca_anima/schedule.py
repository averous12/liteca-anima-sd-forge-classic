# SPDX-License-Identifier: Apache-2.0
"""Anchor schedule and temporal extrapolation (pure functions, CPU-testable).

Timesteps here are Anima's own: `PredictionDiscreteFlow.timestep(sigma)`
returns `sigma * 1000`, so t lives in (0, 1000] and decreases monotonically
during a denoising run.
"""

from __future__ import annotations

from typing import Sequence


def anchor_flags(n_steps: int, warmup_steps: int, refresh_interval: int) -> list[bool]:
    """True = recompute the block stack on this step.

    Mirrors LiteCa's fixed schedule: every step is full until `warmup_steps`,
    then one full step in every `refresh_interval` steps.
    """
    if n_steps <= 0:
        return []
    if refresh_interval <= 1:
        return [True] * n_steps
    return [
        (i < warmup_steps) or ((i - warmup_steps) % refresh_interval == 0)
        for i in range(n_steps)
    ]


def is_anchor(step: int, anchors_held: int, needed: int, warmup_steps: int, refresh_interval: int) -> bool:
    """Per-call decision. `step` is 0-based within the run."""
    if refresh_interval <= 1:
        return True
    if step < warmup_steps:
        return True
    if anchors_held < needed:
        return True
    return (step - warmup_steps) % refresh_interval == 0


def lagrange_weights(ts: Sequence[float], t_query: float) -> list[float] | None:
    """Weights that reconstruct a value at `t_query` from nodes `ts`.

    Returns None when the nodes are degenerate (repeated timestep), which the
    caller must treat as "fall back to reuse".
    """
    n = len(ts)
    if n == 0:
        return None
    if n == 1:
        return [1.0]
    for i in range(n):
        for j in range(i + 1, n):
            if abs(ts[i] - ts[j]) < 1e-9:
                return None
    weights = []
    for i, ti in enumerate(ts):
        w = 1.0
        for j, tj in enumerate(ts):
            if i == j:
                continue
            w *= (t_query - tj) / (ti - tj)
        weights.append(w)
    return weights


def extrapolation_error(reuse: float, linear: float, truth: float) -> dict[str, float]:
    """Relative errors for a unit test / diagnostics."""
    denom = max(abs(truth), 1e-12)
    return {
        "reuse": abs(reuse - truth) / denom,
        "linear": abs(linear - truth) / denom,
    }
