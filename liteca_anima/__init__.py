# SPDX-License-Identifier: Apache-2.0
"""LiteCa-style memory-efficient feature caching for Anima and Wan in Forge Neo.

Phase 1 (this file tree): residual-level Taylor caching (LiteCa rank K=0).
The residual is the summed AdaLN-gated block output

    r(t) = sum_l  g_l(t) * f_l(t)

which is exactly what `h_out - h_in` measures across a full block loop, so a
single cached tensor per anchor replaces one cache per module.  Measured on the
real Anima checkpoint, rank-1 already holds 98.6% of the AdaLN gate energy, so
the aggregation step (K>=1) is a quality upgrade, not a prerequisite.

Wan 2.2 I2V A14B (40 blocks, dim 5120, both experts) measures the same way:
rank-1 holds 98.7-99.5% of the gate energy, so the Wan adapter
(`liteca_wan`) reuses the Anima state machine unchanged.
"""

VERSION = "0.2.0"
