# SPDX-License-Identifier: Apache-2.0
"""LiteCa-style memory-efficient feature caching for Anima running in Forge Neo.

Phase 1 (this file tree): residual-level Taylor caching (LiteCa rank K=0).
The residual is the summed AdaLN-gated block output

    r(t) = sum_l  g_l(t) * f_l(t)

which is exactly what `h_out - h_in` measures across a full block loop, so a
single cached tensor per anchor replaces one cache per module.  Measured on the
real Anima checkpoint, rank-1 already holds 98.6% of the AdaLN gate energy, so
the aggregation step (K>=1) is a quality upgrade, not a prerequisite.
"""

VERSION = "0.1.0"
