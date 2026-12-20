# SPDX-License-Identifier: Apache-2.0
"""LiteCa feature caching for Wan (Wan 2.1 / 2.2 DiT) in Forge Neo.

Same rank-0 residual cache as the Anima adapter: one summed residual per anchor,
forecast on a skipped step and added at the first block.

Measured on Wan 2.2 I2V A14B (40 blocks, dim 5120, both high- and low-noise
experts): rank-1 holds 98.7-99.5 % of the AdaLN gate energy over the timestep
trajectory, the same shape as Anima's 98.6 %.  So the aggregated (K>=1) cache is
a quality upgrade, not a prerequisite, and the Anima state machine is reused as
is — only the block class this module patches differs.
"""

VERSION = "0.1.0"
