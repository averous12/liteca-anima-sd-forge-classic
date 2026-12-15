# SPDX-License-Identifier: Apache-2.0
"""CPU self-test for the LiteCa-Anima cache state machine.

Simulates a block stack whose true residual is r(t) = sum_l g_l(t)*f_l(t) and
checks that skipped steps reproduce the full computation. Run with any torch:

    python selftest.py
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from liteca_anima import schedule  # noqa: E402
from liteca_anima.config import CacheConfig  # noqa: E402
from liteca_anima.runtime import FULL, CacheRuntime  # noqa: E402

SHAPE = (2, 1, 4, 4, 8)  # [B, T, H, W, D] with CFG batch 2
N_STEPS = 32


def t_sequence(n=N_STEPS, t_max=1000.0):
    return [t_max - i * (t_max / (n + 1)) for i in range(n)]


def run_case(order, refresh, warmup, tf, n=N_STEPS, blocks=4, hint=None):
    cfg = CacheConfig(
        enabled=True,
        order=order,
        warmup_steps=warmup,
        refresh_interval=refresh,
        min_steps=1,
        log_stats=False,
    )
    rt = CacheRuntime(cfg, log=lambda m: None)
    rt.set_total_steps(hint if hint is not None else n)
    modules = [object() for _ in range(blocks)]
    tseq = t_sequence(n)
    errors = []
    for t in tseq:
        h_in = torch.zeros(SHAPE, dtype=torch.float32)
        rt.tick(t)
        h = h_in
        for m in modules:
            if rt.note_block(m):
                rt.begin_call(t, h)
            if rt.mode == FULL:
                out = h + tf(t) / blocks  # r(t) = sum_l g_l*f_l spread over blocks
                rt.observe(out)
                h = out
            else:
                h = rt.skip_block_output(m, h)
        exact = h_in + tf(t)
        errors.append(float((h - exact).abs().max()))
    return rt, errors


def rel(errs, ref):
    return max(errs) / max(ref, 1e-12)


def main():
    ok = True

    # 1. schedule shape
    flags = schedule.anchor_flags(12, 3, 3)
    # full while i < warmup, then one full step per `refresh` starting at i == warmup
    expect = [True, True, True, True, False, False, True, False, False, True, False, False]
    print(f"schedule(12, warmup=3, refresh=3) -> {[int(f) for f in flags]}")
    if flags != expect:
        print("  FAIL schedule mismatch")
        ok = False

    # 2. linear residual: order 1 must be exact, order 0 must drift
    lin = lambda t: torch.full(SHAPE, t * 1e-3)
    rt1, e1 = run_case(1, 3, 3, lin)
    rt0, e0 = run_case(0, 3, 3, lin)
    scale = lin(1000.0).abs().max().item()
    print(f"linear residual: order1 max|err|={max(e1):.2e} ({rel(e1, scale)*100:.4f}% of r) "
          f"order0={max(e0):.2e} ({rel(e0, scale)*100:.3f}%)")
    if rel(e1, scale) > 1e-4:
        print("  FAIL order 1 should be exact on a linear trajectory")
        ok = False
    if not rel(e0, scale) > rel(e1, scale):
        print("  FAIL order 0 should be worse than order 1 here")
        ok = False

    # 3. curved residual: order 1 better than reuse
    curve = lambda t: torch.full(SHAPE, math.cos(t / 1000.0 * 2.0))
    rt_c1, ec1 = run_case(1, 3, 3, curve)
    rt_c0, ec0 = run_case(0, 3, 3, curve)
    print(f"curved residual: order1={max(ec1):.2e} order0={max(ec0):.2e}")
    if max(ec1) >= max(ec0):
        print("  FAIL order 1 should beat reuse on a smooth curve")
        ok = False

    # 4. anchor bookkeeping matches the schedule
    n_anchor = sum(schedule.anchor_flags(N_STEPS, 3, 3))
    print(f"anchors: rt.full={rt1.stats.full} expected={n_anchor} "
          f"skipped={rt1.stats.skipped} calls={rt1.stats.calls}")
    if rt1.stats.full != n_anchor or rt1.stats.calls != N_STEPS:
        print("  FAIL anchor/call counts")
        ok = False

    # 5. second-order sampler (twice the calls) must fall back to all-full
    rt_so, e_so = run_case(1, 3, 3, lin, n=N_STEPS, hint=N_STEPS // 2)
    print(f"second-order guard: skipped={rt_so.stats.skipped} reason={rt_so.disabled_reason}")
    if rt_so.disabled_reason is None:
        print("  FAIL second-order sampler was not detected")
        ok = False

    # 5b. Heun-style repeat at the same t (no step hint) must also trip the guard
    rt_rp, e_rp = run_case(1, 3, 2, lin, n=N_STEPS, hint=0)
    rt_rp2 = None
    cfg = CacheConfig(enabled=True, order=1, warmup_steps=2, refresh_interval=3,
                      min_steps=1, log_stats=False)
    rt_rep = CacheRuntime(cfg, log=lambda m: None)
    mods = [object() for _ in range(3)]
    h = torch.zeros(SHAPE)
    for t in [1000.0, 1000.0, 950.0, 950.0, 900.0]:
        h = torch.zeros(SHAPE)
        for m in mods:
            if rt_rep.note_block(m):
                rt_rep.begin_call(t, h)
            if rt_rep.mode == FULL:
                out = h + lin(t) / 3
                rt_rep.observe(out)
                h = out
            else:
                h = rt_rep.skip_block_output(m, h)
    print(f"repeat-t guard: reason={rt_rep.disabled_reason} skipped={rt_rep.stats.skipped}")
    if rt_rep.disabled_reason is None or "repeat" not in rt_rep.disabled_reason:
        print("  FAIL repeated timestep was not detected")
        ok = False

    # 6. refresh=1 disables skipping entirely
    rt_off, e_off = run_case(1, 1, 3, lin)
    print(f"refresh=1: skipped={rt_off.stats.skipped}")
    if rt_off.stats.skipped != 0:
        print("  FAIL refresh=1 must not skip")
        ok = False

    print("\nSELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
