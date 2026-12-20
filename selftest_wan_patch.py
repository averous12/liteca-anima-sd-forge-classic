# SPDX-License-Identifier: Apache-2.0
"""End-to-end CPU test of the LiteCa-Wan patch with a fake `backend.nn.wan`.

Fakes `backend.nn.wan.WanAttentionBlock` (same forward signature as Forge
Neo's), lets the real `liteca_wan.patch.install()` wrap it, then drives a
Wan-shaped block loop (block_index stamped in transformer_options, sigmas
carried in transformer_options) and compares the cached run with the
uncached reference.

    python selftest_wan_patch.py
"""

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from liteca_wan import patch  # noqa: E402

SHAPE = (1, 64, 512)  # (B, L, C) like Wan tokens
N_BLOCKS = 6
N_STEPS = 16


def make_fakes(order=1, refresh=3):
    opts = types.SimpleNamespace(
        liteca_enabled=True, liteca_order=order, liteca_warmup_steps=2,
        liteca_refresh_interval=refresh, liteca_min_steps=1, liteca_cache_dtype="fp32",
        liteca_verbose=False, liteca_log_stats=True,
    )
    modules = types.ModuleType("modules")
    modules.shared = types.SimpleNamespace(opts=opts)
    sys.modules["modules"] = modules

    class WanAttentionBlock(torch.nn.Module):
        calls = 0

        def forward(self, x, e=None, freqs=None, context=None,
                    context_img_len=257, transformer_options=None):
            WanAttentionBlock.calls += 1
            assert transformer_options is not None, "transformer_options must reach the block"
            t = float(transformer_options["sigmas"].reshape(-1)[0])
            return x + torch.full_like(x, t * 1e-3) / N_BLOCKS

    backend = types.ModuleType("backend")
    nn = types.ModuleType("backend.nn")
    wan = types.ModuleType("backend.nn.wan")
    wan.WanAttentionBlock = WanAttentionBlock
    nn.wan = wan
    backend.nn = nn
    sys.modules["backend"] = backend
    sys.modules["backend.nn"] = nn
    sys.modules["backend.nn.wan"] = wan
    return WanAttentionBlock, modules


def drive(WanAttentionBlock, n_steps=N_STEPS):
    blocks = [WanAttentionBlock() for _ in range(N_BLOCKS)]
    out = []
    for i in range(n_steps):
        t = 1000.0 - i * (1000.0 / (n_steps + 1))
        h = torch.zeros(SHAPE, dtype=torch.float32)
        for j, blk in enumerate(blocks):
            to = {"sigmas": torch.tensor([t], dtype=torch.float32), "block_index": j,
                  "total_blocks": N_BLOCKS}
            h = blk(h, e=None, freqs=None, context=None, transformer_options=to)
        out.append(h)
    return out


def main():
    ok = True

    os.environ["LITECA_ENABLED"] = "0"
    WanAttentionBlock, _ = make_fakes()
    installed, detail = patch.install(forge_log=lambda m: None)
    print(f"install: {installed} {detail}")
    if not installed:
        return 1
    ref = drive(WanAttentionBlock)
    print(f"reference: {len(ref)} steps, final h[0,0,0]={float(ref[-1].flatten()[0]):.6f}")

    # ---- cached run, refresh 3
    os.environ["LITECA_ENABLED"] = "1"
    os.environ["LITECA_REFRESH"] = "3"
    os.environ.pop("LITECA_ORDER", None)
    os.environ.pop("LITECA_WARMUP", None)
    os.environ.pop("LITECA_MIN_STEPS", None)
    WanAttentionBlock.calls = 0
    got = drive(WanAttentionBlock)
    cached_calls = WanAttentionBlock.calls
    rt = patch.runtime()
    print(f"cached: {rt.stats.summary()}")
    max_err = max(float((a - b).abs().max()) for a, b in zip(ref, got))
    print(f"max|err| vs reference over {len(ref)} steps: {max_err:.3e}")
    if max_err > 1e-5:
        print("  FAIL cached output diverges from reference on a linear trajectory")
        ok = False
    if rt.stats.skipped == 0:
        print("  FAIL nothing was skipped")
        ok = False
    if rt.stats.full + rt.stats.skipped != N_STEPS:
        print(f"  FAIL call accounting full={rt.stats.full} skipped={rt.stats.skipped} != {N_STEPS}")
        ok = False

    expected_max = N_BLOCKS * N_STEPS
    print(f"block forward calls: cached={cached_calls} vs max {expected_max} "
          f"(expected {rt.stats.full * N_BLOCKS} + {rt.stats.skipped} block-0 adds)")
    if cached_calls >= expected_max:
        print("  FAIL cached run did not skip any block calls")
        ok = False

    # ---- disabled path must be bit-identical
    os.environ["LITECA_ENABLED"] = "0"
    WanAttentionBlock.calls = 0
    off = drive(WanAttentionBlock)
    if any(float((a - b).abs().max()) != 0.0 for a, b in zip(ref, off)):
        print("  FAIL disabled path is not bit-identical")
        ok = False
    else:
        print("disabled path: bit-identical to reference")

    print("\nSELFTEST-WAN-PATCH", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
