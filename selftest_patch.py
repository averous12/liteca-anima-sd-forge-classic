# SPDX-License-Identifier: Apache-2.0
"""End-to-end CPU test of patch.py with a fake `backend.nn.anima.Block`.

Installs fake `backend` / `modules` packages, lets the real `patch.install()`
wrap the fake Block class, then drives an Anima-shaped block loop and compares
cached runs against the uncached reference.
"""

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from liteca_anima import patch  # noqa: E402

SHAPE = (2, 1, 4, 4, 8)
N_BLOCKS = 6
N_STEPS = 16


def make_fakes(order=1, refresh=3):
    # --- fake modules.shared.opts
    opts = types.SimpleNamespace(
        liteca_enabled=True, liteca_order=order, liteca_warmup_steps=2,
        liteca_refresh_interval=refresh, liteca_min_steps=1, liteca_cache_dtype="fp32",
        liteca_verbose=False, liteca_log_stats=True,
    )
    modules = types.ModuleType("modules")
    modules.shared = types.SimpleNamespace(opts=opts)
    sys.modules["modules"] = modules

    # --- fake backend.nn.anima.Block: each block adds residual/N_BLOCKS
    class Block(torch.nn.Module):
        adaln_modulation_self_attn = None
        adaln_modulation_cross_attn = None
        adaln_modulation_mlp = None
        self_attn = None
        cross_attn = None
        mlp = None
        calls = 0

        def forward(self, x_B_T_H_W_D, emb_B_T_D, crossattn_emb, rope_emb_L_1_1_D=None,
                    adaln_lora_B_T_3D=None, extra_per_block_pos_emb=None, transformer_options=None):
            Block.calls += 1
            assert transformer_options is not None, "sigmas must reach the block"
            t = float(transformer_options["sigmas"].reshape(-1)[0])
            return x_B_T_H_W_D + torch.full_like(x_B_T_H_W_D, t * 1e-3) / N_BLOCKS

    backend = types.ModuleType("backend")
    nn = types.ModuleType("backend.nn")
    anima = types.ModuleType("backend.nn.anima")
    anima.Block = Block
    nn.anima = anima
    backend.nn = nn
    sys.modules["backend"] = backend
    sys.modules["backend.nn"] = nn
    sys.modules["backend.nn.anima"] = anima
    return Block, modules


def drive(Block, n_steps=N_STEPS):
    """Anima holds one module instance per block, reused across all steps."""
    blocks = [Block() for _ in range(N_BLOCKS)]
    out = []
    for i in range(n_steps):
        t = 1000.0 - i * (1000.0 / (n_steps + 1))
        h = torch.zeros(SHAPE, dtype=torch.float32)
        to = {"sigmas": torch.tensor([t, t], dtype=torch.float32)}
        for blk in blocks:
            h = blk(h, None, None, transformer_options=to)
        out.append(h)
    return out


def main():
    ok = True

    # reference: cache disabled via env override
    os.environ["LITECA_ENABLED"] = "0"
    Block, _ = make_fakes()
    ok_install, detail = patch.install(forge_log=lambda m: None)
    print(f"install: {ok_install} {detail}")
    if not ok_install:
        return 1
    ref = drive(Block)
    print(f"reference: {len(ref)} steps, final h[0,0,0,0,0]={float(ref[-1].flatten()[0]):.6f}")

    # cached run, refresh 3
    os.environ["LITECA_ENABLED"] = "1"
    os.environ["LITECA_REFRESH"] = "3"
    Block.calls = 0
    got = drive(Block)
    cached_calls = Block.calls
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

    # cache disabled again must be bit-identical to the reference
    os.environ["LITECA_ENABLED"] = "0"
    Block.calls = 0
    off = drive(Block)
    if any(float((a - b).abs().max()) != 0.0 for a, b in zip(ref, off)):
        print("  FAIL disabled path is not bit-identical")
        ok = False
    else:
        print("disabled path: bit-identical to reference")

    # the fake block's own counter proves the stack really was skipped
    expected_max = N_BLOCKS * N_STEPS
    print(f"block forward calls: cached={cached_calls} vs max {expected_max} "
          f"(expected {rt.stats.full * N_BLOCKS})")
    if cached_calls >= expected_max:
        print("  FAIL cached run did not skip any block calls")
        ok = False
    print("\nSELFTEST-PATCH", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
