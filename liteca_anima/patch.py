# SPDX-License-Identifier: Apache-2.0
"""The only touch on Forge internals: wrap `backend.nn.anima.Block.forward`.

`Anima.forward` already threads `transformer_options` (which carries the live
timestep as `transformer_options["sigmas"]`) into every block, so wrapping this
one class attribute is enough to observe and skip the block stack.  Full steps
call the original method untouched, so uncached output is bit-identical to
stock Forge.
"""

from __future__ import annotations

import functools
import inspect

from . import config as config_mod
from .runtime import FULL, CacheRuntime

_STATE: dict = {"runtime": None, "orig": None, "installed": False, "log": print}


def log(message: str) -> None:
    try:
        _STATE["log"](message)
    except Exception:
        pass


def _timestep(transformer_options) -> float | None:
    sigmas = transformer_options.get("sigmas")
    if sigmas is None:
        return None
    try:
        flat = sigmas.reshape(-1) if hasattr(sigmas, "reshape") else sigmas
        return float(flat[0])
    except (TypeError, IndexError, ValueError):
        return None


def _runtime() -> CacheRuntime | None:
    try:
        from modules import shared
    except Exception:
        return None
    cfg = config_mod.from_opts(shared.opts)
    if not cfg.skipping:
        return None
    rt = _STATE["runtime"]
    if rt is None or rt.cfg != cfg:
        if rt is not None and rt.stats.calls:
            rt.finish("config changed")
        rt = CacheRuntime(cfg, log=log)
        _STATE["runtime"] = rt
        if cfg.verbose:
            log(f"[LiteCa] runtime ready: order={cfg.order} warmup={cfg.warmup_steps} "
                f"refresh={cfg.refresh_interval} min_steps={cfg.min_steps} dtype={cfg.cache_dtype}")
    return rt


def install(forge_log=None) -> tuple[bool, str]:
    """Patch once. Safe to call repeatedly."""
    if _STATE["installed"]:
        return True, "already installed"
    if forge_log is not None:
        _STATE["log"] = forge_log
    try:
        from backend.nn.anima import Block
    except Exception as exc:  # pragma: no cover - only when run outside Forge
        return False, f"cannot import backend.nn.anima: {exc}"

    # The modulation projections are instance attributes (`Block.__init__`), so
    # hasattr(Block, ...) is always False. Verify the forward signature instead.
    try:
        params = inspect.signature(Block.forward).parameters
    except (TypeError, ValueError) as exc:
        return False, f"cannot inspect Block.forward: {exc}"
    required = ("x_B_T_H_W_D", "emb_B_T_D", "crossattn_emb", "adaln_lora_B_T_3D")
    missing = [name for name in required if name not in params]
    if missing:
        return False, f"Anima Block.forward changed, missing {missing}"

    orig = Block.forward
    _STATE["orig"] = orig

    @functools.wraps(orig)
    def forward(
        self,
        x_B_T_H_W_D,
        emb_B_T_D,
        crossattn_emb,
        rope_emb_L_1_1_D=None,
        adaln_lora_B_T_3D=None,
        extra_per_block_pos_emb=None,
        transformer_options=None,
    ):
        options = transformer_options if transformer_options is not None else {}
        rt = _runtime()
        if rt is None or extra_per_block_pos_emb is not None:
            return orig(self, x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                        rope_emb_L_1_1_D, adaln_lora_B_T_3D,
                        extra_per_block_pos_emb, options)
        t = _timestep(options)
        if t is None:
            return orig(self, x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                        rope_emb_L_1_1_D, adaln_lora_B_T_3D,
                        extra_per_block_pos_emb, options)

        rt.tick(t)
        is_first = rt.note_block(self)
        if is_first:
            rt.begin_call(t, x_B_T_H_W_D)

        if rt.mode == FULL:
            out = orig(self, x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                       rope_emb_L_1_1_D, adaln_lora_B_T_3D,
                       extra_per_block_pos_emb, options)
            rt.observe(out)
            return out

        return rt.skip_block_output(self, x_B_T_H_W_D)

    Block.forward = forward
    Block._liteca_patched = True
    _STATE["installed"] = True
    return True, "installed"


def runtime() -> CacheRuntime | None:
    return _STATE["runtime"]


def uninstall() -> None:
    if not _STATE["installed"]:
        return
    from backend.nn.anima import Block

    if _STATE["orig"] is not None:
        Block.forward = _STATE["orig"]
    Block._liteca_patched = False
    _STATE.update({"installed": False, "runtime": None, "orig": None})
