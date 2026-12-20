# SPDX-License-Identifier: Apache-2.0
"""LiteCa residual caching for Wan (Wan 2.1 / 2.2 DiT) in Forge Neo.

The only touch on Forge internals: wrap `backend.nn.wan.WanAttentionBlock.forward`.

`WanModel.forward_orig` already threads `transformer_options` into every block
and stamps `transformer_options["block_index"] = i` before each call, so block 0
is known without relying on module identity (a weight reload or a refiner swap
replaces the model object). `transformer_options["sigmas"]` — set in
`backend/sampling/sampling_function.py` — is the live timestep.

Full steps call the original forward untouched, so uncached output is
bit-identical to stock Forge. A skipped step adds the forecast residual at
block 0 and returns the input unchanged for every later block.
"""

from __future__ import annotations

import functools
import inspect
import os

from liteca_anima import config as config_mod
from liteca_anima.runtime import FULL, CacheRuntime

#: Verbose tracing of the wrapper itself (env-gated: LITECA_WAN_DEBUG=1).
_DEBUG = os.environ.get("LITECA_WAN_DEBUG", "").lower() not in ("", "0", "false", "no", "off")

_STATE: dict = {
    "runtime": None,
    "orig": None,
    "installed": False,
    "log": print,
    "checkpoint": None,
}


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


def _checkpoint_key() -> str | None:
    try:
        from modules import shared

        return str(shared.sd_model.sd_checkpoint_info.filename)
    except Exception:
        return None


def _maybe_finish(rt, options, index) -> None:
    """Log the run summary right after the last block of the last step."""
    try:
        if index is None:
            return
        total_blocks = options.get("total_blocks")
        total_steps = rt.total_steps_hint
        if (total_blocks and int(index) == int(total_blocks) - 1 and total_steps
                and rt.step + 1 >= total_steps and rt.stats.calls):
            rt.finish("run complete")
    except Exception:
        pass


def _runtime() -> CacheRuntime | None:
    try:
        from modules import shared
    except Exception:
        return None
    cfg = config_mod.from_opts(shared.opts)
    if not cfg.skipping:
        return None
    ckpt = _checkpoint_key()
    rt = _STATE["runtime"]
    stale = rt is None or rt.cfg != cfg or (
        ckpt is not None and _STATE["checkpoint"] not in (None, ckpt)
    )
    if stale:
        if rt is not None and rt.stats.calls:
            rt.finish("config or checkpoint changed")
        rt = CacheRuntime(cfg, log=log)
        _STATE["runtime"] = rt
        _STATE["checkpoint"] = ckpt
        if cfg.verbose:
            log(f"[LiteCa] wan runtime ready: order={cfg.order} warmup={cfg.warmup_steps} "
                f"refresh={cfg.refresh_interval} min_steps={cfg.min_steps} dtype={cfg.cache_dtype}")
    return rt


def install(forge_log=None) -> tuple[bool, str]:
    """Patch `WanAttentionBlock.forward` once. Safe to call repeatedly."""
    if _STATE["installed"]:
        return True, "already installed"
    if forge_log is not None:
        _STATE["log"] = forge_log
    try:
        from backend.nn.wan import WanAttentionBlock
    except Exception as exc:  # pragma: no cover - only outside Forge
        return False, f"cannot import backend.nn.wan: {exc}"

    try:
        params = inspect.signature(WanAttentionBlock.forward).parameters
    except (TypeError, ValueError) as exc:
        return False, f"cannot inspect WanAttentionBlock.forward: {exc}"
    required = ("x", "e", "freqs", "context", "transformer_options")
    missing = [name for name in required if name not in params]
    if missing:
        return False, f"WanAttentionBlock.forward changed, missing {missing}"

    orig = WanAttentionBlock.forward
    _STATE["orig"] = orig

    @functools.wraps(orig)
    def forward(self, x, e=None, freqs=None, context=None,
                context_img_len=257, transformer_options=None):
        options = transformer_options if transformer_options is not None else {}
        rt = _runtime()
        t = _timestep(options) if rt is not None else None
        if _DEBUG:
            _STATE["_dbg_n"] = _STATE.get("_dbg_n", 0) + 1
            if _STATE["_dbg_n"] <= 6:
                log(f"[LiteCa-Wan-dbg] call#{_STATE['_dbg_n']} rt={'yes' if rt else 'no'} "
                    f"t={t} keys={sorted(options.keys())[:12]} "
                    f"block_index={options.get('block_index')}")
        if rt is None or t is None:
            return orig(self, x, e, freqs, context,
                        context_img_len=context_img_len, transformer_options=options)

        index = options.get("block_index")
        if index is None:
            # No block index available (unexpected): fall back to identity.
            rt.tick(t)
            is_first = rt.note_block(self)
        else:
            is_first = int(index) == 0
            if is_first:
                rt.tick(t)

        if is_first:
            rt.begin_call(t, x)
            rt.first_module = self  # lets skip_block_output recognise block 0
            if rt.mode == FULL:
                out = orig(self, x, e, freqs, context,
                           context_img_len=context_img_len, transformer_options=options)
                rt.observe(out)
                return out
            return rt.skip_block_output(self, x)

        if rt.mode == FULL:
            out = orig(self, x, e, freqs, context,
                       context_img_len=context_img_len, transformer_options=options)
            rt.observe(out)
            _maybe_finish(rt, options, index)
            return out
        _maybe_finish(rt, options, index)
        return x

    WanAttentionBlock.forward = forward
    WanAttentionBlock._liteca_patched = True
    _STATE["installed"] = True
    return True, "installed"


def runtime() -> CacheRuntime | None:
    return _STATE["runtime"]


def uninstall() -> None:
    if not _STATE["installed"]:
        return
    from backend.nn.wan import WanAttentionBlock

    if _STATE["orig"] is not None:
        WanAttentionBlock.forward = _STATE["orig"]
    WanAttentionBlock._liteca_patched = False
    _STATE.update({"installed": False, "runtime": None, "orig": None, "checkpoint": None})
