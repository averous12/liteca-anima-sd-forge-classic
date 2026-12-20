# SPDX-License-Identifier: Apache-2.0
"""Forge Neo load hook for LiteCa-Wan.

Loaded as `extensions/liteca-anima/scripts/liteca_wan_hook.py` (same extension
directory, so one install covers both architectures). Patches
`backend.nn.wan.WanAttentionBlock.forward` and reuses the shared
`liteca_*` settings — the Anima hook in the sibling module registers them, so
this file only registers them if it is loaded on its own.
"""

import os
import sys
import traceback

_EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _EXT_ROOT not in sys.path:
    sys.path.insert(0, _EXT_ROOT)

import gradio as gr

from modules import script_callbacks, shared

from liteca_wan import VERSION, patch
from liteca_anima import config as config_mod

SECTION = ("liteca_anima", "LiteCa Anima Cache")


def _log(message: str) -> None:
    print(message, flush=True)


_DEBUG = os.environ.get("LITECA_WAN_DEBUG", "").lower() not in ("", "0", "false", "no", "off")


def _debug_on() -> bool:
    return _DEBUG


def _ensure_patched() -> None:
    ok, detail = patch.install(forge_log=_log)
    _log(f"[LiteCa-Wan] patch {detail}")


def _register_options_if_missing() -> None:
    if hasattr(shared.opts, "liteca_enabled"):
        return
    opt = shared.OptionInfo
    shared.opts.add_option("liteca_enabled", opt(
        True, "Enable residual feature caching",
        gr.Checkbox, {}, section=SECTION,
        comment_before=f"LiteCa {VERSION}: reuse AdaLN-gated block residuals on skipped steps.",
    ))
    shared.opts.add_option("liteca_order", opt(
        1, "Forecaster order (0 reuse, 1 linear, 2 quadratic)",
        gr.Dropdown, {"choices": [0, 1, 2]}, section=SECTION,
    ))
    shared.opts.add_option("liteca_warmup_steps", opt(
        3, "Warmup steps (always full)",
        gr.Slider, {"minimum": 0, "maximum": 10, "step": 1}, section=SECTION,
    ))
    shared.opts.add_option("liteca_refresh_interval", opt(
        2, "Refresh interval (1 full step out of N; 1 disables skipping)",
        gr.Slider, {"minimum": 1, "maximum": 8, "step": 1}, section=SECTION,
    ))
    shared.opts.add_option("liteca_min_steps", opt(
        8, "Do not skip runs shorter than this many steps",
        gr.Slider, {"minimum": 1, "maximum": 100, "step": 1}, section=SECTION,
    ))
    shared.opts.add_option("liteca_cache_dtype", opt(
        "fp32", "Cached residual precision",
        gr.Dropdown, {"choices": ["fp32", "fp16", "bf16"]}, section=SECTION,
    ))
    shared.opts.add_option("liteca_verbose", opt(
        False, "Log every skip decision",
        gr.Checkbox, {}, section=SECTION,
    ))
    shared.opts.add_option("liteca_log_stats", opt(
        True, "Log one summary line per run",
        gr.Checkbox, {}, section=SECTION,
    ))


def on_ui_settings():
    _register_options_if_missing()


def on_cfg_denoiser(params):
    try:
        if not getattr(patch, "_STATE", {}).get("installed", False):
            _ensure_patched()
        try:
            opts = shared.opts
            for key, label in list(opts.data_labels.items()):
                if key.startswith("liteca_") and key not in opts.data:
                    opts.data[key] = getattr(opts, key, label.default)
        except Exception:
            pass
        rt = patch.runtime()
        if rt is not None:
            hint = getattr(params, "total_sampling_steps", None)
            if _debug_on():
                _log(f"[LiteCa-Wan-dbg] cfg_denoiser step={getattr(params, 'sampling_step', None)} "
                     f"total={hint} rt.total={rt.total_steps_hint}")
            rt.set_total_steps(hint)
    except Exception:
        _log("[LiteCa-Wan] cfg_denoiser error:\n" + traceback.format_exc())


try:
    _ensure_patched()
except Exception:
    _log("[LiteCa-Wan] deferred patch install:\n" + traceback.format_exc())

script_callbacks.on_ui_settings(on_ui_settings)
script_callbacks.on_cfg_denoiser(on_cfg_denoiser)

try:
    _register_options_if_missing()
except Exception:
    _log("[LiteCa-Wan] import-time settings registration failed:\n" + traceback.format_exc())

_log(f"[LiteCa-Wan] hook loaded v{VERSION} from {_EXT_ROOT}")
