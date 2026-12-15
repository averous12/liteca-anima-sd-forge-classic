# SPDX-License-Identifier: Apache-2.0
"""Forge Neo load hook for LiteCa-Anima.

Loaded as `extensions/liteca-anima/scripts/liteca_anima_hook.py`. Everything of
substance lives in the sibling `liteca_anima/` package, which this file puts on
`sys.path` before importing.
"""

import os
import sys
import traceback

_EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _EXT_ROOT not in sys.path:
    sys.path.insert(0, _EXT_ROOT)

import gradio as gr

from modules import script_callbacks, shared

from liteca_anima import VERSION, patch
from liteca_anima import config as config_mod

SECTION = ("liteca_anima", "LiteCa Anima Cache")


def _log(message: str) -> None:
    print(message, flush=True)


def _ensure_patched() -> None:
    ok, detail = patch.install(forge_log=_log)
    _log(f"[LiteCa] patch {detail}")


def on_ui_settings():
    opt = shared.OptionInfo
    shared.opts.add_option("liteca_enabled", opt(
        True, "Enable residual feature caching",
        gr.Checkbox, {}, section=SECTION,
        comment_before=f"LiteCa Anima {VERSION}: reuse AdaLN-gated block residuals on skipped steps.",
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


def on_cfg_denoiser(params):
    try:
        if not getattr(patch, "_STATE", {}).get("installed", False):
            _ensure_patched()
        # Forge rebuilds opts.data from the saved config after extensions load, so
        # freshly added options exist as labels but are missing from the dict that
        # /sdapi/v1/options returns. Re-seed them on the first generation.
        try:
            opts = shared.opts
            for key, label in list(opts.data_labels.items()):
                if key.startswith("liteca_") and key not in opts.data:
                    opts.data[key] = getattr(opts, key, label.default)
        except Exception:
            pass
        rt = patch.runtime()
        if rt is not None:
            rt.set_total_steps(getattr(params, "total_sampling_steps", None))
    except Exception:
        _log("[LiteCa] cfg_denoiser error:\n" + traceback.format_exc())


try:
    _ensure_patched()
except Exception:
    _log("[LiteCa] deferred patch install:\n" + traceback.format_exc())

script_callbacks.on_ui_settings(on_ui_settings)
script_callbacks.on_cfg_denoiser(on_cfg_denoiser)

# Forge creates the settings UI on a path that does not always run extension
# callbacks in headless launches, so register the options immediately too.
try:
    if not hasattr(shared.opts, "liteca_enabled"):
        on_ui_settings()
        _log("[LiteCa] settings registered at import")
except Exception:
    _log("[LiteCa] import-time settings registration failed:\n" + traceback.format_exc())

_log(f"[LiteCa] hook loaded v{VERSION} from {_EXT_ROOT}")
