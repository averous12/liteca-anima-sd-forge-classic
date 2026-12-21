# SPDX-License-Identifier: Apache-2.0
"""Settings for LiteCa-Anima: Forge opts + environment overrides.

Environment overrides exist so a headless test can drive the cache through the
HTTP API without touching the UI or config.json::

    LITECA_ENABLED=0 LITECA_REFRESH=3 LITECA_ORDER=1 LITECA_VERBOSE=1
"""

from __future__ import annotations

import os
from dataclasses import dataclass

ENV_PREFIX = "LITECA_"


def _env(name: str, cast, default):
    raw = os.environ.get(ENV_PREFIX + name)
    if raw is None or raw == "":
        return default
    try:
        return cast(raw)
    except (TypeError, ValueError):
        return default


def _as_bool(value: str) -> bool:
    return str(value).strip().lower() not in ("0", "false", "no", "off", "")


@dataclass(frozen=True)
class CacheConfig:
    """One denoising run's cache policy."""

    enabled: bool = True
    # 0 = reuse newest anchor, 1 = linear (Taylor order 1), 2 = quadratic.
    order: int = 1
    # Steps that always run fully before any skipping starts.
    warmup_steps: int = 3
    # 1 full step out of every `refresh_interval` steps after warmup.
    # Default 2: measured safe when a reference image or the RGBA LoRA is active
    # (refresh 3 flattens fabric detail and reshapes the alpha silhouette).
    refresh_interval: int = 2
    # Runs shorter than this never skip (caching hurts low-step samplers).
    min_steps: int = 8
    # "fp32" | "fp16" | "bf16" for the cached residual.
    cache_dtype: str = "fp32"
    verbose: bool = False
    log_stats: bool = True

    @property
    def needed_anchors(self) -> int:
        return max(1, min(int(self.order) + 1, 3))

    @property
    def skipping(self) -> bool:
        return self.enabled and self.refresh_interval > 1


DEFAULT = CacheConfig()


def from_opts(opts) -> CacheConfig:
    """Read Forge's shared.opts (missing attributes fall back to defaults)."""
    base = CacheConfig(
        enabled=bool(getattr(opts, "liteca_enabled", DEFAULT.enabled)),
        order=int(getattr(opts, "liteca_order", DEFAULT.order)),
        warmup_steps=int(getattr(opts, "liteca_warmup_steps", DEFAULT.warmup_steps)),
        refresh_interval=int(getattr(opts, "liteca_refresh_interval", DEFAULT.refresh_interval)),
        min_steps=int(getattr(opts, "liteca_min_steps", DEFAULT.min_steps)),
        cache_dtype=str(getattr(opts, "liteca_cache_dtype", DEFAULT.cache_dtype)),
        verbose=bool(getattr(opts, "liteca_verbose", DEFAULT.verbose)),
        log_stats=bool(getattr(opts, "liteca_log_stats", DEFAULT.log_stats)),
    )
    return _apply_file(apply_env(base))


def apply_env(cfg: CacheConfig) -> CacheConfig:
    order = _env("ORDER", int, cfg.order)
    refresh = _env("REFRESH", int, cfg.refresh_interval)
    warmup = _env("WARMUP", int, cfg.warmup_steps)
    min_steps = _env("MIN_STEPS", int, cfg.min_steps)
    enabled = _env("ENABLED", _as_bool, cfg.enabled)
    verbose = _env("VERBOSE", _as_bool, cfg.verbose)
    dtype = _env("CACHE_DTYPE", str, cfg.cache_dtype)
    return CacheConfig(
        enabled=enabled,
        order=max(0, min(order, 2)),
        warmup_steps=max(0, warmup),
        refresh_interval=max(1, refresh),
        min_steps=max(1, min_steps),
        cache_dtype=dtype if dtype in ("fp32", "fp16", "bf16") else "fp32",
        verbose=verbose,
        log_stats=cfg.log_stats,
    )


def _default_config_path() -> str:
    """JSON control file next to the extension (works on any host).

    Falls back to the old `/content/liteca.json` location when that exists, so
    an existing Colab setup keeps its file.
    """
    legacy = "/content/liteca.json"
    if os.path.exists(legacy):
        return legacy
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "liteca.json")


CONFIG_PATH = os.environ.get("LITECA_CONFIG") or _default_config_path()
_FILE_CACHE: dict = {"mtime": None, "values": {}}


def _file_values() -> dict:
    """Live overrides from a JSON file, re-read when its mtime changes.

    Forge's UI settings callback does not fire in every headless launch, so a
    file is the one control surface that always works over the HTTP API.
    """
    path = CONFIG_PATH
    try:
        mtime = os.stat(path).st_mtime
    except OSError:
        if _FILE_CACHE["mtime"] is not None:
            _FILE_CACHE.update({"mtime": None, "values": {}})
        return {}
    if _FILE_CACHE["mtime"] != mtime:
        try:
            import json

            with open(path, encoding="utf-8") as fh:
                values = json.load(fh)
            _FILE_CACHE["values"] = values if isinstance(values, dict) else {}
        except (OSError, ValueError):
            _FILE_CACHE["values"] = {}
        _FILE_CACHE["mtime"] = mtime
    return _FILE_CACHE["values"]


def _apply_file(cfg: CacheConfig) -> CacheConfig:
    values = _file_values()
    if not values:
        return cfg

    def pick(node_key, current, cast):
        if node_key not in values:
            return current
        try:
            return cast(values[node_key])
        except (TypeError, ValueError):
            return current

    dtype = str(pick("cache_dtype", cfg.cache_dtype, str))
    return CacheConfig(
        enabled=pick("enabled", cfg.enabled, _as_bool),
        order=max(0, min(int(pick("order", cfg.order, int)), 2)),
        warmup_steps=max(0, int(pick("warmup_steps", cfg.warmup_steps, int))),
        refresh_interval=max(1, int(pick("refresh_interval", cfg.refresh_interval, int))),
        min_steps=max(1, int(pick("min_steps", cfg.min_steps, int))),
        cache_dtype=dtype if dtype in ("fp32", "fp16", "bf16") else cfg.cache_dtype,
        verbose=pick("verbose", cfg.verbose, _as_bool),
        log_stats=cfg.log_stats,
    )


def enabled_by_env() -> bool | None:
    """Tri-state for callers that need 'explicitly off' distinct from 'default'."""
    raw = os.environ.get(ENV_PREFIX + "ENABLED")
    if raw is None or raw == "":
        return None
    return _as_bool(raw)
