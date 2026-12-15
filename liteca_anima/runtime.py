# SPDX-License-Identifier: Apache-2.0
"""Per-run cache state: anchor bookkeeping, residual capture, forecasting.

Driven entirely from inside `Block.forward`, so it needs no sampler hooks: the
first block module seen in a run is block 0, the last output of a full call is
the loop's `h_out`, and `h_out - h_in` is the residual `sum_l g_l(t) * f_l(t)`.

Tensor ops only (no `import torch`) so the state machine is unit-testable with
plain objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import schedule
from .config import CacheConfig

FULL = "full"
SKIP = "skip"

_T_EPS = 1e-3


def _numel_bytes(t) -> int:
    try:
        return int(t.numel()) * int(t.element_size())
    except AttributeError:
        return 0


@dataclass
class RunStats:
    run_id: int = 0
    calls: int = 0
    full: int = 0
    skipped: int = 0
    cached_bytes: int = 0
    t_first: float = 0.0
    t_last: float = 0.0
    max_abs_pred_error: float = 0.0
    anchors_t: list = field(default_factory=list)

    def summary(self) -> str:
        pct = 100.0 * self.skipped / max(self.calls, 1)
        mib = self.cached_bytes / (1024 * 1024)
        return (
            f"run#{self.run_id} calls={self.calls} full={self.full} skipped={self.skipped} "
            f"({pct:.0f}% skipped) cache={mib:.0f}MiB t={self.t_first:.0f}->{self.t_last:.0f}"
        )


class CacheRuntime:
    """One denoising run. Recreated whenever the config changes."""

    def __init__(self, cfg: CacheConfig, log=print):
        self.cfg = cfg
        self.log = log
        self.run_id = 1
        self.stats = RunStats(run_id=self.run_id)
        self.total_steps_hint: int | None = None
        self.disabled_reason: str | None = None
        self._hard_reset()

    # ---------------------------------------------------------------- state

    def _hard_reset(self) -> None:
        self.first_module = None
        self.mode = FULL
        self.step = -1
        self.t_last = None
        self.block_i = 0
        self.anchors: list[tuple[float, object]] = []
        self.h_in = None
        self.h_last = None
        self.call_t: float | None = None
        self.call_t_float: float = 0.0
        self.pending = None
        self.skip_delta = None

    def set_total_steps(self, total: int | None) -> None:
        if total and total > 0:
            self.total_steps_hint = int(total)

    # --------------------------------------------------------------- intake

    def tick(self, t: float) -> None:
        """Called at the top of each block call; starts a new run on t increase."""
        if self.t_last is not None and t > self.t_last + _T_EPS:
            self.start_new_run(reason="t increased")
        self.t_last = t

    def start_new_run(self, reason: str = "") -> None:
        if self.stats.calls and self.cfg.log_stats:
            self.log(f"[LiteCa] {self.stats.summary()} ({reason})")
        self.run_id += 1
        self.stats = RunStats(run_id=self.run_id)
        self.total_steps_hint = None
        self.disabled_reason = None
        self._hard_reset()

    def note_block(self, module) -> bool:
        """Returns True when `module` is the first block of the current call."""
        if self.first_module is None:
            self.first_module = module
        if module is self.first_module:
            self.block_i = 0
            return True
        self.block_i += 1
        return False

    def begin_call(self, t: float, x_in) -> None:
        """At block 0: finalize the previous call, then decide full vs skip."""
        self.step += 1
        self.call_t = t
        self.call_t_float = float(t)

        if self.total_steps_hint and self.step >= self.total_steps_hint:
            # More model calls than steps: a second-order sampler evaluates twice
            # per step, so the anchor schedule no longer lines up. Go all-full.
            # Deliberately does NOT reset the run: clearing `first_module` here
            # would make the next block look like block 0 of a new call.
            if self.disabled_reason is None:
                self.disabled_reason = "second-order sampler (more calls than steps)"
                if self.cfg.log_stats:
                    self.log(f"[LiteCa] {self.stats.summary()} -> {self.disabled_reason}; "
                             f"running all steps full")
            self.step = 0
            self.call_t = t

        self._finalize_previous()

        # Callback-free second-order guard: a sampler that evaluates the model
        # twice at the same sigma desynchronises the anchor schedule, so go
        # all-full instead of guessing. Works even when Forge never fires
        # `on_cfg_denoiser`, which its Anima path does not.
        prev_t = getattr(self, "prev_call_t", None)
        if prev_t is not None and abs(float(t) - prev_t) < _T_EPS and self.stats.calls:
            if self.disabled_reason is None:
                self.disabled_reason = "repeat call at same timestep (second-order sampler)"
                if self.cfg.log_stats:
                    self.log(f"[LiteCa] {self.disabled_reason}; running all steps full")
        self.prev_call_t = float(t)

        if self.stats.calls == 0:
            self.stats.t_first = float(t)

        anchor = schedule.is_anchor(
            self.step,
            len(self.anchors),
            self.cfg.needed_anchors,
            self.cfg.warmup_steps,
            self.cfg.refresh_interval,
        )
        if self.total_steps_hint and self.total_steps_hint < self.cfg.min_steps:
            anchor = True
        if self.disabled_reason is not None:
            anchor = True

        if anchor:
            self.mode = FULL
            self.h_in = x_in
            self.h_last = None
            self.pending = {"t": float(t), "h_in": x_in}
            self.skip_delta = None
            self.stats.full += 1
        else:
            self.mode = SKIP
            self.pending = None
            self.skip_delta = self.predict()

        self.stats.calls += 1

    def observe(self, out) -> None:
        if self.mode == FULL:
            self.h_last = out

    # ------------------------------------------------------------- forecast

    def _finalize_previous(self) -> None:
        pend, h_last = self.pending, self.h_last
        self.pending = None
        self.h_last = None
        if pend is None or h_last is None or pend["h_in"] is None:
            return
        if tuple(getattr(h_last, "shape", ())) != tuple(getattr(pend["h_in"], "shape", ())):
            self.disabled_reason = "residual shape changed"
            return
        residual = h_last - pend["h_in"]
        keep = self.cfg.needed_anchors
        self.anchors.append((pend["t"], residual))
        if len(self.anchors) > keep:
            self.anchors = self.anchors[-keep:]
        self.stats.anchors_t.append(round(pend["t"], 1))
        self.stats.cached_bytes = sum(_numel_bytes(r) for _, r in self.anchors)

    def predict(self):
        """Extrapolate the residual to the current timestep, or None."""
        if not self.anchors:
            return None
        n = min(len(self.anchors), self.cfg.needed_anchors)
        window = self.anchors[-n:]
        ts = [a[0] for a in window]
        weights = schedule.lagrange_weights(ts, self.call_t_float)
        if weights is None:
            weights = [0.0] * (n - 1) + [1.0]
        out = None
        for w, (_, residual) in zip(weights, window):
            term = residual if abs(w - 1.0) < 1e-12 else residual * w
            out = term if out is None else out + term
        if out is None:
            return None
        self.stats.skipped += 1
        if self.cfg.verbose:
            self.log(
                f"[LiteCa] step {self.step} skip t={self.call_t_float:.0f} "
                f"anchors={[round(x, 1) for x in ts]} weights={[round(w, 3) for w in weights]}"
            )
        return out

    # -------------------------------------------------------------- skipping

    def skip_block_output(self, module, x):
        """Identity for every block except the first, which adds the prediction."""
        if self.skip_delta is None or module is not self.first_module:
            return x
        delta = self.skip_delta
        return x + delta if delta.dtype == x.dtype else x + delta.to(x.dtype)

    def finish(self, reason: str = "end") -> None:
        if self.cfg.log_stats and self.stats.calls:
            self.log(f"[LiteCa] {self.stats.summary()} ({reason})")
            self.stats = RunStats(run_id=self.run_id)
