# LiteCa Anima Cache — Forge Neo extension

Feature-cache acceleration for **Anima** (2B / 2.9B anime DiT) running in
[Stable Diffusion WebUI Forge Classic](https://github.com/Haoming02/sd-webui-forge-classic),
branch `neo`. Training-free, no checkpoint edits, no fork of Forge: it wraps one
method on one class.

This is a **rank-0 (residual) implementation of LiteCa**, the memory-efficient
feature-caching framework from
[LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration](https://arxiv.org/abs/2612.06318)
(reference code: [samynhn/LiteCa](https://github.com/samynhn/LiteCa)). See
[Credits](#credits).

Measured on a Colab **T4**, 1024×1024, 32 steps, CFG 4.0, Euler, same seed:

| workload | uncached | cached (refresh 2) | speedup |
| --- | --- | --- | --- |
| plain text-to-image | 64.4 s | 36.5 s | 1.77× |
| RGBA LoRA (alpha preserved) | 91.3 s | — | — |
| SnapRef character reference | 100.1 s | — | — |
| SnapRef + RGBA LoRA | 136.7 s | 60.1 s | 2.28× |

At `refresh 3` the plain path reaches **2.42×** (26.8 s) and the combined
reference+alpha path **3.07×** (44.5 s) — but refresh 3 is *not* quality-safe on
the reference path, see [Choosing a refresh interval](#choosing-a-refresh-interval).

## Formulation

Anima is a Cosmos-style diffusion transformer. Every block is three AdaLN-gated
residual sub-modules (self-attention, cross-attention, MLP):

```
h_l = h_{l-1} + g_l(t) ⊙ f_l( … )
```

so the whole stack is a residual against its input:

```
h_out(t) = h_in(t) + r(t),      r(t) = Σ_l g_l(t) ⊙ f_l( · )
```

Feature caching normally stores one tensor per module (`L × 3` tensors per
anchor) because gates change per module. LiteCa replaces those with a compact
cache: because the gate trajectories are low-rank over time,
`g_l(t) ≈ ḡ_l + Σ_k b_k(t)·w_lk`, module features can be aggregated into `K+1`
tensors. This extension implements the `K = 0` case — a single cached residual
per anchor — which needs no basis and no SVD at run time.

`K = 0` is not a compromise here: the gate matrix of the shipped Anima
checkpoint was measured directly (28 blocks, D = 2048, `t = sigma × 1000`,
per-channel SVD over modules × timesteps) and **rank 1 holds 98.6 % of the gate
energy**, with rank 2 reaching 100 % for every channel. The shared `adaln_lora`
term is only ~2 % of gate magnitude, so it cannot break the assumption. On
Anima, the aggregated caches of `K ≥ 1` would refine quality, not unlock
capability. That measurement is reproducible with the checkpoint's modulation
tensors alone, on CPU, no GPU needed.

Cache size at 1024² (4096 tokens, fp32 residual, CFG batch 2): **128 MiB** for
two anchors, versus 5.2 GiB (2B) / 7.5 GiB (2.9B) for module-level caching with
a Taylor order-2 history. On a 16 GB T4 with a ~5.5 GiB working set, module-level
caching is simply not available; the compact form is.

## How the hook works

`Anima.forward` threads `transformer_options` into every block, and Forge's
sampling function puts the live timestep there as
`transformer_options["sigmas"]` — already in Anima's 1000-scale
(`PredictionDiscreteFlow.timestep(sigma) = sigma × 1000`). That is enough to
drive everything from inside `Block.forward`:

- the first block module seen in a run is block 0; at block 0 the cache
  finalises the previous call's residual (`h_out − h_in`) and decides
  full-vs-skip via `warmup_steps` / `refresh_interval`;
- a **full step** calls the original `Block.forward` untouched, so uncached
  output is bit-identical to stock Forge;
- a **skipped step** makes block 0 return `h_in + r̂(t)` and every later block
  return its input; `final_layer` still runs. The saved residual is extrapolated
  with a Lagrange (Taylor) forecaster in `t`, order 0–2.

A new run is detected when `t` increases. A sampler that evaluates the model
twice at the same timestep (Heun-style second order) is detected the same way and
falls back to all-full — correct, just not faster.

The patch is installed by wrapping `backend.nn.anima.Block.forward`, validated
against the expected signature rather than class attributes (the modulation
projections are created in `Block.__init__`). Importing the extension without
Forge available is safe: it reports a skip instead of raising.

## Install

```bash
cd <forge>/extensions
git clone https://github.com/averous12/liteca-anima-sd-forge-classic.git liteca-anima
```

Restart Forge. The extension registers its own settings section
("LiteCa Anima Cache") and patches the Anima block automatically, logging
`[LiteCa] patch installed` once the backend is importable.

No dependencies beyond Forge's own environment. Deployments driven by the
`afp` Colab launcher install it during provisioning and ship a config file with
`refresh_interval: 2`.

## Configuration

Three equivalent control surfaces, later ones win:

1. **UI** — Settings → *LiteCa Anima Cache* (`liteca_*` options).
2. **Environment** — `LITECA_ENABLED`, `LITECA_ORDER`, `LITECA_WARMUP`,
   `LITECA_REFRESH`, `LITECA_MIN_STEPS`, `LITECA_CACHE_DTYPE`,
   `LITECA_VERBOSE`, `LITECA_CONFIG` (path override).
3. **JSON file** — `/content/liteca.json` by default, re-read on mtime change:

```json
{"enabled": true, "refresh_interval": 2, "order": 1, "warmup_steps": 3}
```

The file exists because headless Forge rebuilds `shared.opts.data` from the saved
config after extensions load: freshly added options are readable through
`getattr` but are absent from `GET /sdapi/v1/options`, so live A/B through the
options endpoint has nothing to patch. The file is the surface that always works
over the HTTP API. `config_file_control` in the measurement scripts is exactly
this path.

| option | default | meaning |
| --- | --- | --- |
| `enabled` | `true` | master switch |
| `order` | `1` | forecaster: 0 reuse, 1 linear, 2 quadratic |
| `warmup_steps` | `3` | leading steps that always run full |
| `refresh_interval` | `2` | one full step out of N after warmup; 1 disables skipping |
| `min_steps` | `8` | runs shorter than this never skip |
| `cache_dtype` | `fp32` | residual storage precision |
| `verbose` | `false` | log every skip decision |
| `log_stats` | `true` | one summary line per run |

Environment-only overrides are applied before the file, so a test can pin the
file and still be overridden by `LITECA_*`.

## Choosing a refresh interval

Measured with SnapRef + RGBA LoRA together, one real character reference, same
seed, against the uncached baseline:

| setting | time | speedup | mean \|RGB diff\| | alpha mean diff |
| --- | --- | --- | --- | --- |
| off | 136.7 s | 1.00× | — | — |
| refresh 3 | 44.5 s | 3.07× | 14.59 | 6.5 (3.1 % of pixels > 16) |
| refresh 2 | 60.1 s | 2.28× | 5.92 | 0.7 (0.7 % of pixels > 16) |

Refresh 3 flattened the vest's plaid check pattern into solid red, turned a gold
button white, clipped a sleeve emblem and reshaped the transparent window.
Refresh 2 keeps fabric, buttons and silhouette and is indistinguishable from
uncached at 1:1 scale. Hence the default of **2**; refresh 3 remains fine for
plain portraits (and is the cheapest setting there).

Same-seed evidence is committed: `docs/reference_uncached.png`,
`docs/reference_refresh3.png`, `docs/reference_refresh2.png`.

## Limitations

- **Deterministic samplers only.** Euler / res_multistep / UniPC-class samplers
  cache cleanly. Stochastic ones (ER SDE, ancestral, LCM) reuse a residual across
  a noisy trajectory and drift; second-order ones fall back to all-full.
- The forecaster is linear in `t`; strongly curved residuals degrade at large
  refresh intervals. `order: 2` needs three anchors and helps at low skip rates.
- No Test-Time Correction yet (LiteCa's λ fit at anchor steps). Adding it is the
  natural next step, together with `K ≥ 1` aggregation, and would recover
  reference/alpha fidelity at refresh 3.
- `liteca_*` settings are not listed by `GET /sdapi/v1/options` on a headless
  Forge (see Configuration); use the file or environment.
- Verified against Forge `neo 2.33.1` and Anima `aesthetic-v1.1` (int8 weights,
  separate Qwen3-0.6B text encoder, Qwen-Image VAE). A different Anima build with
  a changed block signature is refused at install time with a log line instead
  of being patched blindly.

## Repository layout

```
liteca_anima/config.py     settings dataclass, opts/env/JSON-file resolution
liteca_anima/schedule.py   anchor schedule + Lagrange weights (pure functions)
liteca_anima/runtime.py    per-run state machine: capture, forecast, skip
liteca_anima/patch.py      the single Block.forward wrap + install validation
scripts/liteca_anima_hook.py  Forge loader: settings, callbacks, patch install
selftest.py                CPU test of schedule/forecasting/guards, no GPU
selftest_patch.py          end-to-end wrapper test against a fake Block class
```

Both self-tests run on CPU with any PyTorch:

```bash
python selftest.py         # order-1 exact on a linear residual, guards fire
python selftest_patch.py   # 42 of 96 block forwards, disabled path bit-identical
```

## Credits

The method — low-rank AdaLN cache aggregation and Test-Time Correction — is from:

> **LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration**
> Mian-Heng Shan, Cheng-De Fan, Cheng-Yu Yang, Cheng-Kuan Lin, Yu-Chee Tseng,
> Yu-Lun Liu — National Yang Ming Chiao Tung University.
> arXiv [2612.06318](https://arxiv.org/abs/2612.06318) ·
> code [samynhn/LiteCa](https://github.com/samynhn/LiteCa) (Apache-2.0) ·
> [project page](https://samynhn.github.io/LiteCa/)

This repository is an independent implementation of the rank-0 case for the Anima
architecture inside Forge. It shares no code with the reference implementation;
the AdaLN low-rank measurement, the anchor/forecast mechanics and the Forge
integration were written for this model and framework. All credit for the
underlying idea and its evaluation belongs to the LiteCa authors.

Anima itself is by circlestone labs; Forge Classic by Haoming02 and the Forge
contributors. No model weights are distributed here.

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
