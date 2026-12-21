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
liteca_anima/patch.py      the single Anima Block.forward wrap + install validation
liteca_wan/patch.py        the same state machine wired to WanAttentionBlock.forward
scripts/liteca_anima_hook.py  Forge loader: settings, callbacks, Anima patch install
scripts/liteca_wan_hook.py    Forge loader for Wan: same settings, Wan patch install
selftest.py                CPU test of schedule/forecasting/guards, no GPU
selftest_patch.py          end-to-end wrapper test against a fake Block class
selftest_wan_patch.py      the same for a fake WanAttentionBlock (block_index + sigmas)
```

Both self-tests run on CPU with any PyTorch:

```bash
python selftest.py           # order-1 exact on a linear residual, guards fire
python selftest_patch.py     # 42 of 96 block forwards, disabled path bit-identical
python selftest_wan_patch.py # Wan: block_index path, same accounting
```

## Wan (Wan 2.1 / 2.2) support

`liteca_wan/patch.py` wraps `backend.nn.wan.WanAttentionBlock.forward` with the
same rank-0 residual cache. It uses only the shared `liteca_*` settings and
reuses `liteca_anima.runtime` unchanged — only the block class differs.

Two Forge-internal details the Wan path relies on, both verified in the
`neo` tree:

* `WanModel.forward_orig` stamps `transformer_options["block_index"] = i`
  before each block; `WanAttentionBlock.forward` receives `transformer_options`
  as a keyword. Block 0 is therefore known even when a weight reload or a
  refiner swap replaces the model object.
* `transformer_options["sigmas"]` is the live timestep
  (`backend/sampling/sampling_function.py:274`).

Measured gate rank on Wan 2.2 I2V A14B (40 blocks, dim 5120, both experts,
per-channel SVD over blocks x timesteps, t = sigma*1000):

| expert | gate | rank 1 | rank 2 | rank 3 |
| --- | --- | --- | --- | --- |
| high noise | e2 attn out | 99.23 % | 99.90 % | 99.96 % |
| high noise | e5 ffn out | 99.53 % | 99.94 % | 99.97 % |
| low noise | e2 attn out | 98.70 % | 99.88 % | 99.97 % |
| low noise | e5 ffn out | 99.01 % | 99.91 % | 99.98 % |

Rank 1 holds >= 98.7 % on both experts — the same as Anima's 98.6 % — so the
K=0 (residual only) design carries over with no rank increase.

### Measured on a Colab T4 (Wan 2.2 I2V A14B Q4_K_M, 512x320, 9 frames)

Headline: **sampling 109 s -> 67 s (1.63x) at 20 steps**, **66 s -> 46 s (1.43x)
at 12 steps**, with the defaults (`order 1, warmup 3, refresh 2, fp32`).
Everything is one high-noise expert, Euler/Simple, CFG 1.0, seed 1234; each leg
is a fresh Forge process, so no model is cached between legs.

| run | steps | sampling | wall | PSNR vs baseline | mean abs err |
| --- | --- | --- | --- | --- | --- |
| baseline | 12 | 66 s | 148.2 s | — | — |
| cached (defaults) | 12 | 46 s | 128.6 s | 38.20 dB (min 33.36) | 2.68/255 |
| baseline | 20 | 109 s | 192.3 s | — | — |
| cached (defaults) | 20 | 67 s | 150.2 s | 39.96 dB (min 35.92) | 2.32/255 |

Notes on those numbers:

* the speedup is in the denoising loop only. Wall time additionally contains
  model load, text encode and VAE decode, which the cache does not touch — so
  the end-to-end gain is smaller than the sampling gain (192.3 -> 150.2 s).
* the run summary line is `[LiteCa] run#1 calls=12 full=8 skipped=4 (33% skipped)`
  — 4 of 12 steps skipped at refresh 2 with warmup 3.
* the baseline is deterministic across fresh processes: two baseline runs
  compared bit-identical (MAE 0.0), so the cache's diff is real signal, not
  sampling noise.
* error sits on high-gradient pixels (orb rim, bar edge) and is a slight
  brightening (mean channel delta ~ +2 to +3 of 255), not a structural change.
  An 8x8 block-mean (structure-only) PSNR matches the full-image PSNR.
* `refresh 3` (measured with warmup 2) is faster still — 117.2 s wall at 12
  steps — but drops to PSNR 29.4, visibly noisier in the diff, so it is not the
  default.

The defaults were chosen from this sweep: `refresh 2 + warmup 3` keeps PSNR
near 40 dB at 20 steps, skipping 4 of 12 steps (33 %) at 12 steps.

### Bigger quants: Q5_K_M fits a T4 (measured on Kaggle T4x2)

Q5_K_M HighNoise is 10.79 GB (10,792,055,296 B) versus 9.65 GB for Q4_K_M.
It loads and runs on a 14.9 GB T4 — same config as above, 9 frames, 12 steps:

* peak VRAM **14,169 MiB** (baseline), 12,843 MiB (cached)
* sampling **53 s -> 39 s** (1.36x) with LiteCa; PSNR 37.98 dB (min 33.52), MAE 2.65/255
* `[LiteCa] run#1 calls=12 full=8 skipped=4 (33% skipped)` — the cache engaged

(Wall time 167.5 s -> 58.8 s overstates the gain: the baseline leg was the first
request in that process and paid the model load. Compare the sampling numbers.)

Q5_K_M is the practical ceiling on a T4. Q6_K is 12.0 GB (+1.2 GB) and is not
expected to fit next to decode; Q8_0 is 15.4 GB, larger than the card.

Those runs were on a Kaggle T4x2 machine (32 GB host RAM). On a 12.9 GB Colab
T4, anything at or above Q4_K_M gets SIGKILLed at VAE decode past ~9 frames —
the decode spills to host RAM, not VRAM, so 16 GB of VRAM alone is not enough
to make larger frames safe.

On a Wan 2.2 GGUF the block forward is only part of the cost: the text encoder
and the VAE are outside the cached block stack. The cache skips the 40-block
DiT loop, which is the bulk of the per-step time.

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
