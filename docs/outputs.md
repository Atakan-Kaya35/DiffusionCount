# Outputs and logs

`runs/` and `data_cache/` are gitignored. Share checkpoints out of band, and record results in [experiment_log.md](experiment_log.md).

## Directory layout

```
runs/
├── <experiment.name>/              # scripts/train_sampler.py
│   ├── config.yaml                 # fully resolved config
│   ├── log.jsonl                   # one JSON object per logged step
│   ├── curves.png                  # loss/count/noise curves, redrawn at every preview (scripts/plot_curves.py)
│   ├── per_image.jsonl             # Method M with OWLv2: one line per training image (step, object, n, count, rank/ocnt loss, margins u_n, u_n+1)
│   ├── previews/step_<N>_<color>_<shape>.png   # Method M: step_<N>_<object>.png
│   ├── train_images/step_<N>.png, .json        # Method M: training batch + MIC cluster maps
│   ├── sampler_step<N>.pt          # every train.ckpt_every steps
│   ├── sampler_last.pt
│   ├── eval/                       # scripts/evaluate.py --ckpt (default location)
│   │   ├── metrics.json
│   │   ├── records.csv
│   │   ├── per_seed_hist.csv
│   │   └── grids/<color>_<shape>.png
│   └── eval_<benchmark>/           # scripts/evaluate.py --ckpt … --benchmark <name>
│       ├── metrics.json, records.csv
│       └── images/, manifest.jsonl # with --save-images
├── counter/                        # scripts/train_counter.py
│   ├── config.yaml, log.jsonl
│   ├── counter_best.pt             # lowest val/mae_present
│   └── counter_last.pt
├── eval_baseline/                  # scripts/evaluate.py --baseline (same files as eval/)
├── eval_baseline_<benchmark>/      # scripts/evaluate.py --baseline --benchmark <name>
└── precheck/                       # scripts/precheck.py
    ├── precheck_A_rows.csv, precheck_A_summary.csv
    ├── precheck_B_rows.csv, precheck_B_summary.csv
    └── precheck_C_rows.csv, precheck_C_summary.csv
data_cache/counter/{train,val}_<config-hash>.pt   # VAE-encoded synthetic scenes
data_cache/benchmarks/CoCoCount.json              # scripts/prepare_benchmarks.py
benchmarks/d2d_style_{small,multi,large}.jsonl    # committed D2D-style prompt sets
```

## Sampler training log (`log.jsonl`)

Each line has `step` and `elapsed_s` plus the keys below. With `train.grad_accum > 1`, values are averaged over micro-batches.
With multi-step unrolls, method diagnostics get a `@t<timestep>` suffix.

| Key | Meaning |
|---|---|
| `loss/total` | weighted sum of the **active** terms (the quantity that is optimised) |
| `loss/<term>` | every term, active or not: `cnt`, `gap` (A), `den` (B), `act`, `rep`, `supp` (C), and `anc`, `pri`, `ord` |
| `stage` | current stage number (1-based) of `method.stages` |
| `geom/d_anchor_mean`, `geom/d_anchor_max` | d(z_n, ε). Should stay ≤ `geometry.delta` |
| `geom/norm_sq` | mean ‖z_n‖²/D. Should stay ≈ 1 |
| `geom/d_pair_mean` | mean d(z_n, z_m) between counts of the same ε |
| `A/k_hat_mean`, `A/k_hat_abs_err`, `A/lambda_next_mean`, `A/n_fg_mean`, `A/valid_frac`, `A/gamma`, `A/T` | Method A, see [method_a_spectral.md](methods/method_a_spectral.md#diagnostics-log-keys) |
| `B/count_abs_err`, `B/count_exact`, `B/stray_mass` | Method B, see [method_b_density.md](methods/method_b_density.md#diagnostics-log-keys) |
| `C/frac_peaks_ge_n`, `C/num_peaks_minus_n`, `C/peak_value_mean` | Method C, see [method_c_peak.md](methods/method_c_peak.md#diagnostics-log-keys) |
| `M/k_soft`, `M/k_hard`, `M/err_soft`, `M/err_hard`, `M/exact_hard`, `M/soft_minus_hard`, `M/eps`, `M/n_fg`, `M/n_core`, `M/valid_frac` | Method M: soft and exact MIC count, their errors vs n, their gap, DBSCAN ε, foreground and core-point sizes |
| `OWL/pair_acc`, `OWL/pair_tie` | Method M: share of same-noise pairs where the larger n got more (or equally many) objects. A sampler that ignores n scores at most 0.5 |
| `loss/ocnt`, `loss/bnd`, `loss/pair`, `loss/white` | Method M run 2 terms: log-ratio count, boundary hinge, pairwise ordering, noise whiteness |
| `loss/rank` | Method M run 3 count term: balanced rank hinge on OWLv2 margins (missing and extra boxes pushed equally) |
| `loss/ndiff`, `loss/shared`, `shortcut/ndiff_cos`, `shortcut/shared_cos`, `shortcut/edit_size` | shortcut penalties and monitor: cosine between the edits for two counts of the same noise (1.0 = n ignored), cosine to the running-mean edit for that n (1.0 = noise ignored), coarse edit size |
| `reg_grad_norm`, `geom/white_z_max`, `geom/white_frac_over_q` | noise-only gradient norm before its own clip (`train.reg_grad: separate`); largest whiteness statistic in units of real-noise s.d., and share above q |
| `zgrad_norm_median`, `zgrad_norm_ratio` | with `train.per_image_grad`: median per-image gradient norm at the noise z before normalising, and the largest / smallest ratio in the micro-batch |
| `OWL/k_hard`, `OWL/k_soft`, `OWL/err_hard`, `OWL/exact`, `MIC_minus_OWL` | Method M: OWLv2 count of the decoded training image (hard and soft), its error vs n, exact rate, and the gap to the MIC count |
| `geom/d_low_mean`, `geom/d_low_max`, `geom/low_corr_h`, `geom/low_corr_v`, `geom/low_corr_abs_max` | Method M: distance of the edited small noise from the seed's, and its neighbour correlations (≈ 0 ± 0.065 for real noise) |
| `skipped` | 1 if the optimiser step was skipped (every micro-batch failed, or the gradient norm was non-finite), else 0 |
| `skipped_micro` | number of micro-batches dropped (non-finite loss or failed eigendecomposition) |
| `grad_norm` | gradient norm before clipping |
| `lr` | learning rate |
| `sec_per_step` | wall time of the step |
| `gpu_mem_gb` | peak GPU memory so far (CUDA only) |

Read it in Python:

```python
import json
rows = [json.loads(line) for line in open("runs/method_a/log.jsonl")]
steps = [r["step"] for r in rows]
err = [r.get("A/k_hat_abs_err") for r in rows]
```

## Preview grids

`previews/step_<N>_<color>_<shape>.png`: for each seed in `train.preview.seeds`, two rows (the **baseline** z = ε, then the
**sampler** z_n), with one column per count in `train.preview.counts`. Step 0 shows identical rows because the sampler starts as the identity.

## Counter training log

Training lines: `epoch`, `loss`, `mse`, `l1`, `lr`. One validation line per epoch:

| Key | Meaning |
|---|---|
| `val/mae_all`, `val/exact_all` | over every (image, category) pair, absent categories included |
| `val/mae_present`, `val/exact_present` | over categories present in the image (used to pick `counter_best.pt`) |
| `val/stray_mass` | mean predicted count in absent categories |
| `val/mae_heldout_combo`, `val/exact_heldout_combo` | (category, count) pairs never seen in training |

## Evaluation (`scripts/evaluate.py`)

**`metrics.json`**

| Key | Meaning |
|---|---|
| `overall`, `heldout_shapes`, `train_shapes` | count metrics on all records / held-out shapes / training shapes: `n`, `exact_acc`, `within1_acc`, `mae`, `rel_err`, `exact_acc@<n>` |
| `latency_ms_per_image` | sampler + generator + VAE decode, per image |
| `diversity` | mean pairwise distance between images of the same prompt across seeds |
| `nn_regularity_cv` | coefficient of variation of nearest-neighbour distances between detected objects. Low means grid-like |
| `clip_score` | mean CLIP prompt–image similarity (only with `--clip`) |
| `seed_spearman_mean` | per seed, Spearman correlation between requested n and counted value, averaged. Higher means the count follows the prompt |
| `seed_distinct_counts_mean` | per seed, number of distinct counted values across n |

**`records.csv`**: one row per image: `color, shape, heldout_shape, seed, n, counted, regularity, clip`.

**`per_seed_hist.csv`**: one row per (seed, colour, shape), with the counted value for each requested n plus
`spearman` and `distinct_counts`. This is the "per-seed count histogram" of §8. Compare baseline and trained runs row by row.

## Benchmark evaluation

`scripts/evaluate.py --benchmark <name>` writes to `runs/<run>/eval_<name>/` (or `runs/eval_baseline_<name>/`):

**`metrics.json`**

| Key | Meaning |
|---|---|
| `benchmark`, `num_prompts`, `seeds`, `multi_object_count` | what was run |
| `image_exact_acc`, `num_images` | share of images where **every** requested object has the right count |
| `image_exact_acc_per_seed`, `image_exact_acc_mean_over_seeds`, `image_exact_acc_std_over_seeds` | accuracy per seed, and mean ± std over seeds (as D2D reports) |
| `object` | per-object count metrics: `exact_acc`, `within1_acc`, `mae`, `rel_err`, `exact_acc@<n>` |
| `in_train_range`, `out_of_train_range` | image accuracy for prompts with all counts ≤ `data.n_max` vs above it |
| `single_object`, `multi_object` | image accuracy by prompt type (only when the benchmark has multi-object prompts) |
| `latency_ms_per_image`, `clip_score` | as in the synthetic evaluation |

**`records.csv`**: one row per (image, object): `item, prompt, seed, object, target, counted, image_correct, n_cond,
in_train_range, num_objects, image_file`. `n_cond` is the count the sampler was conditioned on.

With `--save-images`: `images/<item>_s<seed>.png` plus **`manifest.jsonl`** (`file, prompt, seed, objects`), which is what an
external counter such as CountGD needs.

## Pre-checks (`scripts/precheck.py`)

| File | Columns |
|---|---|
| `precheck_A_rows.csv` | `source, t, layer, affinity, gamma, tau, T, n_prompt, n_true, touching, identical, k_hat, n_fg` |
| `precheck_A_summary.csv` | grouped by `source, t, layer, affinity, gamma, tau, T`: `n, mae, exact, pearson, mean_pred_minus_true`, sorted by `mae` |
| `precheck_B_rows.csv` | `source, t, n_prompt, n_true, n_hat, stray, touching` |
| `precheck_B_summary.csv` | grouped by `source, t`: `n, mae, exact, pearson, mean_pred_minus_true` |
| `precheck_C_rows.csv` | `source, t, layer, sigma, threshold, n_prompt, n_true, touching, num_peaks` |
| `precheck_C_summary.csv` | grouped by `source, t, layer, sigma, threshold`: `n, frac_peaks_ge_n, frac_peaks_eq_n, mae`, sorted by `frac_peaks_ge_n` |

`n_true` is the rendered count (synthetic source) or the hard counter's count of the decoded image (generated source).
Rows with `n_true = 0` are left out of the summaries.

## Checkpoint formats

Both formats are plain dicts of tensors and Python primitives, so they load with `torch.load(..., weights_only=True)`.

**Sampler** (`sampler_*.pt`): `state_dict`, `sampler_config`, `latent_channels`, `text_dim`, `step`, `config` (the full
resolved config), `optimizer`, `lr_scheduler`.

```python
from countsampler.training import load_sampler_checkpoint
sampler, ckpt = load_sampler_checkpoint("runs/method_a/sampler_last.pt", device="cuda")
z = sampler(eps, n, pooled_c)          # eps [B,4,64,64], n [B] long, pooled_c [B, text_dim]
```

**Counter** (`counter_*.pt`): `state_dict`, `meta` = {`in_channels`, `categories`, `input_space`, `image_size`, `arch`,
`density_sigma`, `heldout_combos`, `model_id`, `metrics`, `epoch`}.

```python
from countsampler.novel.components import load_counter
counter, meta = load_counter("runs/counter/counter_best.pt", device="cuda")   # frozen
```
