# Handover: results to present and compile

A visual report of these results (charts and image grids) is at https://claude.ai/artifact/2cDwHPZVEbpsBgaKaGH4RZ.

This page is the starting point for the final report and the presentation. It condenses what [RESULTS.md](RESULTS.md) establishes, in the order a reader should hear it. It also says where every number, figure and script lives, and what is still open.

- **Spec:** [`count_sampler_formalization_v5.pdf`](../count_sampler_formalization_v5.pdf).
- **Branch:** `claude/cs485-gpu-setup-5bb57e`, pushed. Last results commit: e6578a9.

---

## 1. The result in one paragraph

SD-Turbo, asked for "*n* {colour} {shape}" with n = 1–10, draws the wrong number most of the time: OWLv2 MAE 3.98, 18% exact. The spec's learned noise sampler Δφ(ε, n, c̄) roughly halves that error, but it has to be fitted per colour/shape cell and does not transfer to new cells. The final method splits the problem in two:

1. One Δφ, trained only on **black silhouettes**, places the right number of shapes.
2. A cheap **count check** at sampling time keeps the first of up to 6 Δφ candidates whose silhouette has exactly n parts.
3. The silhouette is **coloured in** and lightly repainted by the same frozen model.

Across all 12 colour × shape cells, seven of which were never used for training, this gives **MAE 0.42 and 73% exact**. That is +3.56 [+3.33, +3.80] objects over the prompt, with unchanged CLIP image quality. The true count is always in the prompt. Prompts are never altered to steer the count.

## 2. Headline numbers

All numbers use the same held-out seed bank: seed 24680, 8 seeds × counts 1–10 per cell. Intervals are paired bootstrap 95% CIs over (cell, seed, count), 4000 resamples. The primary count is OWLv2.

**Final comparison, 12 cells (6 colours × cross/triangle), 960 paired images:**

| method | MAE | exact | CLIP | where |
|---|---|---|---|---|
| number in the prompt (frozen SD-Turbo) | 3.98 | 18% | ~30.5 | C.11 |
| per-cell Δφ (spec main setup, routed, K=6) | 1.16* | 44%* | 30.3 | A.1, C.6 |
| silhouette Δφ per shape, no check | 0.80* | 54%* | 29.8 | C.5 |
| silhouette Δφ per shape + count check | 0.56 | 65% | 30.6 | C.11 |
| one joint silhouette Δφ + count check, pool 128 | 0.56 | 67% | 30.7 | C.13 |
| **one joint silhouette Δφ + count check, pool 256** | **0.42** | **73%** | 30.7 | C.14 |

\* Measured on the 5-cell subset (red/green/blue/yellow cross, red triangle), where per-cell samplers exist.

**Per cell, final method vs prompt:** every one of the 12 cells improves. Crosses reach 0.28 MAE (77% exact) and triangles 0.56 (69%). The per-cell table with the 128-pool samplers is in C.11.

**Main setup (Part A, the spec's own formulation, 10 cells, 800 pairs):** routed Δφ reaches MAE 1.25 vs 3.86 for the prompt, +2.61 [+2.37, +2.85], keeping 80% of the prompt's diversity.

## 3. Suggested presentation arc

1. **Problem.** Diffusion models miscount. Show the prompt row of any grid: it overdraws by +3.5 objects on average (A.1).
2. **Spec method.** A count-conditioned noise sampler Δφ, distilled toward reference noises that count correctly. It works per cell (A.1, A.2), and routing among several references restores diversity.
3. **Wall 1: no transfer.** A shared Δφ does not help on unseen cells (A.3). A few-shot pool of 32 noises (~2 min) gets a new cell to MAE ≈ 2.0.
4. **Wall 2: noise editing alone has a ceiling.** An oracle bank shows any variety taken from the seed costs counts (A.7). Losses back-propagated through the generator fail: Methods A–D, and here also a topology loss (C.4).
5. **Idea: separate layout from appearance.** Black silhouettes first, then colour (C.1, C.2). Layout is colour-blind, so one sampler serves every colour.
6. **Count check.** On black-on-white images, counting connected components is nearly exact, so a test-time check becomes reliable (C.6). Two ablations show both parts are needed:
   - Rejection sampling without Δφ is worse.
   - The same check on coloured images is worse.
7. **Generalisation.** The pipeline works on cells never trained on (C.7), with one sampler for both shapes (C.13). With a bigger reference pool it reaches the headline numbers (C.14).
8. **Honest costs:**
   - Diversity is about 20% lower, measured by CLIP embeddings (C.12).
   - Up to 6 extra one-step renders per image.
   - Only shapes with a clean silhouette work: stars and diamonds fail (C.3).

## 4. Everything tried, one line each

| # | experiment | outcome |
|---|---|---|
| A.1–A.2 | per-cell Δφ, routed multi-reference | **works**: 3.86 → 1.25, diversity 0.80 |
| A.3 | shared Δφ on held-out cells | fails to transfer: +0.07…+0.29, n.s. |
| A.3 | few-shot new cell (pool 32) | works: MAE ≈ 2.0, +2.68 |
| A.6 | clean-shape references | CLIP +0.73, MAE unchanged |
| A.7 | oracle bank of exact references | learned version n.s.; noise editing at its ceiling |
| Part B | count-free prompt, RL, attention methods A–D | see [findings.md](findings.md); attention-based losses failed |
| C.1 | black silhouette → colour-in, no Δφ | +0.53 over prompt |
| C.2 | Δφ on silhouettes | **works**: 0.86, beats per-cell Δφ by +0.30 |
| C.3 | silhouette wording for stars/diamonds | fails: MAE 4.5–5.9 |
| C.4 | topology (β₀ persistent homology) loss | fails: 0.72 → 1.16–2.62 |
| C.5 | repaint strength t ∈ {0, 150, 300} | t=150 marginally best; repaint is not the bottleneck |
| C.6 | count check at sampling | **works**: 0.80 → 0.48 |
| C.6 | ablations: rejection without Δφ; check on coloured images | both worse (by 0.54 and 0.32) |
| C.7 | never-trained cells | **works**: 4.22 → 0.57 |
| C.8 | 12 tries instead of 6 | no gain; the verifier saturates |
| C.9 | audit of residual errors | mostly ambiguous images (edge-cut, torn shapes) |
| C.10 | strict check (reject edge/fragment) | worse: −0.13, diversity −11 |
| C.11 | full 12-cell table | 3.98 → 0.56 |
| C.12 | blend 0.75 | n.s.; diversity cost confirmed by CLIP embeddings |
| C.13 | one sampler for both shapes | equal to per-shape (0.56 vs 0.56) |
| C.14 | reference pool 256 | **best**: 0.42, 73% exact |

## 5. Figures (all in `docs/figures/`)

| file | shows | use for |
|---|---|---|
| `specmain_ten_grid.png` | prompt vs Δφ, spec main setup | problem + spec method |
| `specmain_diversity_blue_star.png`, `specmain_diversity_red_cross.png` | one vs routed references | diversity fix |
| `specmain_heldout24_grid.png` | shared Δφ on unseen cells | wall 1 |
| `specmain_clean_refs.png` | count-only vs clean references | A.6 |
| `twostage_grid.png` | silhouette → colour-in, no Δφ | C.1 |
| `silhouette_dphi_grid.png` | silhouette Δφ, all colours | C.2 |
| `topology_loss_grid.png` | topology loss degrades images | C.4 (negative) |
| `count_check_grid.png` | prompt / silhouette Δφ / + check | C.6 |
| `unseen_cells_grid.png` | never-trained cells | C.7 |
| **`joint256_grid.png`** | **final method vs prompt** | **headline figure** |

Raw per-image rows are in `runs/specmain/<colour>_<shape>/armcache/*.json` (outside git; see §7). They feed every table above.

## 6. Method details for the report

- **Generator:** SD-Turbo, frozen, one step, 512 px. Prompt: "a flat lay photo of {n} {colour} {shape} on a white background".
- **Silhouette stage:** the same template with colour "black".
- **Δφ:** 3.2M parameters, `countsampler/novel/shared.py`. Output z = ε + w·Δφ(ε, n, c̄), norm-preserving.
- **Training (distillation):**
  - Per shape, render a pool of noises (seed 13579) under every count.
  - Keep up to 6 references per n that both counters read as n (±2 combined).
  - Train Δφ by MSE toward slerp(ε, nearest reference, 0.85). "Nearest" means the 8×8 pooled-latent cosine.
  - The chosen reference index is fed as an embedding per (shape, n, k).
  - 12k steps per shape, AdamW 2e-4, cosine schedule.
- **Count check:** try the reference routes in order of layout similarity. Decode the black silhouette and count connected dark components (`build_hard_counter("color")` with colour black). Keep the first with exactly n; otherwise keep the closest. At most 6 renders.
- **Colour-in:**
  - Pixels with max channel < 110 (dilated 1 px) get the target RGB, with their shading kept as a 0.65–1.0 brightness factor.
  - Then VAE-encode and do one SDEdit step at t=150 under the colour prompt.
- **Evaluation:**
  - OWLv2 (threshold 0.1) is the primary count; the colour connected-component counter is the secondary.
  - CLIP ViT-B/32 similarity to "a {colour} {shape}".
  - Diversity is pixel std across seeds, plus CLIP-embedding dissimilarity in C.12.

## 7. Reproducing the final numbers

From the worktree, using the venv at `../../../.venv/Scripts/python.exe`:

```powershell
# 1. black pools (128 → 256 noises; rendering is incremental, ~10 min per 128 per shape)
python scripts/spec_multi.py --cells black/triangle,black/cross --pool 256 --k 6 --selonly
# 2. one joint silhouette sampler + count check (~17 min training, then stage-1 eval)
python scripts/joint_sil.py --steps 24000 --pool 256 --tag joint256
# 3. colour in all 12 cells, with the prompt-only baseline
python scripts/twostage_eval.py --cells red/cross,green/cross,blue/cross,yellow/cross,orange/cross,purple/cross,red/triangle,green/triangle,blue/triangle,yellow/triangle,orange/triangle,purple/triangle --paint --ts 150 --l1 joint256v --baseline
```

- **Outputs:** `runs/specmain/<cell>/armcache/twostage_paint_joint256v_t150.json` and `.npz`, plus `prompt.json`.
- **Arm cache:** every arm is cached by key, so re-running skips anything already rendered. Delete the file to force a re-render.
- **Not in git:** `runs/` is outside the repository. Back it up before cleaning the machine, because it holds the raw rows and trained samplers.

## 8. Caveats to state in the report

- **Counter disagreement sets the floor.** OWLv2 and the colour counter disagree on 20–40% of final images. The audit (C.9) shows most of those images are genuinely ambiguous: cut-off or torn shapes.
- **Shapes:** only crosses and triangles. Stars and diamonds do not render as clean silhouettes (C.3).
- **Diversity:** about 20% lower than the prompt by CLIP embeddings, and all colours of one seed share one layout.
- **Compute:** up to 6× the one-step stage-1 renders, plus one VAE encode and one U-Net step for the repaint.
- **Scope:** one generator (SD-Turbo), counts 1–10, flat-lay template.

## 9. Still open / in flight

- **Pool 512 run:** it was started before this handover and was stopped partway, when the session ended, before any result. It grows both black pools to 512 noises, then retrains `joint512` and colours all 12 cells. Output goes to `runs/specmain/pool512.log`. If it finishes, compare `twostage_paint_joint512v_t150` against `joint256v` with the same paired-bootstrap snippet as C.14, and add a C.15 row.
- **Not done:**
  - spec §8 benchmarks (CoCoCount, D2D-style) on the final pipeline;
  - a human count of a sample to calibrate the counters;
  - other generators.
- **Housekeeping:** IAssistant was switched off during experiments. Turn it back on with:

  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\iassistant.ps1 on
  ```
