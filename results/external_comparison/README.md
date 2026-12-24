# External comparison data

Measurements for comparing count-correction methods. This folder holds data and definitions only. It draws no
conclusions, and nothing here was written as report text.

## Files

| File | One row is |
|---|---|
| `summary.csv` | a method on a subset: exact %, mean absolute error (MAE), bias, 95% intervals, time |
| `by_requested_count.csv` | a method on a subset at one requested count |
| `pairwise_tests.csv` | a pair of methods compared on the same images |
| `per_image.csv` | one generated image: prompt, requested count, both counters, time |
| `best_of_n_tries.csv` | one try inside a best-of-N run |
| `published_results.csv` | a number copied from another paper's table |
| `images/` | the seed-0 image of every method for each paper prompt (512 px JPEG), with `index.csv` |
| `images/make_it_count_fig6_side_by_side.jpg` | images published in Make It Count next to images generated here |
| `raw/` | records and counts written by the runs; the CSVs above, except `published_results.csv`, are built from these |

Rebuild the CSVs with `python scripts/export_comparison.py`.

## Methods

| `method` | What it is | Origin | Steps |
|---|---|---|---|
| `prompt_alone` | SDXL-Turbo, no correction; records from `docs/results/bench` on the `method-m-owl-sampler` branch | base model | 2 |
| `prompt_alone_1step` | the same with one denoising step, the setting D2D and ReNO ran in | base model | 1 |
| `method_m` | the learned noise sampler, checkpoint `m_long_rmsprop_sdxl/sampler_step001208.pt` on that branch | this project | 2 |
| `best_of_N` | generates up to N images from different noises, stops when OWLv2 counts the requested number, otherwise keeps the closest. `best_of_1` is the prompt alone, rendered again here | known idea, run in this project; D2D reports its own best-of-N baseline (`published_results.csv`) | 2 |
| `d2d_reimpl` | D2D (arXiv 2510.19278), written here from the paper because no official code was available | external | 1 |
| `reno_no_clip` | ReNO (Eyring et al., NeurIPS 2024), official settings, 50 iterations, without its CLIP reward | external | 1 |

All of them use SDXL-Turbo at 512 px. The starting noise depends only on the seed, so methods can be compared image by
image. The first try of `best_of_N` uses that same noise.

## Subsets

| `subset` | Content |
|---|---|
| `cococount_161x4` | all 161 distinct CoCoCount prompts, seeds 0–3 |
| `cococount_80x1` | 80 of those prompts in a fixed random order, seed 0; the largest set D2D and ReNO ran on |
| `cococount_unseen_by_method_m` | `cococount_161x4` without apple, car, cat, dog and bird, which Method M was trained on |
| `paper_prompts_30x4` | prompts printed in other papers' figures (`benchmarks/paper_figures.jsonl`), seeds 0–3 |
| `paper_prompts_30x1` | the same with seed 0, which D2D and ReNO ran on |

A method appears in a subset only if it has every image of it. CoCoCount lists 200 prompts, but 39 are repeats. With a
shared seed a repeat gives the identical image, so each distinct prompt counts once here. Tables that weight all 200
entries give slightly different percentages.

## Columns

- `yolov9_count`: YOLOv9e at confidence 0.25. Every score in the summary tables uses it. It is empty for monkey and
  turtle, which it cannot detect, so those two prompts are only in `per_image.csv` and `images/`.
- `owlv2_count`: OWLv2 at threshold 0.3. It picks the image in `best_of_N` and was used to train Method M.
- `d2d_critic_count`: the OWLv2-based critic inside D2D, with its own threshold.
- `bias`: mean of counted minus requested. `within_1_pct`: off by at most one.
- `exact_ci95_*`, `mae_ci95_*`: bootstrap over prompts (4,000 resamples), keeping a prompt's seeds together.
- `exact_std_over_seeds`: spread of the exact % between seeds; 0 where there is only one seed.
- `p_exact_sign_test`: two-sided exact test on images where only one of the two methods is exact.
  `p_abs_error_wilcoxon`: Wilcoxon signed-rank test on absolute errors. Both treat images as independent, although
  seeds of one prompt are related. Neither is corrected for the number of comparisons.
- `seconds`, `mean_seconds`: per image on an RTX 5060 Laptop GPU (8 GB). `best_of_N` includes counting with OWLv2.
  `timing_ok` is False where the PC slept or other programs slowed the run; those images are left out of
  `mean_seconds`, and `images_timed` says how many remain. Method M and the prompt alone have no time here.
- **Times of D2D and ReNO need care.** `timing_ok` compares images within one run, so it does not catch a whole run
  being slow.
  - D2D on `cococount_80x1`: about 2.0-2.4 s per iteration in the first part, about 1.3 s after a change that saves
    graphics memory (same images). `mean_seconds` (123 s) mixes both. The mean is 63.7 iterations per image, which
    at 1.3 s gives an estimate of about 83 s; this is not a measured mean.
  - ReNO on `cococount_80x1`: 1.4-1.9 s per iteration, 83 s per image.
  - On the paper prompts both were slower per iteration (D2D mostly 1.6-3.3 s, ReNO 3.1-5.0 s), so do not use those times.
  - D2D stops early when its critic reads the requested count, so its time varies a lot between images.

## Limits of the data

- `d2d_reimpl` is not the authors' code. The paper does not give the optimiser, gradient clipping or two regulariser
  constants, so these were chosen here on separate prompts. It returns the best iterate, not the last.
- `reno_no_clip` leaves out one of ReNO's four rewards (weight 0.01).
- D2D and ReNO ran with one step and one seed. The other methods used two steps. `prompt_alone_1step` is the matching
  base model on CoCoCount; the paper prompts have no one-step run.
- `best_of_N` was measured on CoCoCount and the paper prompts only, not on the D2D-style sets.
- OWLv2 and YOLOv9 both make counting errors, more so for crowded images. No human counts were collected.
- Rows of `published_results.csv` come from different counters, base models, resolutions and hardware. ATHENA states
  that it tuned its hyperparameters on CoCoCount. "CountGen" is the Make It Count paper's name for its method.
- In the side-by-side image, the left block was selected by the Make It Count authors. The right block is seed 0, not
  selected.

## Image rights

The Make It Count figure (arXiv 2406.10210) is CC BY 4.0: cite it and say that it was cropped and resized. The
CountCluster and D2D papers use arXiv's non-exclusive licence, so their images are not included here.
`python scripts/matching_panels.py` builds panels with the layout of their figures, on the machine that has the runs.
