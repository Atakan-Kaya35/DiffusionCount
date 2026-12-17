# Count-Conditioned Noise Sampler — Results

**CS485 project. Can the number of objects in a generated image be controlled through the
*initial noise* alone, with the count removed from the text prompt entirely?**

Everything below is measured, not estimated. Every image is counted twice (OWLv2 plus an
independent colour counter), every comparison uses held-out seeds, and every baseline is read
from a stored result set rather than regenerated per run.

The document has two parts. **Part A** (this section) is the spec's *main* configuration — the
true count is in the prompt and Δφ edits the noise on top of it, counts 1–10. **Part B**
(sections 1–11) is the spec's §7 *ablation* — the number removed from the prompt, so the noise
alone must carry the count.

---

## A. The spec's main setup: true count in the prompt, counts 1–10

Spec §1 defines the prompt as p_n = "n red circles" with n ∈ {1, …, 10}, and Δφ edits the
starting noise under that prompt. The prompt always carries the **number actually wanted**. It is
never a different number chosen to steer the output, so this is not the "ask for another number"
tactic rejected in Part B. Same frozen SD-Turbo, same two counters, same held-out seed bank
(24680, 8 seeds), ten colour/shape cells, 800 images per arm. Over counts 1–10, always guessing
the same number scores **MAE 2.50**; that is the zero line here.

### A.1 Headline

| arm | MAE | exact | within ±1 | diversity vs prompt-only |
|---|---|---|---|---|
| number in the prompt, untouched noise | 3.86 | 20% | 35% | 1.00 |
| Δφ, one reference per count, blend 0.75 | 1.97 | 33% | 59% | 0.55 |
| Δφ, one reference per count, blend 0.85 | 1.38 | 43% | 68% | 0.39 |
| Δφ, routed, ≤4 references (pool 48) | 1.34 | 41% | 68% | 0.69 |
| **Δφ, routed, ≤6 references (pool 128), 12k steps** | **1.25** | **42%** | **71%** | **0.80** |
| *ceiling: direct pull to nearest reference, no network* | *1.21* | *44%* | *71%* | *0.79* |

- Best arm vs number-in-prompt, paired over (cell, seed, count), n = 800:
  **+2.61 objects, 95% CI [+2.37, +2.85]**.
- Best arm vs one-reference Δφ: **+0.13 [+0.00, +0.26]**. It is at least as accurate while
  keeping twice the diversity.
- **Every cell beats both the prompt baseline and the 2.50 constant bar.** The weakest cell is
  yellow/cross; its colour counter also disagrees most with OWLv2.
- Prompting alone overdraws: mean(counted − requested) = **+3.50**. One-reference Δφ at 0.85
  cuts that to +1.04.

Data: [`results/data/specmain/summary_all.txt`](results/data/specmain/summary_all.txt), raw
rows in [`results/data/specmain/eval_rows.json`](results/data/specmain/eval_rows.json).

![Spec main setup, four cells, prompt vs Δφ](figures/specmain_ten_grid.png)

### A.2 The diversity fix

With one reference noise per count, every seed is pulled 85% of the way to the same noise, so
the pictures for one request look alike (diversity 0.39). The fix:

1. Keep up to K references per count: the pool noises both counters read closest to n.
2. Send each seed to the reference whose **low-frequency layout** (8×8 pooled latent) is most
   like its own.
3. Pass that choice to Δφ as a learned embedding. The routing is a fixed, parameter-free
   function of ε, so the sampler is still Δφ(ε, n, c̄) as in spec Eq. 2.

Without step 3 the network had to learn the hard switch itself and blurred the references
(MAE 2.21 on red/cross). With it, and with one embedding per (count, reference) pair plus 12k
training steps, the learned sampler lands within 0.04 MAE of the no-network ceiling.

![Diversity at a fixed request, blue/star](figures/specmain_diversity_blue_star.png)

![Diversity at a fixed request, red/cross](figures/specmain_diversity_red_cross.png)

![Prompt vs one-reference vs routed Δφ](figures/specmain_best_grid.png)

### A.3 One shared Δφ, and held-out cells (spec §7)

The pool step is per cell. A shared Δφ conditioned on c̄ = pooled(p_n) sees both the number and
the colour/shape, so it was tested for transfer to cells it never trained on. No routing was used
here: a reference index means nothing on a cell whose pool was never built.

| training cells | on training cells (MAE, shared vs prompt) | on held-out cells (MAE, shared vs prompt) |
|---|---|---|
| 7 (3 held out: unseen shape, unseen colour, unseen combination) | **1.17 vs 3.67**, +2.50 [+2.23, +2.77] | 4.01 vs 4.30, +0.29 [−0.12, +0.70] |
| 20 of 24 (6 colours × 4 shapes; 4 held-out *combinations*, every colour and shape seen), 12k steps | **1.84 vs 4.18**, +2.34 [+2.16, +2.52] | 4.56 vs 4.62, +0.07 [−0.36, +0.49] |
| same, 36k steps | **1.42 vs 4.18**, +2.76 [+2.59, +2.94] | 4.38 vs 4.62, +0.25 [−0.16, +0.65] |

- **One model can serve many cells.** On its 7 training cells the shared sampler is *more*
  accurate than the per-cell ones (1.17 vs 1.38). At 20 cells with 36k steps it reaches 1.42,
  level with the per-cell one-reference samplers, in a single model.
- **It does not transfer to an unseen cell**, even when every colour and every shape has been
  seen. Per held-out cell: green/triangle 3.73 → 2.23 and yellow/star 5.15 → 4.30 improve;
  orange/cross 4.16 → 5.22 and purple/diamond 5.46 → 6.49 get worse. Pooled, the change is
  indistinguishable from zero.
- **Per-cell held-out results are unstable** across training lengths: purple/diamond goes from
  6.49 at 12k steps to 2.95 at 36k, and green/triangle from 2.23 to 3.56. Single held-out cells
  should not be read as evidence either way; only the pooled interval should.
- *Correction:* an earlier version of this table gave the 20-cell training row as 1.79 vs 4.11.
  That was computed before the last training cell had been written, so it covered 19 cells. The
  row above covers all 20.
- This repeats the Part B finding in the main setup. The noise→count mapping is specific to each
  colour/shape combination, and it does not factor into a colour part and a shape part.

**Adding a new cell cheaply** (`scripts/spec_fewshot.py`). Zero-shot transfer fails, so the
question becomes how small a pool a new cell needs. Each of the four held-out combinations got a
tiny pool, the first m of its noises (m × 10 renders), and Δφ was fitted to it with 1,500 steps:

| on the 4 held-out cells, n = 320 | MAE |
|---|---|
| number in the prompt | 4.62 |
| shared 20-cell Δφ, zero-shot | 4.38 |
| pool of 16 (160 renders, ~1 min) | 2.50–2.53 |
| **pool of 32 (320 renders, ~2 min)** | **1.94–2.02** |

- Pool of 32 vs the prompt: **+2.68 [+2.34, +3.04]**.
- Fine-tuning from the shared model vs training from scratch: +0.07 [−0.06, +0.21] at m = 32 and
  −0.03 [−0.15, +0.09] at m = 16. **The shared initialisation does not help.** Everything comes
  from the cell's own tiny pool.
- So a new colour/shape costs about two minutes of rendering for MAE ≈ 2.0. The full 128-noise
  pool reaches 1.25–1.4.

![Held-out combinations, 24-cell shared model](figures/specmain_heldout24_grid.png)

![Held-out cells, 7-cell shared model](figures/specmain_heldout_grid.png)

### A.4 Limitations of Part A

- **Fitted cells only.** A new colour/shape needs its own pool: 128 noises × 10 prompts ≈ 8 min
  of GPU. See A.3.
- **Diversity is 0.80, not 1.00.** Up to six references per count still narrow the layouts.
- **Some shapes break** at blend 0.85. Crosses fragment into "F" shapes, triangles merge, and
  objects get cut off at the border. No image-quality metric is reported yet.
- **The orange colour counter is unreliable** (correlation 0.70 with OWLv2, mean +2.8). OWLv2
  is the primary count throughout.
- **OWLv2 sometimes reads a dense image as 1** (one whole-image box). This hits every arm equally,
  and the colour counter column is the check.

### A.5 Reproducing Part A

```powershell
python scripts/spec_main.py --blends 0.75,0.85
```

```powershell
python scripts/spec_multi.py --routed --pairemb --steps 12000 --pool 128 --k 6 --tag k6rp_s12k
```

```powershell
python scripts/spec_summary.py k4r k6r_p128 k6rp_s12k
```

```powershell
$env:ALLCELLS=1; python scripts/spec_shared.py --heldout yellow/star,purple/diamond,orange/cross,green/triangle --tag h4_24
```

On a GPU shared with other work, keep `generator.batch_chunk=1` (the scripts set it). At chunk 4,
VAE decode spills into shared memory and runs about 10× slower.

---

# Part B — the count-free ablation (spec §7)

---

## 1. The setup in one paragraph

The generator is **frozen SD-Turbo**. Nothing in the diffusion model is trained. The only
trainable part is a small network Δφ (3.20M parameters) that edits the starting noise:

```
z_n  =  ε  +  w · Δφ(ε, n, c̄)          then projected back onto ‖z‖ = ‖ε‖
```

`ε` is an ordinary Gaussian sample, `n` is the requested count, `c̄` is the pooled text
embedding. **The prompt never contains the number.** Every target from 10 to 28 gets the
identical string:

> `a flat lay photo of red crosses on a white background`

So any dependence of the output count on `n` must travel through Δφ and the noise. That is the
whole claim being tested.

### Why the count is kept out of the prompt

This is a deliberate research constraint, not an oversight. Putting the number back in the text —
or asking for a different number than you want and letting a fitted curve correct it — treats a
systematic architectural shortcoming with an uncontrollable trick. The target architecture is one
where the count is carried by a dedicated signal into the noise, not by the CLIP embedding. The
prompt-conditioned arm appears below **only as a baseline to beat**.

---

## 2. Headline result

Ten colour/shape cells, eight held-out seeds each, counts 10–28 step 2 (800 images per arm).
Seeds used neither in training nor in choosing any hyper-parameter. Blend 0.85.

```
             cell   base   Dphi   skill   corr  slope  improve          95% CI       p   div
       blue/cross   6.88   2.44  +0.512  +0.97   0.84    +4.44 [+3.26,+5.63]  0.0000  0.46
      green/cross   6.58   2.56  +0.487  +0.98   0.84    +4.01 [+2.95,+5.11]  0.0000  0.46
     yellow/cross   8.22   2.56  +0.487  +0.98   0.94    +5.66 [+4.46,+6.94]  0.0000  0.47
         red/star   7.38   2.84  +0.432  +0.98   0.69    +4.54 [+3.38,+5.75]  0.0000  0.46
      red/diamond   6.40   3.00  +0.400  +0.89   0.82    +3.40 [+2.31,+4.56]  0.0000  0.43
       green/star   9.20   3.01  +0.397  +0.91   0.64    +6.19 [+4.79,+7.62]  0.0000  0.42
        blue/star   9.53   3.02  +0.395  +0.90   0.79    +6.50 [+4.72,+8.25]  0.0000  0.44
        red/cross   6.83   3.25  +0.350  +0.96   0.80    +3.58 [+2.39,+4.74]  0.0000  0.46
     blue/diamond   6.60   3.35  +0.330  +0.94   0.77    +3.25 [+2.01,+4.53]  0.0000  0.49
     red/triangle   6.50   4.70  +0.060  +0.87   1.00    +1.80 [+0.50,+3.09]  0.0037  0.40

           POOLED   7.41   3.07  +0.385  +1.00   0.81    +4.34 [+3.92,+4.76]  0.0000  0.45
```

- **skill** = (MAE of the best constant predictor − MAE) / MAE of the best constant predictor.
  Over the band 10–28, always guessing the same number scores **MAE 5.00**; that is the zero line.
- **10 of 10 cells beat the best constant predictor. 10 of 10 beat untouched noise at p < 0.05.**
- Pooled skill **+0.385**, correlation **+1.00**, slope **0.81**.
- Degeneracy guard clean: ten distinct rounded per-target means, nine of nine monotone steps — so
  the sampler is not collapsing to a few canned outputs.
- Cost: **2.7 minutes of training per cell**, plus one 96-noise counting pass.

Data: [`results/data/summary_bl85.json`](results/data/summary_bl85.json),
raw rows in [`results/data/percal2_eval.json`](results/data/percal2_eval.json).

### What it looks like

Each cell gets three rows: untouched noise (flat by construction — the prompt is identical in
every column), Δφ at blend 0.75, and Δφ at the 0.85 operating point. The requested count rises
left to right.

![Ten cells, baseline vs Δφ at two blends](figures/ten_cells_blend_comparison.png)

---

## 3. What it is measured against

Earlier versions of this project compared only against **untouched noise under a count-free
prompt**. That arm cannot know `n` — the text is identical for every target — so its response is
flat by construction, and beating it only proves the sampler is better than ignoring the request.

The comparison a reader actually wants is against the obvious alternative: **put the number in
the prompt and count what comes out.** That arm now lives in a persistent store
([`results/data/store.json`](results/data/store.json)), keyed by
`(colour, shape, count, seed, mode)`, built once and read by every scoring script instead of
being regenerated.

```
             cell  prompt    +cal  countfree  constant  dphi.75  dphi.85
        red/cross    9.75    6.67       6.83      5.00     4.31     3.25
       blue/cross   10.55    6.93       6.88      5.00     3.56     2.44
      green/cross   10.53    7.48       6.58      5.00     3.55     2.56
     yellow/cross   18.70    3.83       8.22      5.00     3.79     2.56
         red/star    9.30    6.75       7.38      5.00     3.55     2.84
        blue/star    9.12   10.61       9.53      5.00     4.12     3.02
       green/star    8.39    9.20       9.20      5.00     4.92     3.01
      red/diamond    7.29    8.79       6.40      5.00     3.71     3.00
     blue/diamond    6.33   20.18       6.60      5.00     4.51     3.35
     red/triangle   11.95    5.66       6.50      5.00     4.86     4.70

           POOLED   10.19    8.61       7.41      5.00     4.09     3.07
```
*(MAE in objects, lower is better.)*

**Asking the model for the number is the worst arm in the table, at 10.19.** Not because it
ignores the request — it tracks it at correlation +0.96 and slope 0.92 — but because it overdraws
by a near-constant margin: mean(counted − requested) = **+7.72**.

`+cal` is that arm given its best possible form: each cell's own fitted response curve inverted,
so the user asks for whatever number actually produces what they want. That is an **oracle** (the
curve must be measured in advance) and it is precisely the "ask for a different number" tactic
this project rejects as a direction. It is included only so the sampler faces the strongest
honest version of the comparison. It reaches 8.61 pooled — still behind Δφ's 3.07. (blue/diamond's
20.18 is the inversion exploding on a slope of 0.24: a near-flat response cannot be inverted.)

Against the prompt baseline, paired over (cell, seed, count), n = 800:

```
  improvement +7.12 objects   95% CI [+6.56, +7.69]   p = 0.0000

  requested     10   12   14   16   18   20   22   24   26   28
  prompt        18   20   21   24   26   31   31   29   31   35
  dphi@0.85     11   13   15   17   19   20   22   23   24   26
```

**One caveat belongs with this number.** The band 10–28 is where SD-Turbo overdraws, so part of
the prompt baseline's handicap is the choice of band rather than a defect of prompting. The store
makes a different band testable without regenerating anything already measured.

### All four arms on one cell, one seed

Same noise, same grid, same detector in every row. Only the top row has the number in its prompt.

![Four arms on red/cross](figures/four_arms_red_cross.png)

| row | what it is | counted at asks 10 … 28 | MAE |
|---|---|---|---|
| prompt | the number **is** in the text | 20, 21, 21, 25, 30, 37, 39, 38, 44, 47 | 9.75 |
| count-free | number absent, noise untouched | 19 × 10 (flat by construction) | 6.83 |
| **Δφ @ 0.85** | the method | 10, 12, 9, 22, 20, 21, 20, 22, 29, 25 | **3.25** |
| RL | policy gradient (failed) | 0 × 10 — a saturated magenta field | 19.00 |

---

## 4. What it costs, stated plainly

`div` in the headline table is across-seed image **diversity**: pixel standard deviation across
seeds at a fixed target, as a fraction of what untouched noise has. At the operating point it is
**0.45**. The sampler pulls each seed 85% of the way toward a per-count reference noise, so the
images for one target resemble each other far more than raw samples do.

Pushing the blend to 0.95 scores better still — red/cross reaches **+0.778** — at a diversity of
**0.16**, which is close to rendering the same ten pictures for every seed. That is the
degenerate solution and it is **not claimed here**. 0.85 is used for every cell and was fitted on
none of them.

---

## 5. The mechanism: the blend is the bottleneck

Both ends of the pipeline are near-perfect:

- The reference noises are near-exact — the pool fit lands within a count on every cell, and
  red/triangle's references land on `[10, 12, …, 28]` precisely.
- Δφ copies its training target almost exactly (MAE 5.26 against the target's own 5.21 on
  red/triangle; direction cosine **+0.997**).

So neither end is the bottleneck. What fails is the step between: **a reference noise's count
does not fully survive being blended with an unseen seed, and the fraction that survives is the
blend.** Raising it from 0.75 to 0.85 lifted pooled skill from +0.182 to +0.385 and turned every
remaining negative cell positive.

The error the blend removes is **scatter, not bias**. On the cells that were failing,
mean(counted − target) measured −0.24 and −0.75 — near zero. An earlier reading of those cells as
"landing too high" was wrong, and the intercept correction it implied would have fixed nothing.
That correction is recorded here because it was a real diagnostic mistake caught by measurement.

---

## 6. The architectural finding that unlocked everything

Every attempt before this was constrained to fail, and one measurement explains why:

```
   blend  ||z-eps||/sqrt(D)  ||z||/sqrt(D)
    0.75              1.112          1.000      <- where count control lives
```

The displacement that actually controls the count sits at **1.112**. Learned *additive*
directions collapse the image by **0.08**, and every run in this project was held to an anchor
budget of **0.05–0.07**. The working region is **14× further out** than the sampler was ever
allowed to go.

Distance was never the problem. `slerp` travels to 1.42 without collapsing because it holds ‖z‖
fixed; an additive `w·Δφ` at the same distance has left the Gaussian shell the U-Net was trained
on. So `L_anc`, the anchor hinge, was not a safeguard — **it enforced a budget that guaranteed
the sampler could never reach the region it was meant to protect.** Every differentiable-proxy
run and every policy-gradient run was searching a ball that does not contain the answer.

The fix is one projection: `norm_preserve` rescales `z` back to ‖ε‖ after the additive step, so an
arbitrarily large `w` lands on the shell instead of off it.

### …and its limit, found by trying it

Norm preservation is **necessary but not sufficient**. With the projection on and a two-sided
health guard, the policy-gradient run no longer collapses to a blank canvas — but whenever it
ventures out, a quarter of the images die and a quarter go blank, the adaptive radius shrinks in
response, and it settles at **0.035–0.073: exactly the cage the projection was built to lift.**

```
       block   reward   |c-n|  counted     bg  dead%  blank%  radius
       1-100   -8.448   13.19     5.88   0.57     25      25  0.8243
     200-300  -11.689   13.57     4.67   0.42     55       0  0.1865
     400-500   -0.475    6.83    17.62   0.74      0      18  0.0352
     700-801   -5.094    7.88    16.42   0.41     69       0  0.0560
```

Best block reaches |counted − n| = 6.83, still worse than the constant predictor's 5.00; the final
checkpoint is degenerate the other way, drawing 0 objects at every target (MAE 19.00, bottom row
of the four-arm figure).

**Why slerp works where a learned direction does not:** a *random* direction stays healthy on the
shell at any distance, but a *learned* direction concentrates energy and leaves the Gaussian
distribution even with ‖z‖ held fixed. slerp works because every point on the path is as Gaussian
as its endpoints — strictly stronger than merely equal norm.

---

## 7. How the sampler is actually trained

Not from a reward. **Six policy-gradient runs could not get a usable gradient from the detector**,
and a seventh with the cage lifted failed as described above.

Instead, per cell:

1. Generate a pool of 128 noises and count what the frozen model renders from each, with **two
   independent counters**.
2. For each target `n`, select the noise `r_{n,c}` the model demonstrably renders as that count.
3. Train Δφ by plain supervised regression to reproduce `slerp(ε, r_{n,c}, 0.85)`.

The generator is not in the loop, so a cell trains in **2.6 minutes** and reaches direction cosine
**+0.997**. Scored, the learned sampler nearly matches the selection scheme it distilled, so the
distillation is faithful rather than lossy.

### Per-cell calibration, six further cells

![Per-cell calibration, six cells](figures/percell_calibration_six_cells.png)

![Per-cell calibration, original four cells](figures/percell_calibration_four_cells.png)

---

## 8. Limitations, stated plainly

- **Generalises across seeds, not across cells.** A Δφ fitted on one colour/shape does not
  transfer. Trained on ten cells with orange and purple held out entirely, Δφ is *worse than
  untouched noise* on the unseen colours (−1.18, 95% CI [−2.34, −0.02]) while still gaining on
  the seen ones (+1.57, p < 0.0001). The method as it stands is a **per-cell calibration**.
- **Band 10–28 only.** The count-free flat-lay prompt never renders fewer than 8 objects at any
  noise, so targets 1–8 do not exist at any noise. The bar is therefore **5.00, not 2.50**, and
  these skill numbers are not comparable to 2.50-bar numbers elsewhere in the project docs.
- **Diversity cost 0.45** (section 4). Not free.
- **Per-cell skill is not stable across seed banks; the pooled estimate is.** On bank 90210 at
  blend 0.75 red/cross reads +0.360 and seven of ten cells are positive; on bank 24680, identical
  procedure, red/cross reads **+0.138** and ten of ten are positive, while the pooled figure
  barely moves (+0.170 vs +0.182). Eight seeds cannot rank cells against each other, so the
  per-cell column is a **spread, not a league table**.
- **red/triangle remains weak** at +0.060, despite the best slope in the table (1.00).
- **The pool is selected, not learned.** Δφ is learned; the reference noises it imitates come from
  counting a pool.
- **The RL conclusion rests on one run per guard configuration**, not a sweep.

### Measurement discipline that cost real time to learn

- **A single metric cannot validate a search that optimises that same metric.** A reference pool
  built on one prompt reported an oracle bound of +0.747; an independent colour counter found 92
  objects in images OWLv2 had scored as 0 — the search had selected for the detector's blind
  spot. Every evaluation since counts twice and reports the agreement. That is how OWLv2's
  blindness to pentagons (64 of 240 images read as 0–2 objects where the colour counter found a
  mean of 22) was caught before it reached a result.
- **A per-count-mean correlation is not per-image skill.** It misled this project three times.
- **The prompt sets the reachable band; the noise only modulates within it.** That is why the RL
  runs never found a count-reducing direction — under a count-free prompt there was none to find.

---

## 9. What is closed

Three routes were run to a measurement and are finished:

| route | outcome |
|---|---|
| Differentiable proxies | best per-image skill +0.154 |
| Policy gradient on a detector reward | 7 runs, all failed; mechanism now understood (§6) |
| Pooled (rather than per-cell) reference selection | negative at every blend |

All three failed for the same reason: the displacement budget (§6).

---

## 10. Reproducing these numbers

All commands run from the repository root.

```powershell
python scripts/percell_calibrate_v2.py
```

```powershell
python scripts/baseline_store.py --import-percal2 --build prompt --report
```

```powershell
python scripts/results_master.py
```

```powershell
python scripts/percell_v2_figure.py
```

```powershell
python scripts/arms_figure.py red/cross
```

Generated artefacts land under `runs/` (git-ignored). The copies used for this write-up are
checked in under [`docs/results/data/`](results/data) and [`docs/figures/`](figures).

---

## 11. Where to read more

- [`docs/findings.md`](findings.md) — the full findings file, including the routes that failed
  and why.
- [`docs/experiment_log.md`](experiment_log.md) — the chronological log, one entry per run.
- [`docs/architecture.md`](architecture.md) — the model and training code layout.

### A.6 Clean-shape references (`scripts/spec_quality.py`, `spec_multi.py --quality`)

Every pool image gets three quality scores: CLIP similarity to the count-free text "a {colour} {shape}", the share of shape pixels touching an 8-px border, and the spread of blob sizes. Checked by eye on red/cross, CLIP picks out the clean shapes and the border score picks out shapes cut off at the edge. Blob-size spread mostly picks out single crosses, so it is **not used**. With `--quality`, the references are chosen among pool noises whose count is within 1 of the target, ordered by CLIP − 50·border; noises off by 2 are used only when none are within 1.

The test covers 3 cells (red/cross, red/triangle, green/cross), 240 paired images, with routed K = 6, pair embeddings, 12k steps and a pool of 128:

| arm | MAE | CLIP |
|---|---|---|
| number in the prompt | 3.25 | 30.33 |
| routed, count-only references | 1.14 | 30.30 |
| **routed, clean references** | 1.23 | **31.03** |

- Clean vs count-only: CLIP **+0.73 [+0.51, +0.94]**, MAE −0.09 [−0.25, +0.08], not significant.
- Clean vs prompt: MAE +2.03 [+1.63, +2.44] and CLIP +0.71 [+0.42, +0.98].
- So choosing references by quality raises CLIP measurably and costs no significant counting accuracy. By eye, though, the gain is small: broken triangles and fused crosses are still there, because the frozen generator itself produces them.

![Old vs clean references](figures/specmain_clean_refs.png)

### A.7 Oracle bank (`spec_multi.py --exact --k 32`)

Each n uses every pool noise whose image had exactly n objects as a reference (OWLv2 = n and colour counter within 1, at most 32). The pilot covers 3 cells with 240 paired images.

| arm | MAE | exact |
|---|---|---|
| number in the prompt | 3.25 | 20% |
| current routed sampler (K = 6, blend 0.85) | 1.14 | 43% |
| bank lookup, blend 1.0 (no network) | 0.13 | 93% |
| bank, blend 0.95 (no network) | 0.72 | 59% |
| **bank, learned Δφ, blend 0.95** | 1.04 | 46% |

- The learned bank sampler beats the current one by +0.10 [−0.10, +0.30], which is **not significant**.
- At blend 1.0 the result is a lookup table, not a sampler: the seed only chooses which stored noise is used. Its 93% is therefore the ceiling of the idea.
- Keeping just 5% of the seed already costs most of that. On red/triangle exact counts fall from 100% to 45%.
- The count is fragile in the noise: a near-exact noise stops being exact under a small perturbation.
- Exact references are also scarce at high n (often 0–2 at n ≥ 8 out of 128).

**Conclusion.** Noise modification has reached its practical limit. Any variety that comes from the seed costs count accuracy. This motivates the move to other mechanisms.

## Part C — new directions

### C.1 Two-stage: black silhouettes, then colour in (`scripts/twostage_probe.py`, `scripts/twostage_eval.py`)

The pipeline has two stages:

- **Stage 1.** Render "{count} black {shape}" with the true count in the prompt.
- **Stage 2.** Colour the silhouette pixels in the target colour (a deterministic fill that keeps the shading), encode the image, and run one SDEdit step at timestep t with the colour prompt.

Without the fill (plain SDEdit), the crosses stay black even at t = 950: the colour counter finds nothing and CLIP drops to 24–25. With the fill, colour and image quality hold.

Results on 3 cells, 240 paired held-out images:

| arm | MAE | exact | CLIP | div |
|---|---|---|---|---|
| number in the prompt | 3.25 | 20% | 30.33 | 54.9 |
| **two-stage, colour-in, t = 300** | 2.73 | 25% | 29.63 | 50.4 |
| two-stage, colour-in, t = 500 | 2.86 | 23% | 29.91 | 51.2 |
| Δφ routed (A.2) | 1.14 | 43% | 30.30 | 46.3 |

- Against the prompt alone, two-stage gains **+0.53 [+0.15, +0.90]**. The gain comes from crosses: red/cross MAE 3.42 → 2.34 and green/cross 3.06 → 2.25. Triangles get worse (3.27 → 3.60), because black triangles render worse than red ones.
- Δφ remains better by 1.59 [1.22, 1.99].
- Repainting keeps the stage-1 count in about 65% of images for crosses and 33–39% for triangles.
- **The useful property:** stage 1 does not depend on colour (red/cross and green/cross have identical stage-1 counts). Anything that fixes the count in stage 1 therefore works per *shape* and serves every colour, which the per-cell Δφ cannot do. Counting a black-on-white silhouette is also cheap and exact (connected components) for crosses. Stars and diamonds render as textured or faceted objects, so the connected-component count breaks down for them.

![Two-stage vs prompt vs Δφ](figures/twostage_grid.png)

### C.2 Δφ on the silhouettes: one sampler per shape, every colour (`spec_multi.py --cells black/cross,black/triangle`)

The whole Part A recipe is moved to stage 1:

- **Reference pools.** One pool of 128 noises per *shape*, rendered as "{count} black {shape}", counted by OWLv2 and by black connected components.
- **Sampler.** Routed Δφ with K = 6, pair embeddings, 12k steps, blend 0.85.
- **Repaint.** The silhouettes are then coloured in and repainted with SDEdit at t = 300 (C.1).

**Two samplers (cross, triangle) serve all five colour/shape cells. Neither has seen any colour.**

Black silhouettes have exact references at every n. The coloured pools were nearly empty at n ≥ 8, so stage 1 is the easier place to control the count:

| stage 1 alone | MAE | exact |
|---|---|---|
| black/cross, prompt | 2.21 | 31% |
| black/cross, Δφ | 0.72 | 53% |
| black/triangle, prompt | 3.08 | 17% |
| black/triangle, Δφ | 1.04 | 46% |

Final coloured images: 5 cells, 400 paired held-out images, scored by OWLv2.

| arm | MAE | exact |
|---|---|---|
| number in the prompt | 3.62 | 20% |
| two-stage, no Δφ (C.1) | 2.54 | 28% |
| per-cell Δφ (A.2, one sampler per colour/shape) | 1.16 | 44% |
| **silhouette Δφ → colour in → SDEdit** | **0.86** | **52%** |

- **Gains of the silhouette pipeline:**
  - over the prompt: +2.76 [+2.41, +3.10]
  - over the per-cell Δφ: **+0.30 [+0.11, +0.49]**
  - over two-stage without Δφ: +1.69 [+1.40, +1.99]
- Per cell (prompt / per-cell Δφ / silhouette Δφ):

  | cell | prompt | per-cell Δφ | silhouette Δφ |
  |---|---|---|---|
  | red/cross | 3.42 | 1.15 | 0.71 |
  | green/cross | 3.06 | 0.82 | 0.71 |
  | blue/cross | 2.92 | 0.61 | **0.78** |
  | yellow/cross | 5.39 | 1.77 | 0.79 |
  | red/triangle | 3.27 | 1.44 | 1.30 |

  Blue/cross is the one cell where the per-cell sampler stays better. Yellow/cross improves the most, because the yellow-on-white images were the hardest for the prompt.
- **Image quality is unchanged:** CLIP 29.3–30.4, the same range as the prompt arm.
- **Diversity is lower.** It is 29–46 against 53–55 for the prompt arm.
- **All colours of one seed share the same layout,** because the silhouette is colour-blind. That is by design, but every colour inherits the same stage-1 mistakes.
- **OWLv2 agrees with the stage-1 count in 53–62% of images.** This was first read as counts lost in the repaint. C.5 shows it is mostly OWLv2 disagreeing with the black connected-component counter: the agreement is the same (54–68%) with no repaint at all.

**Why this matters for the spec.** Per-cell Δφ could not transfer to unseen colour/shape combinations (A.3). Removing colour from the stage the sampler controls fixes that for colours: one sampler per shape is enough. Shape transfer is not tested yet.

![Silhouette Δφ, one sampler per shape, coloured in](figures/silhouette_dphi_grid.png)

### C.3 Stars and diamonds as silhouettes (`twostage_probe.py --shapes star,diamond --tpls flatlay,cutout,matte,felt`)

**Question.** Can a different stage-1 wording make black stars and diamonds countable, the way black crosses are?

**Setup.** Pool noises 0–7 only (not the test bank), 10 counts, four wordings: flat lay, "cut from paper", "flat matte … silhouettes", "felt".

**Result.** No wording helps. OWLv2 MAE stays at 4.5–5.0 for stars and 4.9–5.9 for diamonds, against 2.6 for black crosses. Diamonds still render as faceted gems, so the connected-component count is 6–10 off. The silhouette pipeline therefore stays limited to crosses and triangles.

### C.4 Topology loss: differentiable β₀ on the silhouette (`countsampler/novel/losses/persistence.py`, `spec_multi.py --topo`)

**Question.** Can a persistent-homology count loss fine-tune the silhouette Δφ (C.2) beyond distillation?

**Method.**
- The soft object mask comes from the x̂0 latent through a linear latent→brightness map. The map is fitted on 20 decoded pool renders (R² 0.97), so the VAE stays out of the gradient path.
- The β₀ loss uses 0-dim persistence of the superlevel filtration. It pushes the n longest bars to persistence 1 and all other bars to 0 (TopoLoss-style).
- The distillation MSE stays on as an anchor.
- 600 fine-tune steps on black/cross, with 2 images per step through the frozen U-Net.

**The proxy is reliable.** On the silhouette Δφ's evaluation latents, mask β₀ is within 0.25 of the colour counter, and within 0.85 of the target (the counter itself is within 0.90).

**Result (black/cross, held-out bank, 80 images per arm):**

| arm | OWLv2 MAE | exact | CLIP |
|---|---|---|---|
| prompt | 2.21 | 31% | 30.3 |
| silhouette Δφ (C.2) | **0.72** | **53%** | 30.2 |
| + β₀, w 0.05, lr 5e-5 | 2.62 | 29% | 29.4 |
| + β₀, w 0.05, gradient projected to 8×8 layout | stopped: proxy error 2.2 by step 50 | | |
| + β₀, w 0.005, lr 1e-5 | 1.16 | 33% | 29.3 |

**Reading.**
- Every setting makes the sampler worse. The untouched sampler has a proxy error of 0.82–0.93. Any real β₀ step raises it, to ~2.2 within 50 steps at w 0.05.
- Projecting the gradient onto the low-frequency layout does not stop the damage. So the harmful directions are not only high-frequency noise.
- This is the same failure as Methods A–D (findings §4). A count loss back-propagated through the one-step generator finds directions that break the image before it finds ones that fix the count, even when the loss itself measures the count correctly.
- Topology works as a measurement here, but not as a training signal through the generator.

![Topology loss vs the distilled silhouette sampler](figures/topology_loss_grid.png)

### C.5 Repaint strength (`twostage_eval.py --paint --ts 0,150,300 --l1 k6rp_s12k_85`)

**Question.** Is the SDEdit repaint where counts get lost?

**Setup.** Same 5 cells and silhouette Δφ as C.2. At t=0 the colour-in image is used as is, with no SDEdit step.

| repaint t | MAE | exact | CLIP |
|---|---|---|---|
| 0 (colour-in only) | 0.84 | 52% | 29.97 |
| 150 | **0.80** | **54%** | 29.83 |
| 300 (C.2) | 0.86 | 52% | 29.96 |

**Reading.**
- t=150 beats t=300 by +0.06 [+0.01, +0.11]. It is level with t=0: +0.04 [−0.01, +0.10].
- The repaint is not the bottleneck. Stage 1 is: only 47% of silhouettes have the exact count. t=150 is used from here on.

### C.6 Count check at sampling (`spec_multi.py --verify`, then `twostage_eval.py --l1 k6rp_s12k_85v`)

**Idea.**
- The silhouette Δφ has up to K=6 reference routes per count. Normally it takes the route whose reference has the nearest layout.
- The count check tries the routes in order of layout similarity. It renders each black silhouette and counts its connected black components. It keeps the first route with exactly n components, and otherwise the closest.
- On a black-on-white image this counter is nearly exact. That is why the silhouette stage makes a test-time check practical: on coloured photos the counters disagree too often to act as a verifier.
- The verifier is the colour counter on the *black* image. The reported numbers are OWLv2 on the *final coloured* image, which is a different image and a different counter.
- Cost: at most 6 one-step stage-1 renders, and fewer when an early route passes.
- The true count is in the prompt throughout. No prompt is altered.

**Stage 1 (black silhouettes, OWLv2):**

| cell | Δφ | Δφ + count check |
|---|---|---|
| black/cross | 0.72 (53% exact) | **0.45 (69%)** |
| black/triangle | 1.04 (46%) | **0.89 (51%)** |

**Coloured (5 cells, 400 paired images, repaint t=150):**

| arm | MAE | exact | CLIP | diversity |
|---|---|---|---|---|
| prompt | 3.62 | 20% | 30.33 | 50.6 |
| per-cell Δφ | 1.16 | 44% | 30.30 | 41.4 |
| silhouette Δφ | 0.80 | 54% | 29.83 | 37.6 |
| **silhouette Δφ + count check** | **0.48** | **69%** | 29.73 | 36.8 |

- **Gains of the count check:**
  - over the silhouette Δφ: **+0.32 [+0.22, +0.42]**
  - over the per-cell Δφ: +0.68 [+0.51, +0.86]
  - over the prompt: +3.13 [+2.77, +3.51]
- **Per cell (MAE / exact):**
  - red/cross 0.53 / 65%
  - green/cross 0.30 / 74%
  - blue/cross 0.36 / 76%
  - yellow/cross 0.46 / 71%
  - red/triangle 0.75 / 57%
- CLIP and diversity are unchanged within noise.

**Ablation: is Δφ needed, or does the count check do all the work?** The `promptv` arm is plain rejection sampling with the same counter and the same budget. It renders the prompt from ε and, if the count is wrong, from up to 5 fresh noises, keeping the first exact one.

| | black/cross | black/triangle | 5 coloured cells |
|---|---|---|---|
| prompt + rejection (≤6 tries) | 0.80 | 2.19 | 1.02 (45% exact) |
| silhouette Δφ, 1 try | 0.72 | 1.04 | 0.80 |
| silhouette Δφ + count check (≤6 tries) | **0.45** | **0.89** | **0.48** |

- **Δφ + count check beats rejection sampling by +0.54 [+0.38, +0.70]** at the same budget.
- One Δφ sample is already better than six prompt-only tries.
- So the two parts work together. Δφ moves each candidate close to the right count, and the check removes the remaining misses. Rejection sampling alone rarely finds an exact count within 6 tries at n ≥ 6, especially for triangles.

**Control: is the silhouette stage needed for the check?** Here the same count check runs one-stage, on the per-cell coloured samplers, with the colour counter as verifier on the coloured image. Cells: red/cross, green/cross, red/triangle; 240 paired images.

| arm | MAE | exact |
|---|---|---|
| one-stage Δφ | 1.14 | 43% |
| one-stage prompt + check | 1.80 | 34% |
| one-stage Δφ + check | 0.84 | 59% |
| **silhouette Δφ + check → colour in** | **0.53** | **65%** |

- **Silhouette check over one-stage check: +0.32 [+0.13, +0.52].**
- On coloured images the verifier is easier to fool. For red triangles, the colour counter reaches MAE 0.11 on its own reading while OWLv2 still reads 1.27. Shading, shadows and touching shapes split or merge colour blobs.
- On black silhouettes the two counters agree far more, so a "pass" is more often a real pass.

![Count check at sampling](figures/count_check_grid.png)

### C.7 Cells no sampler was trained on (`twostage_eval.py --baseline --l1 k6rp_s12k_85v`)

**Question.** Does the colour-blind pipeline work on colour/shape cells that were never used for any sampler, reference or tuning?

**Setup.**
- Cells: orange/cross, purple/cross, blue/triangle, yellow/triangle, purple/triangle.
- Silhouette Δφ + count check, colour-in, repaint t=150.
- The baseline is the one-stage prompt from the same ε.
- 400 paired images.

| cell | prompt MAE | pipeline MAE | pipeline exact |
|---|---|---|---|
| orange/cross | 4.16 | **0.49** | 68% |
| purple/cross | 3.38 | **0.29** | 76% |
| blue/triangle | 3.25 | **0.70** | 57% |
| yellow/triangle | 5.58 | **0.69** | 60% |
| purple/triangle | 4.75 | **0.70** | 60% |
| **all** | 4.22 (19% exact) | **0.57 (64%)** | |

- **Gain over the prompt: +3.65 [+3.26, +4.03].**
- CLIP is unchanged (31.22 → 31.32).
- This is the spec's generalisation question (§6, unseen combinations), answered for colours: a new colour costs no training. Per-cell Δφ could not do this (A.3).
- Shapes still need their own silhouette sampler. Stars and diamonds have no usable silhouette yet (C.3).

![Unseen cells](figures/unseen_cells_grid.png)

### C.8 A bigger count-check budget (`spec_multi.py --verify --vpasses 2`)

**Setup.** 12 tries instead of 6. The second pass re-uses the 6 routes on a lightly jittered ε, slerp(ε, fresh, 0.3).

**Result.**
- Stage-1 silhouettes now pass the black-component counter 93% (triangles) and 97% (crosses) of the time.
- OWLv2 barely moves:
  - black/triangle 0.89 → 0.85
  - black/cross 0.45 → 0.50
  - coloured triangles 0.69–0.76 (6 tries: 0.69–0.75)
  - red/cross 0.53 → 0.46, orange/cross 0.49 → 0.47

**Reading.** The verifier is saturated. What is left is mostly disagreement between the verifier (connected black components) and OWLv2, not silhouettes with the wrong count. Six tries is enough. Beyond that, we need to know which counter is right; see C.9.

### C.9 Audit of the remaining errors

**Setup.** I looked at 30 final images from the 6-try pipeline (C.6/C.7) where OWLv2 ≠ target: seeds 0–2 of red/green/orange crosses and red/purple/yellow triangles.

**Most are not clear counter mistakes. The image's count is ambiguous:**
- **Crosses:** shapes cut off by the frame (a half cross at the edge), or a stray bar next to complete crosses. The black-component counter counts those parts; OWLv2 often does not.
- **Triangles:** torn fragments, slivers and triangles merged into irregular polygons. Neither counter is clearly right, because the objects are not clean triangles.

**Consequence.** A count check that only asks "n components?" passes silhouettes whose count is ill-defined. C.10 tests a stricter check that also rejects border-touching parts and fragments.

### C.10 Strict count check (`spec_multi.py --verify --vpasses 2 --strict`)

**Setup.** The check also counts each border-touching part and each fragment (< 0.35× the median part area) as an error. 12 tries; 6 cells (4 triangle, 2 cross); 480 paired images.

| check | MAE | exact | CLIP | diversity |
|---|---|---|---|---|
| 6 tries (C.6) | **0.64** | 61% | 30.67 | 38.3 |
| 12 tries (C.8) | **0.64** | 64% | 30.67 | 38.0 |
| 12 tries, strict | 0.77 | 59% | 31.17 | 26.7 |

**Result.** Negative: −0.13 [−0.23, −0.04] against the plain 6-try check.

**Reading.**
- Strictness makes the sampler prefer sparse, centred layouts. That costs diversity (38 → 27) and, for triangles, picks routes whose counts are worse.
- The plain 6-try check stays the method.
- The ambiguity found in C.9 is better handled by the counters than by rejecting layouts.

### C.11 Full table: silhouette Δφ + count check on all 12 colour × shape cells

**Setup.** Two silhouette samplers (black/cross, black/triangle), 6-try count check, colour-in, repaint t=150. Held-out bank, 80 images per cell. The prompt arm is the one-stage prompt from the same ε.

| cell | prompt MAE | pipeline MAE | pipeline exact |
|---|---|---|---|
| red/cross | 3.42 | 0.53 | 65% |
| green/cross | 3.06 | 0.30 | 74% |
| blue/cross | 2.92 | 0.36 | 76% |
| yellow/cross | 5.39 | 0.46 | 71% |
| orange/cross | 4.16 | 0.49 | 68% |
| purple/cross | 3.38 | 0.29 | 76% |
| red/triangle | 3.27 | 0.75 | 57% |
| green/triangle | 3.73 | 0.79 | 56% |
| blue/triangle | 3.25 | 0.70 | 57% |
| yellow/triangle | 5.58 | 0.69 | 60% |
| orange/triangle | 4.81 | 0.66 | 62% |
| purple/triangle | 4.75 | 0.70 | 60% |
| **all (960 pairs)** | **3.98 (18% exact)** | **0.56 (65% exact)** | |

- **Gain over the prompt: +3.42 [+3.18, +3.66].**
- The pipeline beats the prompt in every cell.
- Seven of the twelve cells were never used to train any sampler or choose any reference.

### C.12 Weaker pull toward the references (blend 0.75) with the count check

**Question.** Can a weaker blend recover diversity, with the count check making up for the looser counts?

**Stage 1, black silhouettes:**

| | black/cross | black/triangle |
|---|---|---|
| Δφ, blend 0.85 | 0.72 | 1.04 |
| Δφ, blend 0.75 | 0.94 | 1.54 |
| blend 0.85 + check | 0.45 | **0.89** |
| blend 0.75 + check | **0.33 (74% exact)** | 1.07 |

**Coloured, all 12 cells (960 pairs):**

| shape | blend 0.85 + check | blend 0.75 + check |
|---|---|---|
| crosses | 0.40 (div 34.0) | 0.41 (div 35.4) |
| triangles | 0.71 (div 40.8) | 0.84 (div 41.8) |
| all | **0.56** | 0.62 |

- 0.75 vs 0.85 overall: −0.06 [−0.14, +0.01], not significant.
- Diversity gains only about 1 point.

**Reading.**
- The diversity gap to the prompt arm (~50) does not come from the blend. Stage-1 silhouettes have diversity 45–56, and the colour-in lowers it.
- The gap is real, not only a pixel-std artefact. CLIP-embedding diversity is 1 − the mean cosine similarity between seeds of the same cell and count, using the 3 stored seeds × 10 counts × 12 cells. It drops about 20%: 0.093 for the prompt, 0.075 for the pipeline. Pixel std drops 26%.
- Blend 0.85 stays the setting. Diversity remains the pipeline's main cost.

### C.13 One silhouette sampler for both shapes (`scripts/joint_sil.py`)

**Setup.**
- One Δφ is trained on both black shapes. It uses each shape's own reference bank (K=6 per count) and a route embedding per (shape, n, k).
- The shape reaches Δφ only through the pooled prompt embedding.
- 24k steps, the same 12k per shape that each per-shape sampler got.
- Then the 6-try count check, colour-in, repaint t=150, on all 12 cells.

**Stage 1 (OWLv2):**
- black/cross: 0.78 one try, **0.26 (78% exact)** with the check.
- black/triangle: 1.02 one try, 0.99 with the check.

**Coloured, 960 pairs:**

| | per-shape samplers + check | joint sampler + check |
|---|---|---|
| crosses | 0.40 (72%) | **0.29 (76%)** |
| triangles | **0.71** (59%) | 0.82 (58%) |
| all | 0.56 (65%) | 0.56 (67%) |

- Joint vs per-shape: +0.00 [−0.07, +0.07], so the two are equivalent.
- CLIP is 30.7 vs 30.6, and diversity is 37.2 vs 37.4.

**Reading.**
- One sampler for every colour and both shapes matches two specialised ones. The pipeline is now a single Δφ plus a count check.
- The trade between shapes is small: crosses gain and triangles lose. Triangles have only 3 good references at n=10.

### C.14 Bigger black pools (256 noises) for the joint sampler (`spec_multi.py --pool 256 --selonly`, `joint_sil.py --pool 256 --tag joint256`)

**Setup.** Both black pools grow from 128 to 256 pool noises; the new prefix is unchanged. Black triangles now have 6 good references at every count, including n=10 (3 before). The joint sampler is retrained with the same recipe as C.13.

**Stage 1 (OWLv2, with the count check):** black/cross 0.26 (80% exact), black/triangle 0.91 (57%).

**Coloured, 960 pairs:**

| | joint, pool 128 | joint, pool 256 |
|---|---|---|
| crosses | 0.29 (76%) | **0.28 (77%)** |
| triangles | 0.82 (58%) | **0.56 (69%)** |
| all | 0.56 (67%) | **0.42 (73%)** |

- **Pool 256 over pool 128: +0.14 [+0.07, +0.22].**
- **Over the prompt (3.98): +3.56 [+3.33, +3.80].**
- CLIP is 30.7 and diversity 37.8, both unchanged.

**Reading.** The triangle gap was reference scarcity, not a limit of the method. This is the best configuration so far: one silhouette Δφ for every colour and both shapes, plus a 6-try count check.

![Joint sampler, pool 256](figures/joint256_grid.png)
