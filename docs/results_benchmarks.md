# Benchmark results: Method M (2026-12-16)

Final benchmark evaluation of the Method M sampler. Produced by `scripts/run_benchmarks.sh` and summarised by
`scripts/summarize_benchmarks.py` (outputs in `runs/bench/`, not committed: `summary.md`, per-run `metrics.json`,
`records.csv`, and every image for the YOLO pass).

## Models and settings

**Our pipeline**

| Role | Model | Identifier / settings |
|---|---|---|
| Generator (frozen) | SDXL-Turbo | `stabilityai/sdxl-turbo`, fp16 weights in bf16, 512×512, 2 steps (t = 999, 499) |
| Trained network | `LowBandSampler` (FiLM conv, `countsampler/novel/lowband.py`) | 1,078,660 parameters; edits only the coarse 16×16 band of the starting noise (4×4 average pool of the latent); inputs: the noise and n only; 128 channels, 4 dilated residual FiLM blocks (dilation 1, 2, 4, 1), n via sinusoidal log-n encoding + 4-layer MLP (hidden 256) into FiLM in every block; zero-initialised output; per-channel moment matching |
| Checkpoint | — | `runs/m_long_rmsprop_sdxl/sampler_step001208.pt`, chosen **before** this evaluation by mean count error on selection seeds 200–207 (apple, dog, cup, sheep) |
| Training signal | OWLv2 (frozen) | `google/owlv2-base-patch16-ensemble`, score threshold 0.2, instance selection (NMS, containment, group boxes), balanced rank hinge; plus pair (0.5), whiteness (0.1) and band anchor (10) terms; per-image unit gradients |
| Training recipe | — | RMSprop, lr 2e-4 constant, 16 images per update, 1208 updates; seed pool growing 64 → 512; classes apple, banana, orange, dog, cat, car, bicycle, bird (cup, sheep held out); prompt "{count in words} {object}" |

**Evaluation**

| Role | Model | Identifier / settings |
|---|---|---|
| Main counter (independent of training) | YOLOv9 | `yolov9e.pt`, ultralytics 8.4.242, confidence 0.25 (default); counts boxes of the target COCO class (Make It Count's CoCoCount protocol) |
| Second counter (**not** independent) | OWLv2 | same weights as the training critic, standard detection: threshold 0.3, NMS 0.5 |
| Image–text agreement | CLIP | `openai/clip-vit-base-patch32` (CLIP score, YOLO pass only) |
| Software / hardware | — | torch 2.11.0+cu128, transformers 5.24.1, diffusers 0.43.0; one RTX 5070 Ti 16 GB |

**Protocol.** Every prompt × 4 seeds (0–3), the same starting noise for both rows. Rows: the prompt alone
(z = ε) and Method M. An image is correct only if every object in its prompt has the requested count. Accuracy is the
mean ± std over the 4 seeds. Benchmarks: CoCoCount (Make It Count, 200 prompts, counts 2–10) and our D2D-style
reconstructions (`benchmarks/`, 400 prompts each; D2D's own files are not public, so these are **not** official D2D
numbers): Small (1 object, counts 1–10), Multi (2 objects, 1–9 each; the sampler gets the total count), Large
(counts 11–20, outside the sampler's training range 1–10).

## Results (YOLOv9, independent counter)

| Benchmark | Row | Exact % | Mean \|error\| | Bias | Error n 7–10 | Exact, unseen classes | CLIP |
|---|---|---|---|---|---|---|---|
| CoCoCount | prompt alone | 32.8 ± 1.8 | 1.90 | +1.10 | 3.80 | 30.5 | 32.64 |
| CoCoCount | **Method M** | **36.8 ± 4.4** | **1.42** | **+0.24** | **2.55** | **35.3** | 32.40 |
| D2D-Small | prompt alone | 28.1 ± 4.5 | 2.58 | +1.45 | 4.36 | 27.1 | 31.47 |
| D2D-Small | Method M | 25.9 ± 2.1 | **2.23** | **+0.59** | **3.65** | 26.6 | 31.26 |
| D2D-Multi | prompt alone | 3.1 ± 0.9 | 2.79 | −0.16 | 4.14 | 2.7 | 36.08 |
| D2D-Multi | Method M | 2.7 ± 0.4 | 2.75 | −0.64 | 4.20 | 2.6 | 35.81 |
| D2D-Large | prompt alone | 4.1 ± 0.8 | 6.82 | −0.86 | – | 3.5 | 32.28 |
| D2D-Large | Method M | 3.7 ± 1.0 | 6.76 | −2.96 | – | 3.1 | 32.00 |

"Unseen classes" = images whose objects were not among the 8 training classes (CoCoCount: 600 of 800 images).

## Results (OWLv2, same weights as the training critic)

| Benchmark | Row | Exact % | Mean \|error\| | Bias | Error n 7–10 |
|---|---|---|---|---|---|
| CoCoCount | prompt alone | 31.4 ± 2.5 | 2.29 | +1.83 | 5.02 |
| CoCoCount | Method M | **36.6 ± 2.9** | **1.88** | +1.25 | **4.01** |
| D2D-Small | prompt alone | 26.4 ± 2.8 | 3.65 | +2.73 | 6.55 |
| D2D-Small | Method M | 22.5 ± 1.1 | **3.34** | +2.16 | **5.85** |
| D2D-Multi | prompt alone | 2.4 ± 0.7 | 3.61 | +1.06 | 5.26 |
| D2D-Multi | Method M | 2.4 ± 0.9 | 3.59 | +0.93 | 5.11 |
| D2D-Large | prompt alone | 1.9 ± 0.2 | 11.30 | +5.97 | – |
| D2D-Large | Method M | 2.9 ± 1.4 | **9.43** | +3.63 | – |

## Paired significance (same prompt and seed in both rows)

Exact: images Method M fixes vs breaks, two-sided sign test. Error: per-image |error| difference, Wilcoxon signed-rank.

| Benchmark | Counter | Fixed / broken | p (exact) | p (error) | Reading |
|---|---|---|---|---|---|
| CoCoCount | YOLO | 146 / 114 | 0.054 | 3.6e-8 | error clearly lower; exact gain borderline |
| CoCoCount | OWLv2 | 142 / 100 | 0.008 | 5.8e-6 | both better |
| D2D-Small | YOLO | 171 / 206 | 0.080 | 2.1e-4 | error lower; exact slightly worse (borderline) |
| D2D-Small | OWLv2 | 143 / 206 | 0.001 | 5.5e-3 | error lower; exact worse |
| D2D-Multi | YOLO | 33 / 39 | 0.56 | 0.71 | no effect |
| D2D-Multi | OWLv2 | 32 / 32 | 1.00 | 0.76 | no effect |
| D2D-Large | YOLO | 55 / 61 | 0.64 | 0.47 | no effect |
| D2D-Large | OWLv2 | 44 / 28 | 0.076 | 5.4e-9 | error lower (training counter only) |

## Comparison with Make It Count (CountGen)

From Binyamin et al. (arXiv 2406.10210), Table 1 and Appendix: CoCoCount, YOLOv9 counter.

| Method | Base model | CoCoCount exact (YOLOv9) | Time per image |
|---|---|---|---|
| SDXL, prompt alone | `stable-diffusion-xl-base-1.0` | 28 % | ~8 s (A100 80 GB) |
| Make It Count (CountGen) | `stable-diffusion-xl-base-1.0` + per-image layout optimisation | **50 %** (human: 54 %) | ~36 s (A100 80 GB) |
| SDXL-Turbo, prompt alone (ours) | `stabilityai/sdxl-turbo`, 2 steps | 32.8 % | 0.11 s (RTX 5070 Ti) |
| Method M (ours) | `stabilityai/sdxl-turbo`, 2 steps + 1.1 M-parameter sampler | 36.8 % | 0.11 s (sampler adds no measurable time) |

Method M does **not** beat Make It Count on accuracy (+4 points over its base model vs their +22). It is a different
trade-off: one forward pass of a small network instead of per-image optimisation, about 300× faster (different GPUs,
so an order of magnitude only). Differences in setup: base model and resolution, seeds (they use each record's seed;
we use seeds 0–3), and the exact YOLOv9 weights (they state only "default settings").

## Conclusions

1. **Method M reduces count error on single-object prompts at no extra cost.** On CoCoCount the mean error falls
   25 % (1.90 → 1.42, p = 3.6e-8), the over-count bias almost disappears (+1.10 → +0.24) and the error at n = 7–10
   falls by a third (3.80 → 2.55). Exact accuracy rises 32.8 → 36.8 % (p = 0.054 with YOLO, 0.008 with OWLv2).
   The gain holds on classes never seen in training (30.5 → 35.3 %). Image–text agreement is unchanged (CLIP).
2. **On D2D-style scene prompts the error still falls, but exact accuracy does not rise** (YOLO 28.1 → 25.9 %,
   p = 0.08; OWLv2 26.4 → 22.5 %, p = 0.001). The sampler applies about the same "fewer objects" correction to every
   seed. With these prompts 30–40 % of images already undershoot at n ≥ 5, and the correction pushes them further
   (at n = 6 the undercount share grows from 29 % to 42 %). The sampler sees only the noise and n, so it cannot tell
   which seeds overshoot. Giving it the prompt-alone count k₀ (one extra pass) is the natural next step; it must
   then be compared with best-of-2 seed selection at equal compute.
3. **Out of scope, no effect:** two-object prompts (D2D-Multi; the sampler takes one count) and counts 11–20
   (D2D-Large; outside the training range). YOLO also undercounts large crowds, so D2D-Large exact numbers are low for
   every row.
4. **Compared with Make It Count,** Method M closes about a fifth of the accuracy gap to a per-image optimisation
   method at a tiny fraction of its cost.

## Limitations

- The OWLv2 results use the training critic's weights; the YOLO results are the independent ones. A third counter
  (CountGD) or a blind human count of a subset would strengthen the claims.
- One trained model and one checkpoint; run-to-run variance of training was large in the overfit tests
  (`docs/experiment_log.md`).
- 4 of the sampler's 8 training classes (car, cat, dog, bird) and apple are CoCoCount classes; the "unseen classes"
  column separates them.
- D2D-style sets are reconstructions from the D2D paper's description.
