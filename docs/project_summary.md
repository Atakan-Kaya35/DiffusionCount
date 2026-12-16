# Count-conditioned noise sampler: project summary

16 December 2026 · Murat Şengül

A 1.1 M-parameter network that edits only the coarse part of SDXL-Turbo's starting noise cuts CoCoCount count error by 25 % (1.90 to 1.42, counted by YOLOv9) at no extra generation cost. Exact accuracy rises from 32.8 % to 36.8 % (p = 0.054). On D2D-style scene prompts the error also falls, but exact accuracy does not rise.

## Goal and setup

Text-to-image models miscount: "ten apples" often gives 15 to 20. We train a small sampler that changes the initial noise of a frozen few-step generator so the image holds the requested number n of objects. Only the sampler is trained; the generator stays frozen.

- **Generator:** SDXL-Turbo (`stabilityai/sdxl-turbo`), 512 px, 2 denoising steps (t = 999, 499), bf16, frozen. The count is written in the prompt ("five apples").
- **Sampler input:** the starting noise and n only. It never sees the prompt text.
- **What it edits:** the coarse 16×16 band of the 64×64 latent noise (4×4 block means). The fine detail of the noise is left untouched.
- **Training signal:** a frozen OWLv2 detector (`google/owlv2-base-patch16-ensemble`) counts objects in the decoded image. Its gradient flows back through the VAE and SDXL-Turbo into the sampler.
- **Evaluation:** YOLOv9 (`yolov9e.pt`), a detector the sampler never trained against, on CoCoCount and D2D-style benchmarks.

## Development process

The working recipe came from about 40 logged runs between 25 November and 16 December 2026 (all in [experiment_log.md](experiment_log.md)). Most changes fixed a failure the previous run exposed.

1. **Original plan, Methods A, B, C (SD-Turbo).** These used soft counts read from attention maps or a density counter. They were set up and smoke-tested, then set aside in favour of a detector-based signal.
2. **Attention count is gamed.** A differentiable version of Make It Count's attention count was easy to fool: fragmented apples and stems counted as objects. We switched the training signal to OWLv2 on the decoded image.
3. **The coarse noise can set the count.** Optimising the coarse noise of one fixed seed reached exactly 5 apples, so the band carries enough control.
4. **Noun-only prompts fail; put the count in the prompt.** With "apples" alone SDXL draws a wall of 19 to 27 objects and the sampler learned to ignore n. With "five apples" the prompt alone is 40 % exact and per-seed noise editing reaches 71 %.
5. **Fresh noise every step does not learn; returning noises do.** An overfit test on 8 fixed seeds cut error from 2.80 to 0.95 and transferred to unseen seeds (2.94 to 1.46). Training then used a growing pool of seeds that come back.
6. **Finer noise bands fool the detector.** Editing the 32×32 or 64×64 bands hit OWLv2's count 13 of 14 times, but by eye the hits were fakes. Edits stay in the 16×16 band.
7. **Ten transformer variants never beat the conv.** Patch, hybrid, attention-augmented and mixture-of-experts samplers either took shortcuts (one edit for every n) or matched the 1.1 M conv at 8 M parameters. Their gaps were within run-to-run noise.
8. **The gradient is the bottleneck, not the model.** Per-seed optimisation solves 55 of 80 overfit cases; the best sampler reaches 23 to 33. Diagnostics showed the count gradient changes direction completely after a 10 % move of the noise (cosine about 0). Smoothing it by averaging over random image views did not help.
9. **Optimiser follows from that.** Momentum and weight averaging cancel these near-random pushes. RMSprop without momentum and 16 images per update gave the best overfit runs (unseen error 1.72 vs 2.73 for AdamW).
10. **Long multi-object run.** Eight classes, seed pool 64 to 512. Error fell until step 1208, then swung without further gain. Checkpoint 1208 was chosen on held-out selection seeds before any benchmark run.

## Best model: the low-band FiLM sampler

The best model is a 1,078,660-parameter residual conv network (`LowBandSampler`, [`countsampler/novel/lowband.py`](../countsampler/novel/lowband.py)). It adds a learned edit δ to the coarse noise only, and its output layer starts at zero, so training begins from the plain prompt.

![Method M architecture: trained sampler and frozen training chain](figures/architecture.png)

The requested count enters as a sinusoidal encoding of log n plus log n and n/10, passed through a 4-layer MLP (hidden size 256). The result scales and shifts the features of every conv block. Moment matching keeps each channel's mean and spread equal to the original noise, so the edit rearranges the noise instead of brightening or darkening it.

| Training setting | Value |
| --- | --- |
| Optimiser | RMSprop (no momentum), learning rate 2e-4, constant, no weight averaging |
| Batch | 16 images per update (gradient accumulation 8) |
| Length | 1208 updates (best checkpoint of a 2180-step run), about 18 s per update, about 6 h on one RTX 5070 Ti |
| Data | 8 classes (apple, banana, orange, dog, cat, car, bicycle, bird); counts 1–10, high counts weighted up to 2×; a pool of 64 to 512 returning noises |
| Loss (weight) | balanced rank hinge on OWLv2 boxes (1.0), count order between n values (0.5), noise whiteness (0.1), anchor keeping the edit near the original noise (10) |
| Gradient handling | each image's gradient normalised to unit length; the noise-only terms clipped separately |

## Current results

Method M lowers count error on single-object prompts on both benchmarks, but raises exact accuracy only on CoCoCount. Each prompt was run with 4 seeds (1,600 images per row on D2D-style sets, 800 on CoCoCount), with the same starting noise for both rows. Full tables: [results_benchmarks.md](results_benchmarks.md); raw counts: [results/bench/](results/bench/).

| Benchmark (YOLOv9 counter) | Exact %, prompt alone → Method M | Mean \|error\|, prompt alone → Method M | Bias (counted − asked) | p exact / p error |
| --- | --- | --- | --- | --- |
| CoCoCount (200 prompts, n 2–10) | 32.8 → **36.8** | 1.90 → **1.42** | +1.10 → +0.24 | 0.054 / 3.6e-8 |
| D2D-style Small (400, n 1–10) | 28.1 → 25.9 | 2.58 → **2.23** | +1.45 → +0.59 | 0.080 / 2.1e-4 |
| D2D-style Multi (400, 2 objects) | 3.1 → 2.7 | 2.79 → 2.75 | −0.16 → −0.64 | 0.56 / 0.71 |
| D2D-style Large (400, n 11–20) | 4.1 → 3.7 | 6.82 → 6.76 | −0.86 → −2.96 | 0.64 / 0.47 |

P-values are paired: a sign test on images fixed versus broken, and a Wilcoxon test on per-image error. D2D-style sets are our reconstructions from the D2D paper, not its official files.

- **High counts improve most.** On CoCoCount the error at n = 7–10 falls from 3.80 to 2.55.
- **The gain transfers to unseen classes.** On the 15 CoCoCount classes outside training, exact accuracy rises from 30.5 % to 35.3 %.
- **Image quality holds.** CLIP score is 32.64 vs 32.40 on CoCoCount and 31.47 vs 31.26 on D2D-Small.
- **The second counter agrees.** With OWLv2 (the training critic's weights, so not independent) CoCoCount rises from 31.4 % to 36.6 % (p = 0.008), and D2D-Small exact falls from 26.4 % to 22.5 % (p = 0.001).
- **By eye the changes are real.** The prompt alone fills the frame with a tiled crowd; Method M draws fewer, larger objects in a composed scene.

![CoCoCount examples, same prompt and seed: prompt alone (top) vs Method M (bottom), counted by YOLOv9](figures/cococount_examples.png)

*Picked examples: Method M is exact and the prompt alone is off by 3 or more in 31 of 800 CoCoCount images.*

**Against Make It Count.** Make It Count optimises each image during generation on full SDXL. It is far more accurate, and about 300 times slower (different GPUs, so an order of magnitude only):

| Method | Base model | CoCoCount exact (YOLOv9) | Time per image |
| --- | --- | --- | --- |
| SDXL, prompt alone | `stable-diffusion-xl-base-1.0` | 28 % | ~8 s, A100 |
| Make It Count | same + per-image layout optimisation | **50 %** | ~36 s, A100 |
| SDXL-Turbo, prompt alone | `stabilityai/sdxl-turbo`, 2 steps | 32.8 % | 0.11 s, RTX 5070 Ti |
| Method M | same + 1.1 M-parameter sampler | 36.8 % | 0.11 s, RTX 5070 Ti |

Make It Count figures are from its paper (arXiv 2406.10210, Table 1 and appendix).

## Conclusions, limitations and next steps

The sampler learned one main move: fewer, larger objects. That fixes overshooting, which dominates CoCoCount, but it cannot tell which seeds will undershoot.

- **Why D2D does not improve.** With D2D's "a realistic photo of a scene with…" prompts, 30 to 40 % of images already undercount at n ≥ 5. The same correction pushes them further (at n = 6 the undercount share grows from 29 % to 42 %).
- **Out of scope:** two-object prompts (the sampler takes one count) and 11 to 20 objects (outside training). Both show no effect.
- **Limitations.** One trained model and one checkpoint; training runs varied by about ±7 of 80 exact hits. Four of the eight training classes (car, cat, dog, bird) and apple are CoCoCount classes; the unseen-class figure separates them. Only one fully independent counter (YOLOv9).

Next steps, in order of value for the report:

1. **Blind human count of about 100 CoCoCount images,** to confirm the YOLOv9 result with a third, independent judge.
2. **Give the sampler the prompt-alone count k₀** (one extra pass). It would know whether a seed over- or undershoots. Compare it with best-of-2 seeds at equal compute, and score with a counter not used to compute k₀.
3. **Train on per-seed solutions instead of the raw gradient.** Per-seed optimisation already reaches 55 of 80 cases. Regressing the sampler onto those solved noises replaces the rough count gradient with a smooth target.
