# Configuration reference

## How configs work

Configs are YAML files in `configs/`, loaded by `countsampler/utils/config.py`.

- **Inheritance:** a file may start with `defaults: base.yaml` (or a list of files). Parents load first and the child overrides them key by key.
- **Overlays:** pass `--config` several times. Later files win: `--config configs/method_a.yaml --config configs/gpu_8gb.yaml`.
- **Command-line overrides:** `--set key.sub=value`. Values are parsed as YAML, so `--set train.steps=200`,
  `--set "generator.timesteps=[999,499]"`, `--set data.include_count=false` and `--set train.resume=null` all work.
  Quote anything with brackets or spaces.
- **Reproducibility:** each run writes its fully resolved config to `runs/<name>/config.yaml`.
  Sampler checkpoints also store it, so `scripts/evaluate.py --ckpt ...` needs no `--config`.

| File | Purpose |
|---|---|
| `configs/base.yaml` | shared defaults for everything |
| `configs/method_a.yaml`, `configs/method_b.yaml`, `configs/method_c.yaml` | one per method (inherit base) |
| `configs/counter.yaml` | counter training for Method B (inherits base) |
| `configs/sdxl_turbo.yaml` | overlay: SDXL-Turbo with its layer names |
| `configs/gpu_8gb.yaml` | overlay: smaller micro-batches for 8 GB cards |
| `configs/method_m.yaml` | Method M (MIC count + low-band sampler), SD-Turbo by default |
| `configs/method_m_sdxl.yaml` | overlay: Method M on SDXL-Turbo (MIC's layer) |
| `configs/experiments/m_multi_owl_large.yaml` | overlay: 20 objects × counts 1–10, OWLv2 loss, ~1.08 M-parameter sampler, cosine schedule |
| `configs/experiments/m_multi_owl_v2.yaml` | overlay on `m_multi_owl_large.yaml`: log-ratio count, boundary hinge, pairwise ordering, whiteness, anchor ×10, separate gradient budgets |
| `configs/experiments/m_overfit_apples_n5.yaml` | overlay: overfit test, "apples" with n = 5 |

**OPEN** marks open choices in spec §9. Set them with the offline scan or by sweeping.
Keeping this page complete is enforced by `tests/test_docs.py`.

## experiment

| Key | Default | Description |
|---|---|---|
| `experiment.name` | `default` (per method: `method_a`, …) | run directory name under `output_dir` |
| `experiment.output_dir` | `runs` | root for run directories |
| `experiment.seed` | 0 | seeds Python, NumPy, PyTorch, the prompt sampler and the noise generator |
| `experiment.device` | `auto` | `auto`, `cuda`, `cuda:1`, `cpu` |
| `experiment.wandb` | false | also log to Weights & Biases |
| `experiment.wandb_project` | `count-sampler` | W&B project name |

## generator (frozen G, §1)

| Key | Default | Description |
|---|---|---|
| `generator.model_id` | `stabilityai/sd-turbo` | Hugging Face model id |
| `generator.family` | `auto` | `sd`, `sdxl`, or `auto` (`sdxl` if the id contains "xl") |
| `generator.variant` | `fp16` | weight-file variant to download (falls back to the default files) |
| `generator.dtype` | `bfloat16` | compute dtype of the frozen model. bf16 avoids fp16 gradient underflow |
| `generator.resolution` | 512 | image size. The latent is 4 × res/8 × res/8 |
| `generator.timesteps` | `[999]` | unrolled steps. `[999, 499]` = first two steps |
| `generator.input_scaling` | `pipeline` | first U-Net input: `pipeline` (√(1−ᾱ_T)·z, exactly the diffusers Turbo pipelines) or `identity` (z, literal Eq. 1). See [spec_decisions.md](spec_decisions.md) |
| `generator.gradient_checkpointing` | true | recompute U-Net activations in backward |
| `generator.min_alpha_bar` | 1e-4 | clamp for ᾱ_t in Eq. 1 |
| `generator.vae_id` | (unset) | optional separate VAE repo, e.g. `madebyollin/sdxl-vae-fp16-fix` for fp16 SDXL |

## data (prompts, §1 and §7)

| Key | Default | Description |
|---|---|---|
| `data.n_max` | 10 | N_max. Counts are 1…N_max |
| `data.colors` | red, green, blue, yellow, orange, purple | colours in prompts. The hard counter has hue ranges for these and black |
| `data.train_shapes` | circle, square, triangle, star, hexagon | shapes used for sampler training |
| `data.heldout_shapes` | pentagon, diamond, cross | shapes held out for testing (§7) |
| `data.templates` | three templates | prompt templates with `{count}`, `{color}`, `{shape}`. The object word is the (pluralised) shape |
| `data.count_format` | `word` | `word` ("three") or `digit` ("3") |
| `data.include_count` | true | `false` = §7 ablation: the number is removed from the prompt |
| `data.prompt_mode` | `shapes` | `shapes` ("three red circles") or `object` (noun only, never a number: "apples"; Method M) |
| `data.objects_file` | null | JSON with the object list, train/heldout split and counts (e.g. `configs/objects/countable_objects.json`); overrides `data.objects` / `data.heldout_objects` |
| `data.objects` | (Method M: `[apple]`) | training nouns for `prompt_mode: object` |
| `data.heldout_objects` | (Method M: `[banana]`) | test nouns for `prompt_mode: object` |
| `data.counts` | null | allowed counts n for `prompt_mode: object` (null = 1…N_max) |
| `data.object_template` | `"{object}"` | prompt template for `prompt_mode: object`; `"{count} {object}"` writes the sampler's own n into the prompt ("five apples", singular "one apple"); see `configs/experiments/m_count_prompt.yaml` |
| `data.object_templates` | null | several prompt formats for `prompt_mode: object`, one drawn per prompt set (each must contain `{count}`); unset = the single `object_template`. Evaluation scripts still use `object_template` |
| `data.count_weights` | null | sampling weight per entry of `data.counts` (object prompts), e.g. more high-n images |
| `data.plural` | true | use the plural noun ("apples") for every n |

## sampler (Δφ, §2.1)

| Key | Default | Description |
|---|---|---|
| `sampler.w` | 1.0 | **OPEN.** Mixing weight w |
| `sampler.base_channels` | 64 | width of the first level |
| `sampler.channel_mult` | `[1, 2, 2]` | channel multipliers per level (one stride-2 downsample per extra level) |
| `sampler.blocks_per_level` | 1 | FiLM residual blocks per level |
| `sampler.mid_attention` | true | global self-attention at the lowest resolution |
| `sampler.cond_dim` | 256 | condition vector size |
| `sampler.count_embed_dim` | 64 | size of the sinusoidal log n encoding |
| `sampler.count_embed_max_freq` | 64.0 | highest frequency of that encoding |
| `sampler.text_embed_dim` | 128 | projection size of c̄ |
| `sampler.use_text` | true | condition on c̄ as well as n |
| `sampler.type` | `unet` | `unet` (CountNoiseSampler, §2.1), `lowband` (countsampler/novel/lowband.py) or `patch` (countsampler/novel/patch_sampler.py: transformer over 8×8 noise patches, writes the coarse band only); `lowband` and `patch` see only the noise and n |
| `sampler.patch` | 8 | patch: latent patch size per token (64×64 latent → 64 tokens) |
| `sampler.width` | 256 | patch: token width |
| `sampler.depth` | 6 | patch: number of adaLN-Zero transformer blocks |
| `sampler.heads` | 4 | patch: attention heads |
| `sampler.mlp_ratio` | 4.0 | patch: MLP hidden size / width |
| `sampler.pos` | `rel` | patch: `rel` = relative-offset attention bias (translation-equivariant), `abs` = fixed sin-cos added to tokens (let the head paint one fixed pattern for every noise), `none` |
| `sampler.qk_norm` | true | patch: RMS-normalise queries and keys in attention |
| `sampler.cond_tokens` | true | patch: also add the count embedding to every token (n affects the features from step 0; adaLN-Zero alone starts with no n influence) |
| `sampler.input` | `full` | patch: `full` = tokens are patches of the whole noise; `coarse` = tokens are blocks of the coarse 16×16 band only (what the sampler edits); with `coarse`, `patch: 4` gives one coarse cell per token (256 tokens) and `patch: 8` gives 2×2 cells (64 tokens) |
| `sampler.stem` | `linear` | patch: `linear` = one Linear per token; `conv` = hybrid conv stem (needs `input: coarse`, `patch` = `pool`) making one token per coarse cell |
| `sampler.stem_layers` | 2 | patch: number of 3×3 convs in the conv stem |
| `sampler.head_experts` | 1 | patch: K > 1 = K edit experts in the output head, mixed by softmax(mix(n)/`mix_temp`) — an n-routed mixture-of-experts head |
| `sampler.mix_temp` | 1.0 | patch: softmax temperature of the expert mix (lower = sharper routing by n) |
| `sampler.routing` | `learned` | patch expert head: `learned` = softmax(mix(n)/T); `rbf` = fixed overlapping Gaussian bumps over log n (cannot collapse; each expert learns from counts near its centre) |
| `sampler.pool` | 4 | lowband: edits the k×k block means of the noise (16×16 at 512 px) |
| `sampler.channels` | 64 | lowband: conv width |
| `sampler.dilations` | `[1, 2, 4]` | lowband: one FiLM conv block per dilation |
| `sampler.cond_layers` | 2 | lowband: number of Linear layers in the count MLP (SiLU between them) |
| `sampler.cond_hidden` | `cond_dim` | lowband: hidden width of the count MLP |
| `sampler.attn_layers` | 0 | lowband: FiLM-conditioned global attention blocks (relative positions, QK-norm, zero-init gates) after the conv blocks — a hybrid conv + transformer |
| `sampler.attn_heads` | 4 | lowband: heads in those attention blocks |
| `sampler.attn_gate_init` | 0.0 | lowband attention blocks: 0 = scalar gates start closed (open very slowly); 1 = gates open with zero-init output projections (branch is 0 at init but trains at the normal rate) |
| `sampler.count_scale` | 10.0 | lowband: raw count feature n / count_scale |
| `sampler.moment_match` | true | lowband / patch: each channel of the edited small noise keeps the seed's mean and std |

## geometry (§2.2)

| Key | Default | Description |
|---|---|---|
| `geometry.delta` | 0.3 | **OPEN.** δ, anchor radius in normalised distance |
| `geometry.g` | `log` | `log` or `lin` target metric |
| `geometry.ord_form` | `regression` | `regression` (Eq. 5) or `rank` (Eq. 6) |
| `geometry.rank_margin` | 0.05 | μ in Eq. 6 |
| `geometry.over` | `sampled` | `sampled` (the J sampled counts, §7) or `all_counts` (1…N_max, Eq. 5 literally) |
| `geometry.band_delta` | 0.5 | Method M: radius of the anchor `anc_low` on the small noise |
| `geometry.white_lags` | `[1, 2]` | Method M: lags of the neighbour correlations in the whiteness term `white` |
| `geometry.white_q` | 2.0 | Method M: `white` only penalises correlations beyond q standard deviations of real noise |
| `geometry.ndiff_margin` | 0.5 | Method M term `ndiff`: the coarse edits for two counts of the same noise are penalised when their cosine exceeds this |
| `geometry.shared_momentum` | 0.99 | term `shared`: momentum of the running-mean edit per n; an edit lining up with it (one pattern for every noise) is penalised |
| `geometry.cos_floor` | 0.02 | shortcut terms: edits much smaller than this (d_low units) get ~0 cosine |

## train (sampler training, §7)

| Key | Default | Description |
|---|---|---|
| `train.steps` | 6000 | optimiser steps |
| `train.eps_per_batch` | 2 | base noises per micro-batch |
| `train.counts_per_eps` | 4 | J: counts per base noise, label count included. U-Net batch = `eps_per_batch × counts_per_eps` |
| `train.grad_accum` | 1 | micro-batches per optimiser step |
| `train.lr` | 1e-4 | AdamW learning rate |
| `train.optimizer` | `adamw` | `adamw` or `rmsprop` (no momentum unless `train.momentum` > 0; `train.rms_alpha` 0.99) |
| `train.weight_decay` | 0.0 | optimiser weight decay (decoupled for AdamW, L2 for RMSprop) |
| `train.betas` | (unset → [0.9, 0.999]) | optional AdamW betas |
| `train.warmup_steps` | 100 | linear learning-rate warm-up |
| `train.lr_schedule` | `constant` | after warm-up: `constant` or `cosine` (decays to `min_lr_ratio` × lr at `train.steps`) |
| `train.reg_grad` | `joint` | `joint`: one backward on the total loss; `separate`: noise-only terms (anchor, whiteness) get their own gradient, clipped to `reg_grad_clip` and added after the main gradient is clipped |
| `train.reg_grad_clip` | 1.0 | norm limit of the noise-only gradient with `reg_grad: separate` |
| `train.per_image_grad` | false | `true`/`unit`: backprop the loss through the generator as one unit-length gradient per image (∂L/∂z_i / ‖∂L/∂z_i‖); `loss`: the same direction scaled by the image's count loss / batch mean, so badly wrong images push harder |
| `train.ema_decay` | 0 | exponential moving average of the sampler weights (e.g. 0.995); used for previews and saved as the checkpoint's main weights, raw weights kept in `raw_state_dict` for resuming |
| `train.seed_pool` | null | `{start, initial, grow_every, grow_by}`: base noises are drawn from seeds `start … start+size−1`, size = initial + grow_by·(step // grow_every); noises come back, unlike fresh random noise |
| `train.min_lr_ratio` | 0.1 | final learning rate of the cosine schedule, as a fraction of `train.lr` |
| `train.grad_clip` | 1.0 | global gradient-norm clip |
| `train.log_every` | 10 | log interval (steps) |
| `train.ckpt_every` | 1000 | checkpoint interval (0 = only the final one) |
| `train.resume` | null | sampler checkpoint to resume from (restores optimiser, scheduler, step and the training data stream). To pause a running job, create the empty file `<run>/PAUSE`: it saves `sampler_last.pt` after the current update and exits; resume with `--set train.resume=<run>/sampler_last.pt` and the same configs |
| `train.preview.every` | 500 | preview-grid interval (0 = off) |
| `train.preview.seeds` | `[0, 1]` | seeds in preview grids |
| `train.preview.counts` | `[1, 2, 3, 4, 5, 6, 8, 10]` | columns of preview grids |
| `train.preview.prompts` | `[[red, circle], [blue, pentagon]]` | (colour, shape) pairs, one grid each |
| `train.preview.objects` | (Method M: `[apple, banana]`) | nouns, one grid each, for `prompt_mode: object` |
| `train.fixed_seeds` | null | train on these base noises only (cycled); seed s gives the same ε as preview/eval seed s. For overfit tests |
| `train.save_train_images_every` | 0 (Method M: 100) | save the decoded training batch (+ MIC cluster maps) to `train_images/` every N steps (0 = off) |

## method (per method)

Common keys:

| Key | Default | Description |
|---|---|---|
| `method.name` | `A` / `B` / `C` | which objective (`countsampler/novel/methods/__init__.py`) |
| `method.weights` | per method | **OPEN.** λ per term, e.g. `method.weights.cnt`. Shared terms: `anc`, `pri`, `ord` |
| `method.stages` | per method | list of `{start: step, terms: [...]}`. The last stage with `start ≤ step` decides which terms get gradient weight |
| `method.loss_steps` | `all` | which unrolled steps the method loss is averaged over: `all`, `last` or a list of indices |

### Method A (`configs/method_a.yaml`)

| Key | Default | Description |
|---|---|---|
| `method.attention.self_layers` | `[up_blocks.2.attentions.0.transformer_blocks.0.attn1]` | **OPEN** (layer ℓ). Self-attention layer(s) for S. Several must share a resolution |
| `method.attention.cross_layers` | `[...attn2]` of the same block | cross-attention layer(s) for ā (defines F only) |
| `method.attention.smoothing_sigma` | 0.5 | Gaussian smoothing of ā, in tokens |
| `method.spectral.affinity` | `attention` | `attention` (Eq. 10) or `feature_cosine` (Remark 2 fallback) |
| `method.spectral.K` | 256 | **OPEN.** Foreground cap |
| `method.spectral.tau_a` | 0.3 | **OPEN.** ā threshold for F |
| `method.spectral.gamma` | `{start: 1, end: 2, steps: 3000}` | **OPEN.** γ, a scalar or a linear anneal `{start, end, steps[, begin]}` |
| `method.spectral.T` | `{start: 0.05, end: 0.02, steps: 3000}` | **OPEN.** Soft-count temperature, scalar or anneal |
| `method.spectral.tau` | 0.1 | **OPEN.** Near-zero eigenvalue threshold τ |
| `method.spectral.tau_g` | 0.2 | **OPEN.** Gap threshold τ_g |
| `method.spectral.ridge` | 1e-3 | **OPEN.** Degree ridge ρ |
| `method.spectral.ridge_mode` | `relative` | `relative` (ρ × mean foreground degree) or `absolute` |
| `method.spectral.drop_self_loops` | false | zero W_ii |
| `method.spectral.eps_k` | 0.1 | ε_k in Eq. 13 |
| `method.spectral.huber_eta` | 0.5 | η in Eq. 13 |
| `method.spectral.min_foreground` | 8 | samples with smaller \|F\| (or \|F\| ≤ n) are masked out |

### Method B (`configs/method_b.yaml`)

| Key | Default | Description |
|---|---|---|
| `method.density.counter_ckpt` | `runs/counter/counter_best.pt` | frozen counter checkpoint |
| `method.density.alpha` | 1.0 | **OPEN.** Under-count weight α |
| `method.density.beta` | 1.0 | **OPEN.** Over-count weight β (includes stray categories) |
| `method.density.variant` | `hinge` | `hinge` (Eq. 16), `tolerance`, `huber` |
| `method.density.tolerance` | 0.25 | δ_c for `tolerance` |
| `method.density.huber_delta` | 1.0 | Huber δ for `huber` |
| `method.density.timestep_weight` | `constant` | w(t): `constant`, `alpha_bar`, `threshold` |
| `method.density.timestep_threshold` | 500 | τ for `threshold` |

### Method C (`configs/method_c.yaml`)

| Key | Default | Description |
|---|---|---|
| `method.attention.cross_layers` | `[up_blocks.2.attentions.0.transformer_blocks.0.attn2]` | **OPEN** (layer ℓ). Layer(s) for ā |
| `method.attention.smoothing_sigma` | 1.0 | smoothing of ā, in tokens |
| `method.attention.grid` | null | resample ā to this `[h, w]` grid (default: the first layer's grid) |
| `method.peak.kmeans_iters` | 3 | **OPEN.** J soft k-means iterations |
| `method.peak.tau_q` | 4.0 | **OPEN.** Assignment temperature (tokens²) |
| `method.peak.tau_p` | 0.1 | **OPEN.** Soft-max temperature for a_k |
| `method.peak.r_min` | 3.0 | **OPEN.** Repulsion radius (tokens). Set from shape size |
| `method.peak.r_s` | 2.5 | **OPEN.** Suppression radius (tokens) |
| `method.peak.peak_min_value` | 0.1 | minimum ā for maxima that seed centres |
| `method.peak.supp_min_value` | 0.0 | minimum ā for maxima counted in L_supp |
| `method.peak.fps_min_value` | 0.0 | farthest-point candidates need ā ≥ this |
| `method.peak.eps` | 1e-6 | ε in Eq. 19 |
| `method.peak.diag_peak_threshold` | 0.3 | threshold of the `C/*` peak diagnostics |

### Method M (`configs/method_m.yaml`)

| Key | Default | Description |
|---|---|---|
| `method.mic.mode` | `log` | `log`: MIC count computed without gradient and only logged; `loss`: trainable term `cnt`; `off` |
| `method.owl.enable` | true | grounded count: frozen OWLv2 on the decoded image, term `det` (countsampler/novel/losses/owl_count.py) |
| `method.owl.model_id` | `google/owlv2-base-patch16-ensemble` | detector weights |
| `method.owl.query_noun` | `object` | `object` = the prompt's noun ("a photo of a apple"), or a fixed noun |
| `method.owl.threshold` | 0.2 | τ on the box score (D2D's value) |
| `method.owl.margin` | 0.5 | rank-hinge margin in logits: the top n boxes above τ, the rest below |
| `method.owl.temp` | 0.25 | temperature of the logged soft count |
| `method.owl.cand_threshold` | 0.05 | boxes below this score are never instances |
| `method.owl.nms_iou` | 0.5 | duplicate removal by IoU |
| `method.owl.contain` | 0.8 | duplicate removal by intersection / smaller area (nested boxes) |
| `method.owl.group_min` | 2 | a box containing this many strong boxes is a group box and is dropped |
| `method.owl.min_area` | 0.005 | boxes smaller than this fraction of the image are ignored |
| `method.owl.cnt_c` | 0.5 | c in the log-ratio count loss `ocnt` = Huber(log((k̂ + c)/(n + c))) |
| `method.owl.cnt_kappa` | 0.5 | Huber κ of `ocnt` |
| `method.weights.rank` | 0 | weight of the balanced rank hinge `rank` (run 3, `configs/experiments/m_multi_owl_v3.yaml`) |
| `method.owl.pair_gamma` | 0.5 | `pair`: the larger of two counts of the same noise must give at least γ times the target log-gap |
| `method.owl.max_rank` | 50 | at most this many instances enter the hinge |
| `method.owl.gradient_checkpointing` | true | recompute OWLv2 activations in backward |
| `method.mic.self_layer` | `up_blocks.1.attentions.0.transformer_blocks.0.attn1` (SD-Turbo, 16×16); SDXL overlay: `up_blocks.0.attentions.0.transformer_blocks.2.attn1` (MIC's "up_52") | self-attention layer whose rows are clustered |
| `method.mic.cross_layers` | `auto` | cross-attention layers for ā; `auto` = every one on the same grid |
| `method.mic.eps_grid` | `[0.10, 0.20, 0.01]` | DBSCAN ε candidates (np.arange); the best by silhouette is used, as in MIC |
| `method.mic.min_samples` | 3 | DBSCAN min_samples (MIC: 10 at 32×32, scaled to 16×16) |
| `method.mic.min_cluster_size` | 4 | clusters smaller than this are dropped (MIC: 15) |
| `method.mic.min_blob_size` | 3 | a cluster whose connected pieces are all smaller is dropped (MIC: 10) |
| `method.mic.sim_temp` | 0.02 | soft ε-neighbourhood sharpness |
| `method.mic.core_temp` | 0.5 | soft core-point sharpness (in neighbours) |
| `method.mic.tau` | 0.1 | near-zero eigenvalue threshold of the soft count |
| `method.mic.T` | 0.02 | soft-count temperature |
| `method.mic.ridge` | 0.2 | absolute degree ridge (in neighbours) |
| `method.mic.eps_k` | 0.1 | ε_k in log(k̂ + ε_k) |
| `method.mic.huber_eta` | 0.5 | Huber η |
| `method.mic.min_foreground` | 8 | samples with a smaller Otsu foreground are left out of the loss |

## eval (§8, `scripts/evaluate.py`)

| Key | Default | Description |
|---|---|---|
| `eval.split` | `heldout` | shapes to evaluate: `heldout`, `train`, `all` |
| `eval.seeds` | 16 | number of seeds (0…seeds−1). The same seed is used for every count, which gives the per-seed histograms |
| `eval.counts` | null | counts to evaluate (null = 1…N_max) |
| `eval.hard_counter` | `color` | `color` (connected components), `owlv2` or `yolo` |
| `eval.save_images` | true | save image grids per (colour, shape) |
| `eval.clip` | false | compute CLIP score (downloads `openai/clip-vit-base-patch32`) |

### eval.benchmark (CoCoCount, D2D-style, custom prompt files; see [benchmarks.md](benchmarks.md))

| Key | Default | Description |
|---|---|---|
| `eval.benchmark.name` | null | null = synthetic prompts. Otherwise `cococount`, `d2d_small`, `d2d_multi`, `d2d_large`, `jsonl` (same as `--benchmark`) |
| `eval.benchmark.path` | null | benchmark file. null = the default for that benchmark (`data_cache/benchmarks/CoCoCount.json`, `benchmarks/d2d_style_*.jsonl`) |
| `eval.benchmark.seeds` | 4 | seeds per prompt (D2D averages over four), or `record` to use CoCoCount's per-record seeds |
| `eval.benchmark.dedupe` | false | CoCoCount: keep prompts that differ only by seed once |
| `eval.benchmark.counter` | `owlv2` | detector counter: `owlv2` or `yolo` (YOLOv9, Make It Count's protocol). The colour counter cannot count arbitrary objects |
| `eval.benchmark.counter_kwargs` | `{}` | extra counter arguments, e.g. `{threshold: 0.3}` for OWLv2, `{conf: 0.25, weights: yolov9e.pt}` for YOLO |
| `eval.benchmark.multi_object_count` | `sum` | the sampler takes one n. For multi-object prompts, `sum` conditions it on the total count and `skip` drops those prompts |
| `eval.benchmark.batch_size` | 8 | images generated per batch |
| `eval.benchmark.save_images` | false | save every image plus `manifest.jsonl`, so an external counter (CountGD) can score them |

## precheck (§8 pre-checks, §9 offline scan)

| Key | Default | Description |
|---|---|---|
| `precheck.sources` | `[synthetic, generated]` | data sources, see [workflow.md](workflow.md) |
| `precheck.counts` | 1…10 | true counts to test |
| `precheck.samples_per_count` | 8 | samples per count |
| `precheck.batch_size` | 8 | U-Net batch |
| `precheck.seed` | 0 | seed for scene and prompt sampling |
| `precheck.timesteps` | `[999, 800, 600, 400, 200]` | noise levels for the synthetic source |
| `precheck.resolutions` | `[16, 32]` | token-grid sides of the layers to scan |
| `precheck.touching_frac` | 0.4 | share of scenes with touching shapes |
| `precheck.identical_frac` | 0.5 | share of scenes with identical shapes |
| `precheck.radius_range` | `[0.045, 0.09]` | shape radius as a fraction of the image |
| `precheck.hard_counter` | `color` | counter giving the true count for the generated source |
| `precheck.A.affinities` | `[attention, feature_cosine]` | affinities to scan |
| `precheck.A.gammas` | `[1, 2, 4]` | γ grid |
| `precheck.A.taus` | `[0.05, 0.1, 0.2]` | τ grid |
| `precheck.A.Ts` | `[0.01, 0.02, 0.05]` | T grid |
| `precheck.A.K` | 256 | foreground cap |
| `precheck.A.tau_a` | 0.3 | ā threshold |
| `precheck.A.smoothing_sigma` | 0.5 | ā smoothing |
| `precheck.A.ridge` | 1e-3 | ρ |
| `precheck.A.ridge_mode` | `relative` | ρ mode |
| `precheck.A.drop_self_loops` | false | zero W_ii |
| `precheck.C.smoothing_sigmas` | `[0.0, 1.0]` | ā smoothing grid |
| `precheck.C.thresholds` | `[0.2, 0.3, 0.5]` | peak-threshold grid |

## counter (C_ψ training, §4.1, `configs/counter.yaml`)

| Key | Default | Description |
|---|---|---|
| `counter.input_space` | `latent` | `latent` (reads x̂0 directly) or `image` (decoded x̂0) |
| `counter.image_size` | 256 | input size in `image` mode |
| `counter.latent_channels` | 4 | input channels in `latent` mode |
| `counter.colors` | null | category colours (null = `data.colors`) |
| `counter.shapes` | null | category shapes (null = train + held-out shapes) |
| `counter.density_sigma_frac` | 0.025 | Gaussian σ as a fraction of the output side |
| `counter.arch.base_channels` | 64 | width |
| `counter.arch.channel_mult` | `[1, 2, 4]` | levels |
| `counter.arch.out_activation` | `softplus` | `softplus` or `relu` |
| `counter.arch.head_bias_init` | -10.0 | initial head bias (strongly negative, §4.1) |
| `counter.dataset.train_size` | 20000 | training scenes |
| `counter.dataset.val_size` | 2000 | validation scenes |
| `counter.dataset.max_categories_per_image` | 3 | categories per scene |
| `counter.dataset.max_total_objects` | 20 | object cap per scene |
| `counter.dataset.empty_prob` | 0.05 | share of empty scenes |
| `counter.dataset.touching_prob` | 0.3 | per-shape touching probability (in half the scenes) |
| `counter.dataset.identical_prob` | 0.3 | share of scenes with identical shapes per category |
| `counter.dataset.heldout_combo_fraction` | 0.1 | held-out (category, count) pairs |
| `counter.dataset.radius_range` | `[0.045, 0.09]` | shape radius as a fraction of the image |
| `counter.dataset.background` | `random_light` | `white`, `random_light` or an RGB list |
| `counter.dataset.cache_dir` | `data_cache/counter` | latent cache location |
| `counter.dataset.harvested` | `[]` | extra latent caches from `scripts/harvest_generator_samples.py` |
| `counter.image_aug` | `{prob, contrast, blur_sigma_max, noise_std}` | augmentation before VAE encoding (latent mode, training split) |
| `counter.online_aug` | `{prob, contrast, blur_sigma_max, noise_std}` | augmentation of every training batch |
| `counter.train.epochs` | 30 | epochs |
| `counter.train.batch_size` | 64 | batch size |
| `counter.train.lr` | 3e-4 | AdamW learning rate (cosine schedule) |
| `counter.train.weight_decay` | 1e-4 | AdamW weight decay |
| `counter.train.mse_scale` | 100.0 | s in MSE(s·D, s·target) |
| `counter.train.l1_weight` | 0.1 | weight of the count L1 term |
| `counter.train.num_workers` | 4 | data-loader workers |
| `counter.train.log_every` | 50 | log interval (steps) |
