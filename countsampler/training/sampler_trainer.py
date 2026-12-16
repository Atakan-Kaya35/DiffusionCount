"""Sampler training loop (spec §7). Shared by all methods; the method object supplies the loss.

Each iteration:
  1. sample base noises ε and prompt templates;
  2. for each ε draw a set N of J counts (including the label count);
  3. z_n = ε + w Δφ(ε, n, c̄) (Eq. 2); run the frozen generator for the configured steps;
  4. method loss (A: attention + spectral, B: x̂0 + counter, C: cross-attention + soft centres);
  5. L_anc, L_pri (and later L_ord) across the J noises of each ε;
  6. update φ with gradient clipping and a skip-on-NaN guard.
"""
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import torch

from ..data.prompts import PromptSet, build_prompt_sampler
from ..generator.turbo import FrozenTurboGenerator
from ..novel.methods import FlatBatch, build_method
from ..novel.shared import build_sampler
from ..utils.config import save_config, to_dict
from ..utils.misc import ensure_dir, resolve_device, save_image_grid, seed_everything
from ..utils.run_logger import RunLogger
from .checkpoint import load_sampler_checkpoint, save_sampler_checkpoint


def build_optimizer(t, params) -> torch.optim.Optimizer:
    """train.optimizer: `adamw` (default) or `rmsprop` (per-parameter step scaling like Adam, but no momentum
    unless train.momentum > 0: each update follows only the current gradient, not a running average of past ones)."""
    name = str(t.get("optimizer", "adamw")).lower()
    wd = float(t.get("weight_decay", 0.0))
    if name == "adamw":
        return torch.optim.AdamW(params, lr=float(t.lr), weight_decay=wd, betas=tuple(t.get("betas", (0.9, 0.999))))
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=float(t.lr), weight_decay=wd, alpha=float(t.get("rms_alpha", 0.99)),
                                   momentum=float(t.get("momentum", 0.0)), eps=1e-8)
    raise ValueError("train.optimizer must be 'adamw' or 'rmsprop'")


def lr_lambda(schedule: str, warmup: int, total: int, min_ratio: float = 0.1):
    """Linear warm-up, then `constant` or `cosine` decay to min_ratio·lr at `total` optimiser steps."""
    import math

    if schedule not in ("constant", "cosine"):
        raise ValueError("train.lr_schedule must be 'constant' or 'cosine'")

    def f(step: int) -> float:
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        if schedule == "constant":
            return 1.0
        frac = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * frac))
    return f


class SamplerTrainer:
    def __init__(self, cfg, generator: FrozenTurboGenerator | None = None, method=None,
                 out_dir: str | Path | None = None):
        self.cfg = cfg
        exp, t = cfg.experiment, cfg.train
        seed_everything(int(exp.seed))
        device = resolve_device(exp.get("device", "auto"))
        self.generator = generator or FrozenTurboGenerator.from_config(cfg.generator, device)
        self.device = self.generator.device
        self.method = method or build_method(cfg, self.generator)
        self.generator.watch(self.method.attention_request())

        self.sampler = build_sampler(cfg.sampler, self.generator.latent_channels,
                                     self.generator.pooled_dim).to(self.device)
        self.opt = build_optimizer(t, self.sampler.parameters())
        self.lr_sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lr_lambda(str(t.get("lr_schedule", "constant")), int(t.get("warmup_steps", 0)),
                                int(t.steps), float(t.get("min_lr_ratio", 0.1))))

        self.prompts = build_prompt_sampler(cfg.data, split="train", seed=int(exp.seed))
        self.object_mode = cfg.data.get("prompt_mode", "shapes") == "object"
        self._last_train = None   # (x0_hat, prompts, counts) of the last micro-batch, for save_train_images
        self.J = int(t.counts_per_eps)
        # train.reg_grad: "joint" = one backward on the total loss (run 1);
        # "separate" = the noise-only terms (anchor, whiteness, ...) get their own gradient budget: the loss through
        # the generator is clipped to train.grad_clip, then the noise-term gradient (clipped to reg_grad_clip) is added.
        self.reg_mode = str(t.get("reg_grad", "joint"))
        if self.reg_mode not in ("joint", "separate"):
            raise ValueError("train.reg_grad must be 'joint' or 'separate'")
        self.reg_clip = float(t.get("reg_grad_clip", 1.0))
        # train.per_image_grad: true = the loss through the generator is backpropagated as one unit-length
        # gradient per image (∂L/∂z_i / ‖∂L/∂z_i‖) into the sampler, so one image with a huge gradient
        # cannot set the direction of the whole step. Needs reg_grad: separate when noise terms are active.
        pig = t.get("per_image_grad", False)
        self.per_image = bool(pig)
        # "loss": unit direction per image, scaled by that image's loss / mean loss (wrong images push harder)
        self.per_image_scale = str(pig) if isinstance(pig, str) else "unit"
        if self.per_image_scale not in ("unit", "loss"):
            raise ValueError("train.per_image_grad must be false, true (= unit) or 'loss'")
        self.eps_per_micro = int(t.eps_per_batch)
        self.accum = int(t.get("grad_accum", 1))
        self.timesteps = list(cfg.generator.get("timesteps", [999]))
        self.geometry_over = cfg.geometry.get("over", "sampled")
        self.noise_gen = torch.Generator().manual_seed(int(exp.seed) + 1)
        # train.fixed_seeds: train on these base noises only (cycled), each the same ε as preview/eval seed s
        self.fixed_seeds = [int(s) for s in (t.get("fixed_seeds") or [])]
        self._fixed_i = 0
        # train.seed_pool: draw base noises from a GROWING pool of seeds that come back (consistent pushes add
        # up, unlike one-off fresh noises): seeds start .. start+size-1, size = initial + grow_by * (step // grow_every)
        sp = t.get("seed_pool") or {}
        self.seed_pool = ({"start": int(sp.get("start", 1000)), "initial": int(sp.get("initial", 32)),
                           "grow_every": int(sp.get("grow_every", 250)), "grow_by": int(sp.get("grow_by", 16))}
                          if sp else None)
        self._pool_rng = random.Random(int(exp.seed) + 7)
        # train.ema_decay: exponential moving average of the sampler weights, used for previews and saved as the
        # checkpoint's main weights (the raw weights are kept too, for resuming). 0 = off.
        self.ema_decay = float(t.get("ema_decay", 0.0))
        self.ema = None
        if self.ema_decay > 0:
            self.ema = copy.deepcopy(self.sampler).requires_grad_(False)

        self.out_dir = ensure_dir(out_dir or Path(exp.output_dir) / exp.name)
        save_config(cfg, self.out_dir / "config.yaml")
        self.logger = RunLogger(self.out_dir, use_wandb=bool(exp.get("wandb", False)),
                                project=exp.get("wandb_project"), run_name=exp.name, config=to_dict(cfg))
        self.step = 0
        if t.get("resume"):
            self.load(t.resume)

    # ------------------------------------------------------------------ batch construction
    def pool_size(self) -> int:
        sp = self.seed_pool
        return sp["initial"] + sp["grow_by"] * (self.step // max(sp["grow_every"], 1))

    def _sample_eps(self, n: int) -> torch.Tensor:
        if self.seed_pool:
            seeds = [self.seed_pool["start"] + self._pool_rng.randrange(self.pool_size()) for _ in range(n)]
            return torch.cat([torch.randn(1, *self.generator.latent_shape, generator=torch.Generator().manual_seed(s))
                              for s in seeds]).to(self.device)
        if self.fixed_seeds:
            seeds = [self.fixed_seeds[(self._fixed_i + i) % len(self.fixed_seeds)] for i in range(n)]
            self._fixed_i += n
            return torch.cat([torch.randn(1, *self.generator.latent_shape, generator=torch.Generator().manual_seed(s))
                              for s in seeds]).to(self.device)
        return torch.randn(n, *self.generator.latent_shape, generator=self.noise_gen).to(self.device)

    def _flat_batch(self, sets: list[PromptSet], counts_per_set: list[list[int]] | None = None) -> FlatBatch:
        prompts, words, colors, shapes, counts, eps_idx = [], [], [], [], [], []
        for i, ps in enumerate(sets):
            for n in (counts_per_set[i] if counts_per_set else ps.counts):
                p, w = self.prompts.prompt(n, ps.color, ps.shape, ps.template)
                prompts.append(p)
                words.append(w)
                colors.append(ps.color)
                shapes.append(ps.shape)
                counts.append(n)
                eps_idx.append(i)
        return FlatBatch(prompts=prompts, object_words=words, colors=colors, shapes=shapes,
                         counts=torch.tensor(counts, device=self.device, dtype=torch.long),
                         eps_index=torch.tensor(eps_idx, device=self.device, dtype=torch.long))

    def _apply_sampler(self, eps: torch.Tensor, batch: FlatBatch):
        enc = self.generator.encode_prompts(batch.prompts)
        z = self.sampler(eps[batch.eps_index], batch.counts, enc.pooled.float())
        return z, enc

    def _geometry_inputs(self, eps, sets, z, batch):
        be = len(sets)
        if self.geometry_over == "sampled":
            return z.view(be, self.J, *z.shape[1:]), batch.counts.view(be, self.J)
        n_max = int(self.cfg.data.n_max)
        all_counts = [list(range(1, n_max + 1)) for _ in sets]
        gb = self._flat_batch(sets, all_counts)
        z_all, _ = self._apply_sampler(eps, gb)
        return z_all.view(be, n_max, *z.shape[1:]), gb.counts.view(be, n_max)

    # ------------------------------------------------------------------ one optimisation step
    def train_step(self) -> dict:
        self.sampler.train()
        self.opt.zero_grad(set_to_none=True)
        logs: dict = {}
        skipped = 0
        t0 = time.time()
        params_all = list(self.sampler.parameters())
        reg_acc: list[torch.Tensor | None] = [None] * len(params_all)
        for _ in range(self.accum):
            sets = [self.prompts.sample(self.J) for _ in range(self.eps_per_micro)]
            eps = self._sample_eps(len(sets))
            batch = self._flat_batch(sets)
            try:
                z, enc = self._apply_sampler(eps, batch)
                outs = self.generator.unroll(z, enc, self.timesteps, capture=self.method.needs_attention)
                z_geom, counts_geom = self._geometry_inputs(eps, sets, z, batch)
                loss, step_logs = self.method.compute(self.step, eps=eps, z_geom=z_geom, counts_geom=counts_geom,
                                                      batch=batch, outs=outs)
            except torch.linalg.LinAlgError as exc:
                print(f"[step {self.step}] eigendecomposition failed ({exc}); skipping micro-batch")
                skipped += 1
                continue
            self._last_train = (outs[-1].x0_hat.detach(), list(batch.prompts), batch.counts.detach().cpu())
            items = getattr(self.method, "last_items", None)
            if items:                                    # per-image n / count / loss records, for loss-by-n analysis
                with (self.out_dir / "per_image.jsonl").open("a", encoding="utf-8") as f:
                    for it in items:
                        f.write(json.dumps({"step": self.step, **it}) + "\n")
                self.method.last_items = None
            if not torch.isfinite(loss) or not loss.requires_grad:
                skipped += 1
                continue
            main, reg = getattr(self.method, "last_split", (None, None))
            has_main = main is not None and torch.is_tensor(main) and main.requires_grad
            has_reg = reg is not None and torch.is_tensor(reg) and reg.requires_grad
            if self.reg_mode == "separate" and has_reg:
                grads = torch.autograd.grad(reg / self.accum, params_all, retain_graph=True, allow_unused=True)
                for j, g in enumerate(grads):
                    if g is not None:
                        reg_acc[j] = g if reg_acc[j] is None else reg_acc[j] + g
                if has_main:
                    self._backward_main(main, z, step_logs)
            elif self.per_image and has_main:
                if has_reg:
                    (reg / self.accum).backward(retain_graph=True)
                self._backward_main(main, z, step_logs)
            else:
                (loss / self.accum).backward()
            for k, v in step_logs.items():
                logs[k] = logs.get(k, 0.0) + v / self.accum

        params = [p for p in self.sampler.parameters() if p.grad is not None]
        grad_norm = torch.nn.utils.clip_grad_norm_(params, float(self.cfg.train.grad_clip)) if params else None
        reg_norm = None
        if any(g is not None for g in reg_acc):
            reg_norm = torch.sqrt(sum((g.float() ** 2).sum() for g in reg_acc if g is not None))
            scale = min(1.0, self.reg_clip / (float(reg_norm) + 1e-12))
            for prm, g in zip(params_all, reg_acc):
                if g is None:
                    continue
                prm.grad = g * scale if prm.grad is None else prm.grad + g * scale
            if grad_norm is None:
                grad_norm = torch.zeros((), device=self.device)
        step_skipped = (skipped == self.accum or grad_norm is None or not torch.isfinite(grad_norm)
                        or (reg_norm is not None and not torch.isfinite(reg_norm)))
        if step_skipped:
            self.opt.zero_grad(set_to_none=True)
        else:
            self.opt.step()
            self.lr_sched.step()
            self._update_ema()
        logs["skipped"] = int(step_skipped)      # 1 = no optimiser update this step
        logs["skipped_micro"] = skipped           # micro-batches dropped (non-finite loss / eigh failure)
        logs["grad_norm"] = float(grad_norm) if grad_norm is not None else float("nan")
        if reg_norm is not None:
            logs["reg_grad_norm"] = float(reg_norm)   # noise-only terms, before their own clip
        logs["lr"] = self.opt.param_groups[0]["lr"]
        logs["sec_per_step"] = time.time() - t0
        if self.device.type == "cuda":
            logs["gpu_mem_gb"] = torch.cuda.max_memory_allocated(self.device) / 2 ** 30
        self.step += 1
        return logs

    @torch.no_grad()
    def _update_ema(self) -> None:
        if self.ema is None:
            return
        d = min(self.ema_decay, (1 + self.step) / (10 + self.step))      # short warm-up of the average
        for pe, p in zip(self.ema.parameters(), self.sampler.parameters()):
            pe.lerp_(p.detach(), 1 - d)
        for be, b in zip(self.ema.buffers(), self.sampler.buffers()):
            be.copy_(b)

    def _backward_main(self, main: torch.Tensor, z: torch.Tensor, logs: dict) -> None:
        """Backprop the loss through the generator; with per_image_grad, as unit-length gradients per image."""
        if not self.per_image:
            (main / self.accum).backward()
            return
        g = torch.autograd.grad(main, z, retain_graph=True)[0]
        norms = g.flatten(1).norm(dim=1)
        g = g / norms.clamp_min(1e-12).view(-1, *[1] * (g.dim() - 1))     # an image with zero loss stays at zero
        per_loss = getattr(self.method, "last_image_loss", None)
        if self.per_image_scale == "loss" and per_loss is not None and per_loss.numel() == g.shape[0]:
            w = per_loss.detach().float().clamp_min(0).to(g.device)
            w = w / w.mean() if float(w.mean()) > 0 else torch.ones_like(w)
            g = g * w.view(-1, *[1] * (g.dim() - 1))
        z.backward(g / self.accum)
        nz = norms[norms > 0]
        logs["zgrad_norm_median"] = float(norms.median())
        logs["zgrad_norm_ratio"] = float(nz.max() / nz.min()) if nz.numel() else 0.0   # spread removed by normalising

    # ------------------------------------------------------------------ loop
    def fit(self, steps: int | None = None) -> None:
        t = self.cfg.train
        total = int(steps if steps is not None else t.steps)
        log_every = int(t.get("log_every", 10))
        ckpt_every = int(t.get("ckpt_every", 1000))
        prev = t.get("preview", {}) or {}
        prev_every = int(prev.get("every", 0))
        img_every = int(t.get("save_train_images_every", 0))
        # Pause: create the file <run>/PAUSE and training saves sampler_last.pt (+ a numbered checkpoint) after the
        # current update and exits; continue with --set train.resume=<run>/sampler_last.pt (weights, optimiser,
        # LR schedule, step and data stream are restored). A PAUSE file left over from before is removed here.
        pause = self.out_dir / "PAUSE"
        pause.unlink(missing_ok=True)
        if prev_every and self.step == 0:
            self.preview("step_000000")
        while self.step < total:
            if pause.exists():
                self.save(self.out_dir / f"sampler_step{self.step:06d}.pt")
                self.save(self.out_dir / "sampler_last.pt")
                pause.unlink(missing_ok=True)
                print(f"[trainer] paused at step {self.step}; resume with train.resume={self.out_dir / 'sampler_last.pt'}")
                self.logger.close()
                return
            logs = self.train_step()
            if self.step % log_every == 0 or self.step == 1:
                self.logger.log(self.step, logs)
            if prev_every and self.step % prev_every == 0:
                self.preview(f"step_{self.step:06d}")
                self.plot_curves()
            if img_every and self.step % img_every == 0:
                self.save_train_images(f"step_{self.step:06d}")
            if ckpt_every and self.step % ckpt_every == 0:
                self.save(self.out_dir / f"sampler_step{self.step:06d}.pt")
        self.save(self.out_dir / "sampler_last.pt")
        self.logger.close()
        self.plot_curves()

    def plot_curves(self) -> None:
        """Redraw <run>/curves.png from log.jsonl. Never interrupts training."""
        try:
            from ..utils.plotting import plot_run_curves

            plot_run_curves(self.out_dir)
        except Exception as exc:  # e.g. matplotlib missing
            print(f"[trainer] curves not drawn: {exc}")

    # ------------------------------------------------------------------ previews
    @torch.no_grad()
    def preview(self, tag: str) -> None:
        """Image grid per (colour, shape): rows = seeds × {baseline ε, sampler z_n}, columns = counts."""
        prev = self.cfg.train.get("preview", {}) or {}
        seeds = list(prev.get("seeds", [0, 1]))
        counts = list(prev.get("counts", list(range(1, int(self.cfg.data.n_max) + 1))))
        if self.object_mode:
            pairs = [["", o] for o in (prev.get("objects") or self.cfg.data.objects)]
        else:
            pairs = prev.get("prompts") or [[self.cfg.data.colors[0], self.cfg.data.train_shapes[0]]]
        self.sampler.eval()
        for color, shape in pairs:
            eps_rows, prompts, ns = [], [], []
            for s in seeds:
                e = torch.randn(1, *self.generator.latent_shape, generator=torch.Generator().manual_seed(int(s)))
                for _ in range(2):  # baseline row, sampler row
                    for n in counts:
                        eps_rows.append(e)
                        prompts.append(self.prompts.prompt(n, color, shape)[0])
                        ns.append(n)
            eps = torch.cat(eps_rows).to(self.device)
            n_t = torch.tensor(ns, device=self.device)
            enc = self.generator.encode_prompts(prompts)
            z = (self.ema or self.sampler)(eps, n_t, enc.pooled.float())
            row = torch.arange(len(ns), device=self.device) // len(counts)
            z = torch.where((row % 2 == 0)[:, None, None, None], eps, z)  # even rows: baseline (z = ε)
            imgs = self.generator.decode(self.generator.generate_latents(z, enc, self.timesteps))
            imgs = torch.nn.functional.interpolate(imgs, scale_factor=0.5, mode="bilinear", antialias=True)
            name = f"{tag}_{shape}.png" if self.object_mode else f"{tag}_{color}_{shape}.png"
            counter = getattr(self.method, "count_images", None)
            owl = counter(imgs, [shape] * len(ns)) if counter is not None else None
            if owl is not None:   # OWLv2 counts per seed: baseline row and sampler row
                rows = [{"seed": int(sd), "baseline": owl[(2 * k) * len(counts) + j], "sampler":
                         owl[(2 * k + 1) * len(counts) + j], "n": int(n)}
                        for k, sd in enumerate(seeds) for j, n in enumerate(counts)]
                (self.out_dir / "previews" / name.replace(".png", ".json")).parent.mkdir(parents=True, exist_ok=True)
                (self.out_dir / "previews" / name.replace(".png", ".json")).write_text(json.dumps(rows, indent=1))
            # one count: each row is (baseline, sampler) for one seed; otherwise rows alternate baseline / sampler
            save_image_grid(imgs, self.out_dir / "previews" / name, nrow=len(counts) if len(counts) > 1 else 2)
        self.sampler.train()

    # ------------------------------------------------------------------ training images
    @torch.no_grad()
    def save_train_images(self, tag: str) -> None:
        """The last training micro-batch, decoded. Per image: (image + OWLv2 boxes, image + MIC clusters)."""
        if self._last_train is None:
            return
        x0, prompts, counts = self._last_train
        imgs = self.generator.decode(x0)
        vis = getattr(self.method, "last_vis", None) or {}
        tiles, meta = [], []
        for i in range(imgs.shape[0]):
            boxes = vis.get("boxes")
            tiles.append(_draw_boxes(imgs[i], boxes[i]) if boxes is not None and i < len(boxes) else imgs[i])
            entry = {"prompt": prompts[i], "n": int(counts[i])}
            if "labels" in vis and i < vis["labels"].shape[0]:
                tiles.append(0.5 * imgs[i] + 0.5 * _cluster_overlay(vis["labels"][i], vis["fg"][i], vis["grid"],
                                                                    imgs.shape[-2:]).to(imgs.device))
                entry.update(mic_hard=int(vis["k_hard"][i]), mic_soft=round(float(vis["k_soft"][i]), 3))
            if "owl_hard" in vis and i < len(vis["owl_hard"]):
                entry["owl_hard"] = int(vis["owl_hard"][i])
            meta.append(entry)
        out = self.out_dir / "train_images"
        grid = torch.nn.functional.interpolate(torch.stack(tiles), scale_factor=0.5, mode="bilinear", antialias=True)
        save_image_grid(grid, out / f"{tag}.png", nrow=2 if "labels" in vis else 1)
        (out / f"{tag}.json").write_text(json.dumps({"step": self.step, "images": meta}, indent=1))

    # ------------------------------------------------------------------ checkpoints
    def save(self, path: str | Path) -> None:
        """With EMA the checkpoint's main weights are the averaged ones (what evaluation loads); the raw
        weights go in `raw_state_dict` for resuming."""
        save_sampler_checkpoint(path, self.ema or self.sampler, self.cfg, self.step,
                                latent_channels=self.generator.latent_channels, text_dim=self.generator.pooled_dim,
                                optimizer=self.opt, lr_scheduler=self.lr_sched,
                                raw_state_dict=self.sampler.state_dict() if self.ema is not None else None,
                                extra={"rng": self._rng_state()})

    def _rng_state(self) -> dict:
        """Where the training data stream is (prompts, seed-pool draws, fresh noises), so a resumed run continues
        the stream instead of replaying it from the start."""
        st = {"pool": self._pool_rng.getstate(), "noise": self.noise_gen.get_state()}
        if hasattr(self.prompts, "rng"):
            st["prompts"] = self.prompts.rng.getstate()
        return st

    def _set_rng_state(self, st: dict) -> None:
        self._pool_rng.setstate(_as_rng_state(st["pool"]))
        self.noise_gen.set_state(st["noise"])
        if "prompts" in st and hasattr(self.prompts, "rng"):
            self.prompts.rng.setstate(_as_rng_state(st["prompts"]))

    def load(self, path: str | Path) -> None:
        sampler, ckpt = load_sampler_checkpoint(path, self.device)
        if "raw_state_dict" in ckpt:                    # EMA run: main = averaged weights, raw = training weights
            self.sampler.load_state_dict(ckpt["raw_state_dict"])
        else:
            self.sampler.load_state_dict(sampler.state_dict())
        if self.ema is not None:
            self.ema.load_state_dict(sampler.state_dict())
        if "optimizer" in ckpt:
            self.opt.load_state_dict(ckpt["optimizer"])
        if "lr_scheduler" in ckpt:
            self.lr_sched.load_state_dict(ckpt["lr_scheduler"])
        self.step = int(ckpt.get("step", 0))
        if "rng" in ckpt:
            self._set_rng_state(ckpt["rng"])
        print(f"[trainer] resumed from {path} at step {self.step}")



def _as_rng_state(st):
    """random.Random state comes back from torch.load as lists; setstate needs tuples."""
    return tuple(tuple(x) if isinstance(x, list) else x for x in st)


_PALETTE = torch.tensor([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
                         [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212],
                         [0, 128, 128], [220, 190, 255], [170, 110, 40], [255, 250, 200], [128, 0, 0],
                         [170, 255, 195], [128, 128, 0], [255, 215, 180], [0, 0, 128], [128, 128, 128]]) / 127.5 - 1


def _cluster_overlay(labels: torch.Tensor, fg: torch.Tensor, grid, size) -> torch.Tensor:
    """[3, H, W] in [-1, 1]: one colour per MIC cluster, grey = foreground noise, black = background."""
    h, w = grid
    lab, fgm = labels.reshape(h, w).long(), fg.reshape(h, w)
    img = torch.full((3, h, w), -1.0)
    img[:, fgm] = 0.0
    for c in lab.unique().tolist():
        if c >= 0:
            img[:, lab == c] = _PALETTE[c % len(_PALETTE)][:, None]
    return torch.nn.functional.interpolate(img[None], size=tuple(size), mode="nearest")[0]


def _draw_boxes(img: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Draw xyxy boxes (in [0, 1]) on a [-1, 1] image [3, H, W]."""
    import numpy as np
    from PIL import Image, ImageDraw

    arr = ((img.detach().float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    pil = Image.fromarray(arr)
    d = ImageDraw.Draw(pil)
    h, w = arr.shape[:2]
    for x0, y0, x1, y1 in boxes.tolist():
        d.rectangle([x0 * w, y0 * h, x1 * w, y1 * h], outline=(0, 255, 255), width=3)
    out = torch.from_numpy(np.asarray(pil).copy()).permute(2, 0, 1).float() / 127.5 - 1
    return out.to(img.device)
