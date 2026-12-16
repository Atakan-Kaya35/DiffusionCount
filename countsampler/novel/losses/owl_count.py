"""
╔══════════════════════════════════════════════════════════════════════════════════╗
║  ★ NOVEL ★  GROUNDED COUNT LOSS: a frozen OWLv2 detector as a differentiable     ║
║  critic on the decoded image (adapted from D2D, arXiv 2510.19278, §3.1)          ║
╠══════════════════════════════════════════════════════════════════════════════════╣
║  image x̂ (decoded with gradient) → resize 960 + CLIP-normalise (in torch)        ║
║     → OWLv2(query "a photo of a <object>") → one logit z_i per box               ║
║  Instance selection (no gradient, boxes only):                                   ║
║     candidates: score ≥ cand_threshold and area ≥ min_area (no specks)           ║
║     drop GROUP boxes: a box that contains ≥ group_min strong boxes               ║
║     greedy NMS by score: drop a box if IoU > nms_iou or IoS > contain            ║
║       (IoS = intersection / smaller area, removes nested duplicates)             ║
║  Rank hinge (target-aware, unlike D2D's push-all-down term):                     ║
║     sort kept logits z_(1) ≥ z_(2) ≥ ...;  "exactly n" ⇔ top n above τ_z,        ║
║     the rest below:                                                              ║
║     L = (1/n)[Σ_{r≤n} ReLU(m − (z_(r) − τ_z)) + Σ_{r>n} ReLU(m + (z_(r) − τ_z))]  ║
║  Soft count (monitoring): k̂ = Σ_kept σ((z_i − τ_z)/T).                           ║
║  Evaluate with a DIFFERENT counter (YOLOv9 / CountGD): this one is optimised.    ║
╚══════════════════════════════════════════════════════════════════════════════════╝
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class OwlParams:
    threshold: float = 0.2         # τ (score); τ_z = logit(τ). D2D uses 0.2
    margin: float = 0.5            # m, in logits
    temp: float = 0.25             # T of the monitoring soft count, in logits
    cand_threshold: float = 0.05   # boxes below this score are never instances
    nms_iou: float = 0.5
    contain: float = 0.8           # IoS above this = nested duplicate
    group_min: int = 2             # a box containing this many strong boxes is a group box
    max_rank: int = 50             # only the top max_rank kept boxes enter the hinge
    min_area: float = 0.005        # boxes smaller than this fraction of the image are specks, never instances


def cxcywh_to_xyxy(b: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def _pairwise(b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """intersection [N, N] and area [N] of xyxy boxes."""
    lt = torch.maximum(b[:, None, :2], b[None, :, :2])
    rb = torch.minimum(b[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp_min(0).prod(-1)
    area = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    return inter, area


@torch.no_grad()
def select_instances(scores: torch.Tensor, boxes_xyxy: torch.Tensor, p: OwlParams,
                     cand_threshold: float | None = None, max_candidates: int = 300) -> torch.Tensor:
    """Indices (into the N boxes of one image) of distinct object instances, highest score first."""
    thr = p.cand_threshold if cand_threshold is None else cand_threshold
    area_all = (boxes_xyxy[:, 2:] - boxes_xyxy[:, :2]).clamp_min(0).prod(-1)
    cand = ((scores >= thr) & (area_all >= p.min_area)).nonzero()[:, 0]
    if cand.numel() == 0:
        return cand
    cand = cand[scores[cand].argsort(descending=True)][:max_candidates]
    s, b = scores[cand], boxes_xyxy[cand]
    inter, area = _pairwise(b)
    smaller = torch.minimum(area[:, None], area[None, :]).clamp_min(1e-9)
    ios = inter / smaller
    iou = inter / (area[:, None] + area[None, :] - inter).clamp_min(1e-9)
    # group boxes: i contains j (j is the smaller one, mostly inside i) for >= group_min strong j
    contains = (inter / area[None, :].clamp_min(1e-9) >= p.contain) & (area[:, None] > area[None, :])
    group = (contains & (s >= p.threshold)[None, :]).sum(1) >= p.group_min
    keep: list[int] = []
    for i in range(len(cand)):
        if group[i]:
            continue
        if keep and bool(((iou[i, keep] > p.nms_iou) | (ios[i, keep] > p.contain)).any()):
            continue
        keep.append(i)
    return cand[torch.tensor(keep, dtype=torch.long, device=cand.device)] if keep else cand[:0]


@torch.no_grad()
def hard_count(logits: torch.Tensor, boxes_xyxy: torch.Tensor, p: OwlParams) -> int:
    """OWLv2 hard count of ONE image from stored detections (logits [N], xyxy boxes [N, 4]): the same number
    OwlCountCritic.count_loss reports as `hard` for previews / evaluation. Lets the selection settings be
    re-tuned offline on saved detections."""
    scores = torch.sigmoid(logits.float())
    keep = select_instances(scores, boxes_xyxy.float(), p)[: max(p.max_rank, 1)]
    return int((scores[keep] > p.threshold).sum())


class OwlCountCritic:
    """Frozen OWLv2 (eval, requires_grad=False, NOT under no_grad) as a differentiable counting critic."""

    def __init__(self, model_id: str = "google/owlv2-base-patch16-ensemble", device="cuda",
                 dtype: torch.dtype = torch.float32, gradient_checkpointing: bool = True,
                 params: OwlParams | None = None):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id, attn_implementation="sdpa")
        self.model.to(device=device, dtype=dtype).requires_grad_(False)
        if gradient_checkpointing:
            # HF only checkpoints in train mode; OWLv2 has no dropout, so train() changes nothing else.
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.train()
        else:
            self.model.eval()
        ip = self.processor.image_processor
        self.size = int(ip.size["height"])
        self.mean = torch.tensor(ip.image_mean, device=device, dtype=dtype)[None, :, None, None]
        self.std = torch.tensor(ip.image_std, device=device, dtype=dtype)[None, :, None, None]
        self.device, self.dtype = torch.device(device), dtype
        self.p = params or OwlParams()
        self._text: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    @staticmethod
    def query(noun: str) -> str:
        """Same text as owl_query in configs/objects/countable_objects.json."""
        return f"a photo of {'an' if noun[:1].lower() in 'aeiou' else 'a'} {noun}"

    def _tokens(self, queries: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        for q in set(queries) - set(self._text):
            t = self.processor(text=[[q]], return_tensors="pt")
            self._text[q] = (t["input_ids"][0], t["attention_mask"][0])
        ids = torch.stack([self._text[q][0] for q in queries]).to(self.device)
        mask = torch.stack([self._text[q][1] for q in queries]).to(self.device)
        return ids, mask

    def preprocess(self, images: torch.Tensor) -> torch.Tensor:
        """[-1, 1] square images [B, 3, H, W] -> OWLv2 pixel values (differentiable)."""
        x = ((images.clamp(-1, 1) + 1) / 2).to(self.dtype)
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return (x - self.mean) / self.std

    def detect(self, images: torch.Tensor, nouns: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-box logits [B, N] (with grad) and xyxy boxes in [0, 1] [B, N, 4] (no grad)."""
        ids, mask = self._tokens([self.query(n) for n in nouns])
        out = self.model(pixel_values=self.preprocess(images), input_ids=ids, attention_mask=mask)
        return out.logits[..., 0].float(), cxcywh_to_xyxy(out.pred_boxes.detach().float())

    def count_loss(self, images: torch.Tensor, nouns: list[str], counts: torch.Tensor) -> dict:
        """Per image [B]: the rank hinge (`loss`), the boundary hinge (`bnd`), the differentiable soft count
        (`soft_grad`), plus the hard count, a detached soft count, the kept boxes and the per-image sorted
        margins u (`margins`, with gradient) for the margin losses below.

        Margins u_r = z_(r) − τ_z of the selected instances, sorted (highest first):
          rank hinge      (1/n)[Σ_{r≤n} ReLU(m − u_r) + Σ_{r>n} ReLU(m + u_r)]
          boundary hinge  ReLU(m − u_n) + ReLU(m + u_{n+1})      (terms dropped when the instance is missing)
          soft count      k̂ = Σ_r σ(u_r / T)
        """
        p = self.p
        z, boxes = self.detect(images, nouns)
        tau_z = math.log(p.threshold / (1 - p.threshold))
        losses, bnds, soft_grad, hard, kept_boxes, margins = [], [], [], [], [], []
        for i in range(z.shape[0]):
            n = int(counts[i])
            scores = torch.sigmoid(z[i].detach())
            keep = select_instances(scores, boxes[i], p)
            if keep.numel() < n:   # too few candidates: take the best "almost-objects" too, so they can be pushed up
                keep = select_instances(scores, boxes[i], p, cand_threshold=0.0)
            keep = keep[: max(p.max_rank, n + 1)]
            zi = z[i, keep] - tau_z                                       # sorted, highest first
            zero = 0.0 * z[i].sum()                                       # keeps every term in the graph
            margins.append(zi + zero)
            above, below = zi[:n], zi[n:]
            loss = F.relu(p.margin - above).sum() + F.relu(p.margin + below).sum() + zero
            losses.append(loss / max(n, 1))
            bnd = zero
            if 1 <= n <= zi.numel():
                bnd = bnd + F.relu(p.margin - zi[n - 1])
            if n < zi.numel():
                bnd = bnd + F.relu(p.margin + zi[n])
            bnds.append(bnd)
            soft_grad.append(torch.sigmoid(zi / p.temp).sum() + zero)
            hard.append(int((zi.detach() > 0).sum()))
            kept_boxes.append(boxes[i, keep][zi.detach() > 0].cpu())        # instances above τ, for drawing
        dev = z.device
        soft_grad = torch.stack(soft_grad)
        return {"loss": torch.stack(losses), "bnd": torch.stack(bnds), "soft_grad": soft_grad,
                "soft": soft_grad.detach(), "hard": torch.tensor(hard, device=dev), "boxes": kept_boxes,
                "margins": margins}


# ------------------------------------------------------------------------------ random views (EOT)
@dataclass
class ViewParams:
    """Random, count-preserving views of the image for an expectation-over-transformation loss: the count loss is
    averaged over several views, so its gradient cannot rely on the exact pixel positions of one image (a standard
    defence against adversarial images, and a smoother signal when the generator shifts objects slightly)."""
    zoom_max: float = 1.12     # random crop-in: zoom in [1, zoom_max] with a random offset (no padding, no duplicates)
    flip: bool = True          # random horizontal flip
    blur_max: float = 1.0      # Gaussian blur sigma in [0, blur_max] pixels (at the image's own resolution)
    noise_std: float = 0.02    # additive pixel noise, in [-1, 1] image units


def draw_views(k: int, vp: ViewParams, gen: torch.Generator) -> list[dict]:
    """k random view settings (drawn on the CPU from `gen`, so a fixed generator gives the same views)."""
    views = []
    for _ in range(k):
        u = torch.rand(5, generator=gen).tolist()
        zoom = 1.0 + (vp.zoom_max - 1.0) * u[0]
        room = 1.0 - 1.0 / zoom                       # the crop window can move this far (normalised coordinates)
        views.append({"zoom": zoom, "ox": room * (2 * u[1] - 1), "oy": room * (2 * u[2] - 1),
                      "flip": bool(vp.flip and u[3] < 0.5), "blur": vp.blur_max * u[4],
                      "noise_std": vp.noise_std, "noise_seed": int(torch.randint(0, 2**31 - 1, (1,), generator=gen))})
    return views


def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma < 0.1:
        return x
    r = max(1, int(math.ceil(2.5 * sigma)))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def apply_view(images: torch.Tensor, v: dict) -> torch.Tensor:
    """One random view of [-1, 1] images [B, 3, H, W] (differentiable, same size). Identity for
    zoom 1, no flip, blur 0, noise 0."""
    B = images.shape[0]
    s = 1.0 / v["zoom"]
    theta = images.new_tensor([[s * (-1.0 if v["flip"] else 1.0), 0.0, v["ox"]], [0.0, s, v["oy"]]])
    if s != 1.0 or v["flip"] or v["ox"] or v["oy"]:
        grid = F.affine_grid(theta.expand(B, 2, 3), list(images.shape), align_corners=False)
        images = F.grid_sample(images, grid, mode="bilinear", padding_mode="border", align_corners=False)
    images = _gaussian_blur(images, float(v["blur"]))
    if v["noise_std"] > 0:
        g = torch.Generator().manual_seed(int(v["noise_seed"]))
        images = images + v["noise_std"] * torch.randn(images.shape, generator=g).to(images.device, images.dtype)
    return images


def log_ratio_count_loss(k_hat: torch.Tensor, n: torch.Tensor, c: float = 0.5, kappa: float = 0.5) -> torch.Tensor:
    """Huber_κ(log((k̂ + c)/(n + c))) per image: equal push in log space for too many and too few objects."""
    e = torch.log(k_hat + c) - torch.log(n.to(k_hat.dtype) + c)
    a = e.abs()
    return torch.where(a <= kappa, 0.5 * e ** 2, kappa * (a - 0.5 * kappa))


def pairwise_order_loss(k_hat: torch.Tensor, n: torch.Tensor, group: torch.Tensor, gamma: float = 0.5,
                        c: float = 0.5) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Mean over pairs (a, b) of the same base noise with n_a < n_b of
    ReLU(γ·log(n_b/n_a) − log((k̂_b + c)/(k̂_a + c))). Also returns the hard pair accuracy inputs (pair indices)."""
    idx_a, idx_b = [], []
    g, nn_ = group.tolist(), n.tolist()
    for a in range(len(g)):
        for b in range(len(g)):
            if g[a] == g[b] and nn_[a] < nn_[b]:
                idx_a.append(a)
                idx_b.append(b)
    if not idx_a:
        return 0.0 * k_hat.sum(), None
    ia = torch.tensor(idx_a, device=k_hat.device)
    ib = torch.tensor(idx_b, device=k_hat.device)
    nf = n.to(k_hat.dtype)
    target = gamma * (torch.log(nf[ib]) - torch.log(nf[ia]))
    got = torch.log(k_hat[ib] + c) - torch.log(k_hat[ia] + c)
    return F.relu(target - got).mean(), torch.stack([ia, ib])


def balanced_rank_hinge(u: torch.Tensor, n: int, margin: float = 0.5) -> torch.Tensor:
    """Rank hinge with the two sides weighted equally (no 1/n bias towards small counts).

    u: sorted margins of one image (highest first). "Exactly n" ⇔ u_n > 0 > u_{n+1}.
      missing = top-n boxes with u_r < m       extra = boxes after n with u_r > −m
      L = mean_missing ReLU(m − u_r) + mean_extra ReLU(m + u_r)
    Every violating box gets the same push (a ReLU, so confident boxes are not ignored), and too many
    and too few objects get equally large pushes."""
    zero = 0.0 * u.sum()
    above, below = u[:n], u[n:]
    miss, extra = F.relu(margin - above), F.relu(margin + below)
    l_a = miss.sum() / (miss > 0).sum().clamp_min(1)
    l_b = extra.sum() / (extra > 0).sum().clamp_min(1)
    return l_a + l_b + zero


def gap_count_loss(u: torch.Tensor, n: int, temp: float = 0.25, margin: float = 0.5,
                   floor: float = -3.0) -> tuple[torch.Tensor, int]:
    """Threshold-free "largest drop" count plus the boundary hinge that ties it to the threshold.

    gaps g_r = u_r − u_{r+1} (u_{K+1} = floor, a constant); count_gap = argmax_r g_r.
      L = −log softmax(g / T)[n]  +  ReLU(m − u_n) + ReLU(m + u_{n+1})
    The first term makes the biggest drop sit right after the n-th box (count as a classification over
    drop positions; every box enters two gaps). Alone it is shift-invariant, so 5 crisp + 13 dull objects
    would satisfy it; the boundary hinge makes the drop straddle the detection threshold.
    Returns (loss, current gap count)."""
    zero = 0.0 * u.sum()
    ext = torch.cat([u, u.new_full((1,), floor)])
    g = ext[:-1] - ext[1:]
    gap_count = int(g.detach().argmax()) + 1 if g.numel() else 0
    loss = zero
    if 1 <= n <= g.numel():
        loss = loss - F.log_softmax(g / temp, dim=0)[n - 1]
        loss = loss + F.relu(margin - u[n - 1])
    elif n > g.numel():                               # fewer boxes than n: push every box up
        loss = loss + F.relu(margin - u).mean()
    if n < u.numel():
        loss = loss + F.relu(margin + u[n])
    return loss, gap_count
