"""Does the sampler make DIFFERENT edits for different n? (CPU; any sampler type)

For many noises and n = 1..10: edit_n = coarse band of (z_n − ε). Prints the edit size per n and the cosine
similarity between the edits of every pair of counts (averaged over noises). A sampler that collapsed n into a
switch shows blocks of ~1.0 (e.g. n = 1 and n = 10 getting the same edit).

    python scripts/edit_similarity.py runs/<run>/sampler_last.pt [--noises 64] [--size 64]
"""
import argparse

import torch
import torch.nn.functional as F
from _common import ROOT  # noqa: F401

from countsampler.novel.lowband import split_bands
from countsampler.training import load_sampler_checkpoint


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("--noises", type=int, default=64)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--raw", action="store_true", help="use the raw (non-EMA) weights if stored")
    args = ap.parse_args()
    s, ck = load_sampler_checkpoint(args.ckpt)
    if args.raw and "raw_state_dict" in ck:
        s.load_state_dict(ck["raw_state_dict"])
    torch.manual_seed(0)
    eps = torch.randn(args.noises, ck["latent_channels"], args.size, args.size)
    pool = int(ck["sampler_config"].get("pool", 4))
    edits = []
    for n in range(1, 11):
        z = s(eps, torch.full((args.noises,), n))
        edits.append(split_bands(z - eps, pool)[0].flatten(1))
    E = torch.stack(edits)                                     # [10, noises, D]
    D = E.shape[-1]
    print(f"step {ck['step']}: edit size d_low per n = " +
          " ".join(f"{n + 1}:{float(e.norm(dim=-1).mean() / D ** 0.5):.2f}" for n, e in enumerate(E)))
    cos = F.cosine_similarity(E[:, None], E[None, :], dim=-1).mean(-1)
    print("cosine similarity of the edits (rows/cols n = 1..10):")
    for i in range(10):
        print(f"  n={i + 1:2d} " + " ".join(f"{float(c):5.2f}" for c in cos[i]))
    off = cos[~torch.eye(10, dtype=torch.bool)]
    print(f"mean off-diagonal similarity {float(off.mean()):.2f}; n=1 vs n=10: {float(cos[0, 9]):.2f}")


if __name__ == "__main__":
    main()
