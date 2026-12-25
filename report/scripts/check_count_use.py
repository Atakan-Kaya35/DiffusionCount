"""Does the reported Method M checkpoint use the requested count n? (Section V-A, "The Trained Edit Ignores the Count")

    python scripts/check_count_use.py path/to/runs/m_long_rmsprop_sdxl/sampler_step001208.pt      # needs only numpy

The forward pass of LowBandSampler (countsampler/novel/lowband.py, branch method-m-owl-sampler) is written out in NumPy,
so neither torch nor a GPU is needed. The checkpoint is read with an unpickler that accepts tensors only.
"""
import collections, io, math, pickle, sys, zipfile
import numpy as np

COUNTS, NOISES, DILATIONS = range(1, 21), 256, (1, 2, 4, 1)            # every count on 16 noises, one count on all 256
TYPES = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64, "LongStorage": np.int64,
         "IntStorage": np.int32, "BoolStorage": np.bool_, "ByteStorage": np.uint8}


def load_weights(path):
    z = zipfile.ZipFile(path)
    pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))

    def tensor(storage, offset, size, stride, *_):
        a = np.frombuffer(z.read(pkl[:-8] + "data/" + storage[1]), TYPES[storage[0]])[offset:]
        return np.lib.stride_tricks.as_strided(a, tuple(size), [s * a.itemsize for s in stride]).copy()

    class Other(dict):                                                  # configs and the like: ignored
        def __init__(self, *a, **k): super().__init__()
        def __setstate__(self, s): pass

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("collections", "OrderedDict"): return collections.OrderedDict
            if module == "torch._utils" and name.startswith("_rebuild_tensor"): return tensor
            if module == "torch" and name.endswith("Storage"): return name
            if module == "torch" or module.startswith("omegaconf"): return Other
            raise pickle.UnpicklingError(f"not allowed: {module}.{name}")
        def persistent_load(self, pid): return pid[1:3]
    return {k: v.astype(np.float32) for k, v in Reader(io.BytesIO(z.read(pkl))).load()["state_dict"].items()}


def silu(x): return x / (1 + np.exp(-np.clip(x, -60, 60)))


def conv(x, name, d=1):                                                 # 3x3, padding = dilation = d
    w, (b, c, h, k) = P[name + ".weight"], x.shape
    p = np.pad(x, ((0, 0), (0, 0), (d, d), (d, d)))
    cols = np.stack([p[:, :, i * d:i * d + h, j * d:j * d + k] for i in range(3) for j in range(3)], 2)      # b c 9 h k
    y = w.reshape(len(w), -1) @ cols.transpose(1, 2, 0, 3, 4).reshape(c * 9, -1)
    return y.reshape(len(w), b, h, k).transpose(1, 0, 2, 3) + P[name + ".bias"][None, :, None, None]


def group_norm(x, name, groups=8):
    g = x.reshape(len(x), groups, -1)
    g = (g - g.mean(-1, keepdims=True)) / np.sqrt(g.var(-1, keepdims=True) + 1e-5)
    return g.reshape(x.shape) * P[name + ".weight"][None, :, None, None] + P[name + ".bias"][None, :, None, None]


def condition(n):                                                       # [SinEnc(log n), log n, n / 10] -> MLP
    dim, x = P["cond_mlp.0.weight"].shape[1] - 2, math.log(max(n, 1))
    a = x * np.exp(np.linspace(0, math.log(4.0), dim // 2))
    h = np.concatenate([np.sin(a), np.cos(a), [x, n / 10]])
    layers = sorted({int(k.split(".")[1]) for k in P if k.startswith("cond_mlp.")})
    for i in layers:
        h = P[f"cond_mlp.{i}.weight"] @ h + P[f"cond_mlp.{i}.bias"]
        h = silu(h) if i != layers[-1] else h
    return h.astype(np.float32)


def edit(low, n):                                                       # eta' - eta of Eq. (3)
    c, h = condition(n), conv(low, "conv_in")
    for i, d in enumerate(DILATIONS):
        gamma, beta = np.split(P[f"blocks.{i}.film.weight"] @ c + P[f"blocks.{i}.film.bias"], 2)
        x = group_norm(h, f"blocks.{i}.norm") * (1 + gamma[None, :, None, None]) + beta[None, :, None, None]
        h = h + conv(silu(x), f"blocks.{i}.conv", d)
    new = low + conv(silu(group_norm(h, "norm_out")), "conv_out")
    mean, std = (lambda a: a.mean((-2, -1), keepdims=True)), (lambda a: a.std((-2, -1), keepdims=True, ddof=1))
    return (new - mean(new)) / (std(new) + 1e-8) * std(low) + mean(low) - low


if __name__ == "__main__":
    P = load_weights(sys.argv[1])
    print("parameters:", sum(v.size for v in P.values()))
    print("largest weight of the count path: %.1e" % max(np.abs(v).max() for k, v in P.items()
                                                         if k.startswith("cond_mlp") or k.endswith("film.weight")))
    low = np.random.default_rng(0).standard_normal((NOISES, 4, 16, 16), dtype=np.float32)
    first = np.concatenate([edit(q, 1) for q in np.split(low, 16)])
    diff = max(np.abs(edit(low[:16], n) - first[:16]).max() for n in COUNTS)
    print(f"counts {COUNTS[0]} to {COUNTS[-1]}: largest difference to the edit for n=1: {diff:.1e}"
          f" (the edit itself has a root mean square of {np.sqrt((first ** 2).mean()):.3f})")
    pattern = first.mean(0)
    shared = ((pattern ** 2).mean() - first.var(0, ddof=1).mean() / NOISES) / (first ** 2).mean()
    print(f"share of the edit energy that is one fixed pattern: {shared:.2f}")
    r = np.maximum(*np.abs(np.mgrid[0:16, 0:16] - 7.5))
    for ch in range(4):
        print(f"  channel {ch}: centre {pattern[ch][r < 4].mean():+.2f}, border {pattern[ch][r > 6].mean():+.2f}")
