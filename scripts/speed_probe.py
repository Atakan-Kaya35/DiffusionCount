"""Time one batch of generate+decode and one OWLv2 pass, to diagnose slow runs."""
import os, sys, time, torch
WT = r"C:/Users/atakan/Documents/School/CS485/DiffusionCount/.claude/worktrees/cs485-gpu-setup-5bb57e"
sys.path.insert(0, WT); os.chdir(WT)
from countsampler.evaluation import build_hard_counter
from countsampler.evaluation.hard_counters import count_images
from countsampler.generator import FrozenTurboGenerator
from countsampler.utils.config import load_config
from countsampler.utils.misc import resolve_device, to_uint8_images
B = int(sys.argv[1]) if len(sys.argv) > 1 else 8
t = time.perf_counter(); cfg = load_config([f"{WT}/configs/base.yaml", f"{WT}/configs/gpu_8gb.yaml"], [f"generator.batch_chunk={os.environ.get('CHUNK', '4')}"])
print("chunk", cfg.generator.batch_chunk, "free GB", torch.cuda.mem_get_info()[0] / 1e9)
dev = resolve_device("auto"); gen = FrozenTurboGenerator.from_config(cfg.generator, dev)
owl = build_hard_counter("owlv2", device=gen.device, threshold=0.1, query_color=False)
print(f"load {time.perf_counter()-t:.1f}s  mem {torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)
z = torch.randn(B, *gen.latent_shape, device=dev)
for i in range(3):
    torch.cuda.synchronize(); t = time.perf_counter()
    with torch.no_grad():
        lat = gen.generate_latents(z, gen.encode_prompts(["five red crosses"] * B)); torch.cuda.synchronize(); t1 = time.perf_counter()
        u8 = to_uint8_images(gen.decode(lat)); torch.cuda.synchronize(); t2 = time.perf_counter()
    count_images(owl, list(u8), "red", "cross"); torch.cuda.synchronize(); t3 = time.perf_counter()
    print(f"B={B} gen {t1-t:.2f}s decode {t2-t1:.2f}s owl {t3-t2:.2f}s  peak {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
