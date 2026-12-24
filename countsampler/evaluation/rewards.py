"""The image rewards ReNO optimises (Eyring et al., NeurIPS 2024), with ReNO's weights, for small GPUs.

HPSv2.1 (x5), ImageReward (x1) and PickScore (x0.05). ReNO also has a CLIP ViT-H term with weight 0.01; it is left
out here (the official code exposes that as --disable_clip). Text features are computed once per prompt on the
CPU; each image tower visits the GPU in turn, so at most one is resident next to the generator.
"""
from __future__ import annotations

import re

import torch
import torch.nn.functional as F

MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def preprocess(img01: torch.Tensor) -> torch.Tensor:
    """ReNO's clip_img_transform(224) for square images in [0, 1]."""
    x = F.interpolate(img01, size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
    return (x - x.new_tensor(MEAN).view(1, 3, 1, 1)) / x.new_tensor(STD).view(1, 3, 1, 1)


class Tower:
    """Frozen module kept in pinned host memory; `with tower:` puts it on the GPU."""

    def __init__(self, module, dtype=torch.float16):
        self.m = module.to("cpu", dtype=dtype).eval().requires_grad_(False)
        self.host = [(t, t.data.pin_memory()) for t in [*self.m.parameters(), *self.m.buffers()]]
        self._home()

    def _home(self):
        for t, h in self.host:
            t.data = h

    def __enter__(self):
        for t, h in self.host:
            t.data = h.to("cuda", non_blocking=True)
        return self.m

    def __exit__(self, *_):
        self._home()


def load_hps() -> tuple:
    import open_clip
    from huggingface_hub import hf_hub_download

    model = open_clip.create_model("ViT-H-14", pretrained=None, precision="pure_fp16", device="cpu")
    sd = torch.load(hf_hub_download("xswu/HPSv2", "HPS_v2.1_compressed.pt"), map_location="cpu")["state_dict"]
    model.load_state_dict(sd)
    model.set_grad_checkpointing(True)
    return model, open_clip.get_tokenizer("ViT-H-14")


def load_pickscore():
    from transformers import CLIPModel

    return CLIPModel.from_pretrained("yuvalkirstain/PickScore_v1", dtype=torch.float16)


def load_imagereward() -> tuple:
    """ImageReward-v1.0 weights in transformers' BLIP modules (the official package needs an old transformers)."""
    from huggingface_hub import hf_hub_download
    from transformers import BertTokenizer
    from transformers.models.blip.configuration_blip import BlipTextConfig, BlipVisionConfig
    from transformers.models.blip.modeling_blip import BlipVisionModel
    from transformers.models.blip.modeling_blip_text import BlipTextModel

    sd = torch.load(hf_hub_download("THUDM/ImageReward", "ImageReward.pt"), map_location="cpu")
    vision = BlipVisionModel(BlipVisionConfig(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24,
                                              num_attention_heads=16, image_size=224, patch_size=16,
                                              layer_norm_eps=1e-6))
    text = BlipTextModel(BlipTextConfig(vocab_size=30524, hidden_size=768, encoder_hidden_size=1024,
                                        intermediate_size=3072, num_hidden_layers=12, num_attention_heads=12,
                                        max_position_embeddings=512, layer_norm_eps=1e-12), add_pooling_layer=False)
    mlp = torch.nn.Sequential(*[torch.nn.Linear(a, b) for a, b in
                                ((768, 1024), (1024, 128), (128, 64), (64, 16), (16, 1))])
    v, t = {}, {}
    names = {"cls_token": "embeddings.class_embedding", "pos_embed": "embeddings.position_embedding",
             "patch_embed.proj": "embeddings.patch_embedding", "norm": "post_layernorm"}
    for k, x in sd.items():
        if k.startswith("blip.visual_encoder."):
            k = k[len("blip.visual_encoder."):]
            k = re.sub(r"^blocks\.(\d+)\.", r"encoder.layers.\1.", k)
            for a, b in ((".attn.qkv.", ".self_attn.qkv."), (".attn.proj.", ".self_attn.projection."),
                         (".norm1.", ".layer_norm1."), (".norm2.", ".layer_norm2.")):
                k = k.replace(a, b)
            for a, b in names.items():
                if k == a or k.startswith(a + "."):
                    k = b + k[len(a):]
            v[k] = x
        elif k.startswith("blip.text_encoder."):
            t[k[len("blip.text_encoder."):]] = x
    vision.load_state_dict(v)
    missing, extra = text.load_state_dict(t, strict=False)
    if [m for m in missing if "position_ids" not in m] or [e for e in extra if "position_ids" not in e]:
        raise RuntimeError(f"ImageReward text encoder mismatch: missing {missing[:5]}, unexpected {extra[:5]}")
    linear = [i for i in range(10) if f"mlp.layers.{i}.weight" in sd]
    mlp.load_state_dict({f"{j}.{p}": sd[f"mlp.layers.{i}.{p}"] for j, i in enumerate(linear)
                         for p in ("weight", "bias")})
    vision.gradient_checkpointing_enable()
    net = torch.nn.ModuleDict({"vision": vision, "text": text, "mlp": mlp})
    return net, BertTokenizer.from_pretrained("bert-base-uncased")


def imagereward_score(net, tokens, x):
    dt = net["mlp"][0].weight.dtype
    emb = net["vision"](pixel_values=x.to(dt)).last_hidden_state
    out = net["text"](input_ids=tokens.input_ids, attention_mask=tokens.attention_mask, encoder_hidden_states=emb,
                      encoder_attention_mask=torch.ones(emb.shape[:2], dtype=torch.long, device=emb.device))
    return (net["mlp"](out.last_hidden_state[:, 0]).float()[:, 0] - 0.16717362830052426) / 1.0333394966054072


class PickVision(torch.nn.Module):
    def __init__(self, clip):
        super().__init__()
        self.vision_model, self.visual_projection = clip.vision_model, clip.visual_projection

    def forward(self, x):
        return self.visual_projection(self.vision_model(pixel_values=x).pooler_output)


class RenoRewards:
    def __init__(self):
        self.hps_clip, self.tok = load_hps()
        self.pick_clip = load_pickscore()
        ir, self.ir_tok = load_imagereward()
        self.hps = Tower(self.hps_clip.visual)  # only the image towers visit the GPU
        self.pick = Tower(PickVision(self.pick_clip))
        self.ir = Tower(ir)
        self.text = {}

    @torch.no_grad()
    def _text(self, prompt):
        """Text features, computed once per prompt on the CPU."""
        if prompt not in self.text:
            ids = self.tok([prompt])
            h = F.normalize(self.hps_clip.encode_text(ids).float(), dim=-1)
            n = int((ids[0] != 0).sum())  # PickScore uses the same CLIP BPE; drop the padding
            out = self.pick_clip.text_model(input_ids=ids[:, :n]).pooler_output
            p = F.normalize(self.pick_clip.text_projection(out).float(), dim=-1)
            p = p * self.pick_clip.logit_scale.exp().float()
            t = self.ir_tok(prompt, padding="max_length", truncation=True, max_length=35, return_tensors="pt")
            self.text[prompt] = (h.cuda(), p.cuda(), t.to("cuda"))
        return self.text[prompt]

    def terms(self, prompt):
        """[(name, tower, weight, x -> loss)], losses as in the official ReNO code."""
        h, p, t = self._text(prompt)
        return [("hps", self.hps, 5.0, lambda m, x: 1 - (F.normalize(m(x.half()).float(), dim=-1) @ h.T)
                 .squeeze()),
                ("imagereward", self.ir, 1.0, lambda m, x: (2 - imagereward_score(m, t, x)).mean()),
                ("pickscore", self.pick, 0.05,
                 lambda m, x: 30 - (F.normalize(m(x.half()).float(), dim=-1) @ p.T).squeeze())]

    def loss_and_grad(self, img01, prompt, grad=True):
        """Weighted loss and its gradient w.r.t. the image in [0, 1]; one tower on the GPU at a time."""
        img = img01.detach().requires_grad_(grad)
        total, g, parts = 0.0, torch.zeros_like(img), {}
        for name, tower, w, fn in self.terms(prompt):
            with tower as m, torch.set_grad_enabled(grad):
                loss = fn(m, preprocess(img))
                if grad:
                    g += torch.autograd.grad(w * loss, img)[0]
            parts[name] = loss.item()
            total += w * loss.item()
        return total, g, parts
