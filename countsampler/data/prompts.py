"""Prompt templates p_n for counts n (spec §1, §7).

    build_prompt("{count} {color} {shape}", 3, "red", "circle")  -> ("three red circles", "circles")
    include_count=False (ablation §7)                             -> ("red circles", "circles")
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
                "nineteen", "twenty"]

_IRREGULAR = {"cross": "crosses", "box": "boxes", "sheep": "sheep", "deer": "deer", "fish": "fish",
              "mouse": "mice", "knife": "knives", "person": "people", "man": "men", "woman": "women",
              "child": "children", "goose": "geese", "tooth": "teeth", "foot": "feet"}


def pluralize(noun: str) -> str:
    """Plural of a (possibly multi-word) noun; only the last word changes ("wine glass" -> "wine glasses")."""
    head, _, last = noun.rpartition(" ")
    if last in _IRREGULAR:
        plural = _IRREGULAR[last]
    elif last.endswith(("s", "x", "z", "ch", "sh")):
        plural = last + "es"
    else:
        plural = last + "s"
    return f"{head} {plural}" if head else plural


def count_phrase(n: int, fmt: str = "word") -> str:
    if fmt == "word" and 0 <= n < len(NUMBER_WORDS):
        return NUMBER_WORDS[n]
    return str(n)


def build_prompt(template: str, n: int, color: str, shape: str, count_format: str = "word",
                 include_count: bool = True) -> tuple[str, str]:
    """Returns (prompt, object_word). The object word is the token whose cross-attention is read."""
    noun = shape if (include_count and n == 1) else pluralize(shape)
    count = count_phrase(n, count_format) if include_count else ""
    text = template.format(count=count, color=color, shape=noun)
    text = re.sub(r"\s+", " ", text).strip()
    return text, noun


@dataclass
class PromptSet:
    """One base noise ε gets one (color, shape, template) and a set N of J counts."""

    color: str
    shape: str
    template: str
    label_count: int
    counts: list[int]


class PromptSampler:
    """Samples (color, shape, template) and the J-count set N for each base noise (spec §7 steps 1-2)."""

    def __init__(self, data_cfg, split: str = "train", seed: int = 0):
        self.cfg = data_cfg
        self.n_max = int(data_cfg.n_max)
        self.colors = list(data_cfg.colors)
        self.shapes = list(data_cfg.train_shapes if split == "train" else data_cfg.heldout_shapes)
        self.templates = list(data_cfg.templates)
        self.count_format = data_cfg.get("count_format", "word")
        self.include_count = bool(data_cfg.get("include_count", True))
        self.rng = random.Random(seed)

    def sample(self, j: int) -> PromptSet:
        if j > self.n_max:
            raise ValueError(f"counts_per_eps J={j} exceeds n_max={self.n_max}")
        label = self.rng.randint(1, self.n_max)
        others = self.rng.sample([n for n in range(1, self.n_max + 1) if n != label], j - 1)
        return PromptSet(color=self.rng.choice(self.colors), shape=self.rng.choice(self.shapes),
                         template=self.rng.choice(self.templates), label_count=label,
                         counts=[label] + others)

    def prompt(self, n: int, color: str, shape: str, template: str | None = None) -> tuple[str, str]:
        return build_prompt(template or self.templates[0], n, color, shape, self.count_format,
                            self.include_count)


class ObjectPromptSampler:
    """Object prompts for Method M.

    data.object_template "{object}" (default): noun only, the text never contains the number ("apples").
    data.object_template "{count} {object}": the SAME n the sampler gets is written into the prompt as a
    word ("five apples", singular for n = 1: "one apple"); data.count_format word|digit.
    data.prompt_mode = object; data.objects (training nouns), data.heldout_objects, data.counts (allowed n,
    default 1..n_max), data.plural (true: "apples").
    Same interface as PromptSampler; `color` is always "" and `shape` holds the noun.
    """

    def __init__(self, data_cfg, split: str = "train", seed: int = 0):
        self.cfg = data_cfg
        self.n_max = int(data_cfg.n_max)
        file_counts = None
        if data_cfg.get("objects_file"):            # e.g. configs/objects/countable_objects.json
            spec = load_objects_file(data_cfg.objects_file)
            want = "train" if split == "train" else "heldout"
            objs = [o["name"] for o in spec["objects"] if o.get("split", "train") == want]
            file_counts = spec.get("counts")
        else:
            objs = data_cfg.get("objects") if split == "train" else data_cfg.get("heldout_objects")
        self.objects = list(objs or [])
        if not self.objects:
            raise ValueError(f"data.prompt_mode=object needs data.objects_file or "
                             f"data.{'objects' if split == 'train' else 'heldout_objects'}")
        self.counts = [int(c) for c in (data_cfg.get("counts") or file_counts or range(1, self.n_max + 1))]
        self.template = data_cfg.get("object_template", "{object}")
        # data.object_templates: several prompt formats, one drawn per prompt set (e.g. "{count} {object}",
        # "a photo of {count} {object}", "{count} {object} on a table"); every one must contain {count}.
        # Unset = the single object_template (and the random stream is exactly as before).
        self.templates = [str(t) for t in (data_cfg.get("object_templates") or [])]
        if any("{count}" not in t for t in self.templates):
            raise ValueError("every data.object_templates entry must contain {count}")
        self.plural = bool(data_cfg.get("plural", True))
        self.count_format = data_cfg.get("count_format", "word")
        # data.count_weights: sampling weight per entry of counts (e.g. more high-n images); default uniform
        cw = data_cfg.get("count_weights")
        self.count_weights = [float(w) for w in cw] if cw else None
        if self.count_weights is not None and len(self.count_weights) != len(self.counts):
            raise ValueError("data.count_weights must have one weight per entry of data.counts")
        self.rng = random.Random(seed)

    def noun(self, obj: str) -> str:
        return pluralize(obj) if self.plural else obj

    def sample(self, j: int) -> PromptSet:
        if j > len(self.counts):
            raise ValueError(f"counts_per_eps J={j} exceeds the {len(self.counts)} allowed counts {self.counts}")
        if self.count_weights is None:
            counts = self.rng.sample(self.counts, j)
        else:                                            # weighted, without replacement
            pool, w, counts = list(self.counts), list(self.count_weights), []
            for _ in range(j):
                i = self.rng.choices(range(len(pool)), weights=w)[0]
                counts.append(pool.pop(i))
                w.pop(i)
        obj = self.rng.choice(self.objects)
        tpl = self.rng.choice(self.templates) if self.templates else self.template
        return PromptSet(color="", shape=obj, template=tpl, label_count=counts[0], counts=counts)

    def prompt(self, n: int, color: str, shape: str, template: str | None = None) -> tuple[str, str]:
        """(prompt, object_word). The number appears only if the template has {count}; it is always n."""
        tpl = template or self.template
        word = shape if ("{count}" in tpl and n == 1) else self.noun(shape)     # "one apple", "five apples"
        text = tpl.format(object=word, count=count_phrase(int(n), self.count_format))
        return re.sub(r"\s+", " ", text).strip(), word


def load_objects_file(path) -> dict:
    """configs/objects/*.json: {"counts": [...], "objects": [{"name", "plural", "owl_query", "split", ...}]}."""
    import json
    from pathlib import Path

    p = Path(path)
    if not p.exists():                                  # relative to the repository root
        p = Path(__file__).resolve().parents[2] / path
    return json.loads(p.read_text(encoding="utf-8"))


def build_prompt_sampler(data_cfg, split: str = "train", seed: int = 0):
    """`data.prompt_mode`: "shapes" (default, PromptSampler) or "object" (ObjectPromptSampler)."""
    if data_cfg.get("prompt_mode", "shapes") == "object":
        return ObjectPromptSampler(data_cfg, split=split, seed=seed)
    return PromptSampler(data_cfg, split=split, seed=seed)
