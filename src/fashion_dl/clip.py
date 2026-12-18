"""Zero-shot classification with CLIP (optional: ``pip install -e ".[clip]"``).

The lab's second part asked whether a large pre-trained model could classify
Fashion-MNIST with no training at all. CLIP scores each image against one text
prompt per class and picks the most similar. Two choices matter beyond the lab's
setup, and are tested as variants:

* **prompt wording** – "A photo of a Shirt" (the lab's) vs. a prompt that says the
  image is a low-resolution grayscale piece of clothing;
* **polarity** – Fashion-MNIST stores garments as light-on-black, the opposite of
  the product photos CLIP was trained on. Inverting the image fixes that.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import CLASS_NAMES

MODEL_ID = "openai/clip-vit-base-patch32"


@dataclass(frozen=True)
class Variant:
    key: str
    label: str
    template: str
    invert: bool


VARIANTS = (
    Variant("lab", "Lab prompt, raw images", "A photo of a {}", invert=False),
    Variant("lab_inverted", "Lab prompt, inverted images", "A photo of a {}", invert=True),
    Variant(
        "clothing",
        "Clothing prompt, raw images",
        "a low-resolution grayscale photo of a {}, a type of clothing or footwear",
        invert=False,
    ),
    Variant(
        "clothing_inverted",
        "Clothing prompt, inverted images",
        "a low-resolution grayscale photo of a {}, a type of clothing or footwear",
        invert=True,
    ),
)


def prompts(template: str) -> list[str]:
    return [template.format(name) for name in CLASS_NAMES]


def to_rgb(x: np.ndarray, invert: bool) -> np.ndarray:
    """uint8 (n, 28, 28) -> uint8 (n, 28, 28, 3), optionally inverted (dark garment on white)."""
    x = 255 - x if invert else x
    return np.repeat(x[..., None], 3, axis=-1).astype(np.uint8)


def load_model():  # pragma: no cover - needs the optional dependencies and a download
    import torch
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL_ID).eval().to(device)
    return model, CLIPProcessor.from_pretrained(MODEL_ID)


def zero_shot_probs(
    images: np.ndarray, texts: list[str], model, processor, batch_size: int = 256
) -> np.ndarray:  # pragma: no cover - exercised by the clip stage, not unit tests
    """Softmax over CLIP's image-text similarity logits, one row per image."""
    import torch
    from PIL import Image

    with torch.no_grad():
        dev = model.device
        t_in = processor(text=texts, return_tensors="pt", padding=True).to(dev)
        text = _features(model.get_text_features(**t_in))
        text = text / text.norm(dim=-1, keepdim=True)
        out = []
        for i in range(0, len(images), batch_size):
            pil = [Image.fromarray(im) for im in images[i : i + batch_size]]
            px = processor(images=pil, return_tensors="pt").to(dev)
            img = _features(model.get_image_features(**px))
            img = img / img.norm(dim=-1, keepdim=True)
            logits = model.logit_scale.exp() * img @ text.T
            out.append(logits.softmax(dim=-1).cpu().numpy())
    return np.concatenate(out)


def _features(out):  # pragma: no cover
    """transformers >= 5 returns a model-output object; older versions a tensor."""
    return getattr(out, "pooler_output", out) if not hasattr(out, "norm") else out
