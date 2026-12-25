"""Models that turn a photo (or a sentence) into a vector. Similar photos get similar vectors.

    encoder = Encoder("dinov2-base")
    vectors = encoder.encode_images([image, ...])      # one row per photo, length 1
    vectors = Encoder("siglip").encode_text(["bronze cat statue"])   # clip, siglip and siglip2
"""
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoTokenizer

IMAGENET = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
OPENAI = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
MODELS = {
    "resnet50": ("microsoft/resnet-50", "resnet50", IMAGENET),
    "dinov2-small": ("facebook/dinov2-small", "dinov2-small", IMAGENET),
    "dinov2-base": ("facebook/dinov2-base", "dinov2-base", IMAGENET),
    "dinov3-base": ("timm/vit_base_patch16_dinov3.lvd1689m", "dinov3-base", IMAGENET),
    "clip": ("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", "clip-vit-b-32", OPENAI),
    "siglip": ("google/siglip-base-patch16-224", "siglip-base", ((0.5,) * 3, (0.5,) * 3)),
    "siglip2": ("google/siglip2-base-patch16-224", "siglip2-base", ((0.5,) * 3, (0.5,) * 3)),
}
SIZE = {"dinov3-base": 256}
MAX_TOKENS = 64
GRAY = (128, 128, 128)


def normalize(vectors):
    return torch.nn.functional.normalize(vectors.float(), dim=-1).cpu().numpy()


class Encoder:
    def __init__(self, name):
        hub_id, folder, colors = MODELS[name]
        local = Path(os.environ.get("MODELS_DIR", "models")) / folder
        self.name = name
        self.mean, self.std = np.array(colors, np.float32)
        self.source = local if local.exists() else hub_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.size = SIZE.get(name, 224)
        self.model = self.load().eval().to(self.device)
        self.tokenizer = None

    def load(self):
        if self.name != "dinov3-base":
            return AutoModel.from_pretrained(self.source)
        import timm
        where = "local-dir" if isinstance(self.source, Path) else "hf-hub"
        return timm.create_model(f"{where}:{self.source}", pretrained=True)

    def prepare(self, image):
        """Pad to a square, so that no part of the object is cut off."""
        image = ImageOps.pad(image.convert("RGB"), (self.size, self.size), Image.Resampling.BICUBIC, color=GRAY)
        pixels = (np.asarray(image, np.float32) / 255 - self.mean) / self.std
        return pixels.transpose(2, 0, 1)

    def encode_prepared(self, pixels):
        pixels = torch.from_numpy(np.stack(pixels)).to(self.device)
        with torch.inference_mode():
            if self.name in ("clip", "siglip", "siglip2"):
                return normalize(as_tensor(self.model.get_image_features(pixel_values=pixels)))
            if self.name == "dinov3-base":
                return normalize(self.model.forward_features(pixels)[:, 0])
            return normalize(self.model(pixels).pooler_output.flatten(1))

    def encode_images(self, images):
        return self.encode_prepared([self.prepare(image) for image in images])

    def encode_text(self, texts):
        self.tokenizer = self.tokenizer or AutoTokenizer.from_pretrained(self.source)
        texts = [text.lower() for text in texts]
        padding = "max_length" if self.name.startswith("siglip") else True
        tokens = self.tokenizer(texts, padding=padding, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
        tokens = tokens.to(self.device)
        with torch.inference_mode():
            return normalize(as_tensor(self.model.get_text_features(**tokens)))


def as_tensor(output):
    """Newer versions of transformers return an object instead of the vectors."""
    return output if isinstance(output, torch.Tensor) else output.pooler_output
