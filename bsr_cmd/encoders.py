"""Frozen OpenAI CLIP encoding, with explicit handling of its token budget."""
from __future__ import annotations

import numpy as np

from .common import normalize


class ClipEncoder:
    def __init__(self, model="ViT-B/32", device="cpu", batch_size=64):
        import clip
        import torch
        from clip.simple_tokenizer import SimpleTokenizer

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.clip, self.torch = clip, torch
        self.model, self.preprocess = clip.load(model, device=device)
        self.model.eval()
        self.tokenizer = SimpleTokenizer()
        self.device, self.batch_size, self.name = device, batch_size, model
        self.context_length = int(self.model.context_length)
        self.dimension = int(self.model.text_projection.shape[1])

    def token_count(self, text):
        return len(self.tokenizer.encode(text)) + 2  # SOT + EOT, not a word budget.

    def texts(self, texts, truncate=False, progress_desc=None):
        from tqdm import tqdm

        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        encoded = []
        # Opt-in display keeps contribution1's per-attribute calls quiet.
        with self.torch.no_grad(), tqdm(
                total=len(texts), desc=progress_desc, unit="条",
                dynamic_ncols=True, disable=progress_desc is None) as progress:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start + self.batch_size]
                tokens = self.clip.tokenize(batch, context_length=self.context_length,
                                            truncate=truncate).to(self.device)
                encoded.append(self.model.encode_text(tokens).float().cpu().numpy())
                progress.update(len(batch))
        return normalize(np.concatenate(encoded))

    def images(self, images):
        if not images:
            return np.zeros((0, self.dimension), dtype=np.float32)
        encoded = []
        with self.torch.no_grad():
            for start in range(0, len(images), self.batch_size):
                batch = self.torch.stack([self.preprocess(image.convert("RGB"))
                                         for image in images[start:start + self.batch_size]])
                encoded.append(self.model.encode_image(batch.to(self.device)).float().cpu().numpy())
        return normalize(np.concatenate(encoded))
