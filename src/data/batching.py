"""Variable-width image padding and width-aware batch sampling."""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Sequence

import torch
from torch.utils.data import Sampler


def collate_formula_batch(
    examples: Sequence[dict[str, object]],
    pad_id: int,
    width_multiple: int = 1,
) -> dict[str, object]:
    if not examples:
        raise ValueError("Cannot collate an empty batch")

    images = [example["image"] for example in examples]
    tokens = [example["tokens"] for example in examples]
    if not all(isinstance(image, torch.Tensor) for image in images):
        raise TypeError("Each example image must be a torch.Tensor")
    if not all(isinstance(sequence, torch.Tensor) for sequence in tokens):
        raise TypeError("Each example token sequence must be a torch.Tensor")

    image_height = images[0].shape[1]
    if any(image.ndim != 3 or image.shape[0] != 1 or image.shape[1] != image_height
           for image in images):
        raise ValueError("Images must have matching heights and shape [1, H, W]")

    max_width = max(image.shape[2] for image in images)
    # Rounding up limits the number of distinct input shapes (each new shape costs a
    # kernel search on AMD GPUs). The extra columns are masked via image_widths.
    max_width = math.ceil(max_width / width_multiple) * width_multiple
    max_tokens = max(sequence.numel() for sequence in tokens)
    batch_images = images[0].new_full(
        (len(images), 1, image_height, max_width), 1.0
    )
    batch_tokens = torch.full(
        (len(tokens), max_tokens), pad_id, dtype=torch.long
    )
    for index, (image, sequence) in enumerate(zip(images, tokens)):
        batch_images[index, :, :, : image.shape[2]] = image
        batch_tokens[index, : sequence.numel()] = sequence

    return {
        "images": batch_images,
        "tokens": batch_tokens,
        "token_lengths": torch.tensor(
            [sequence.numel() for sequence in tokens], dtype=torch.long
        ),
        "image_widths": torch.tensor(
            [image.shape[2] for image in images], dtype=torch.long
        ),
        "image_ids": [str(example["image_id"]) for example in examples],
        "formulas": [str(example["formula"]) for example in examples],
    }


class WidthBucketBatchSampler(Sampler[list[int]]):
    """Group similarly sized images to reduce padding in each batch."""

    def __init__(
        self,
        widths: Sequence[int],
        batch_size: int,
        shuffle: bool = True,
        bucket_multiplier: int = 20,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        if batch_size < 1 or bucket_multiplier < 1:
            raise ValueError("batch_size and bucket_multiplier must be positive")
        if any(width < 1 for width in widths):
            raise ValueError("All widths must be positive")
        self.widths = list(widths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.bucket_size = batch_size * bucket_multiplier
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

    def __iter__(self) -> Iterator[list[int]]:
        indices = sorted(range(len(self.widths)), key=self.widths.__getitem__)
        buckets = [
            indices[start : start + self.bucket_size]
            for start in range(0, len(indices), self.bucket_size)
        ]
        batches: list[list[int]] = []
        for bucket in buckets:
            if self.shuffle:
                random.Random(self.seed + self.epoch).shuffle(bucket)
            batches.extend(
                bucket[start : start + self.batch_size]
                for start in range(0, len(bucket), self.batch_size)
                if not self.drop_last or len(bucket[start : start + self.batch_size]) == self.batch_size
            )
        if self.shuffle:
            random.Random(self.seed + self.epoch + 1).shuffle(batches)
        self.epoch += 1
        return iter(batches)

    def __len__(self) -> int:
        if self.drop_last:
            return sum(
                min(self.bucket_size, len(self.widths) - start) // self.batch_size
                for start in range(0, len(self.widths), self.bucket_size)
            )
        return math.ceil(len(self.widths) / self.batch_size)
