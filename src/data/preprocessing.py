"""Image preprocessing for printed formula images."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageOps
import torch


def preprocess_image(image: Image.Image, image_height: int = 64) -> torch.Tensor:
    """Crop near-white margins and resize to a grayscale ``[1, H, W]`` tensor."""
    if image_height < 1:
        raise ValueError("image_height must be positive")

    grayscale = ImageOps.grayscale(image)
    background = Image.new("L", grayscale.size, 255)
    difference = ImageChops.difference(grayscale, background)
    # Ignore faint scan noise while retaining antialiased glyph edges.
    difference = difference.point(lambda value: 255 if value > 8 else 0)
    bounds = difference.getbbox()
    if bounds is not None:
        grayscale = grayscale.crop(bounds)

    width = max(1, round(grayscale.width * image_height / grayscale.height))
    resized = grayscale.resize(
        (width, image_height),
        resample=Image.Resampling.LANCZOS,
    )
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).unsqueeze(0)


def load_preprocessed_image(image_path: Path, image_height: int = 64) -> torch.Tensor:
    with Image.open(image_path) as image:
        return preprocess_image(image, image_height=image_height)
