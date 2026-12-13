"""Camera image pipeline: load -> RGB -> letterbox-resize -> normalise -> CHW.

Calibration bookkeeping
-----------------------
Every geometric change to the image changes where a LiDAR point lands. We use *letterboxing*
(uniform scale ``s`` + zero padding on the right/bottom, no crop), so original pixel (u,v) maps to
(s*u, s*v). The returned 3x3 matrix ``transform`` encodes this; the network-space projection matrix is
``transform @ lidar2img`` (see :func:`adapt_projection_matrix`). A crop would add a translation,
a horizontal flip a mirror -- both representable, but flips are NOT used because the LiDAR scene would
have to be mirrored consistently.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image_rgb(path: str | Path) -> np.ndarray:
    """-> (H,W,3) uint8 RGB. Raises FileNotFoundError / IOError on missing or corrupt files."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {path}")
    try:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"))
    except Exception as e:  # PIL raises many types
        raise IOError(f"corrupted image {path}: {e}") from e


def adapt_projection_matrix(lidar2img: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Return the 3x4 matrix that projects LiDAR points into the *transformed* image."""
    return np.asarray(transform, dtype=np.float64) @ np.asarray(lidar2img, dtype=np.float64)


class CameraPreprocessor:
    def __init__(self, out_hw=(192, 640), mean=IMAGENET_MEAN, std=IMAGENET_STD, photometric_aug: bool = False):
        self.out_hw = tuple(out_hw)
        self.mean = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(std, dtype=np.float32).reshape(3, 1, 1)
        self.photometric_aug = photometric_aug

    def __call__(self, img_rgb: np.ndarray, rng: np.random.Generator | None = None) -> dict:
        h, w = img_rgb.shape[:2]
        H, W = self.out_hw
        s = min(H / h, W / w)
        nh, nw = int(round(h * s)), int(round(w * s))
        resized = np.asarray(Image.fromarray(img_rgb).resize((nw, nh), Image.BILINEAR))
        if self.photometric_aug:
            resized = photometric_jitter(resized, rng or np.random.default_rng())
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        canvas[:nh, :nw] = resized
        x = canvas.astype(np.float32).transpose(2, 0, 1) / 255.0
        x = (x - self.mean) / self.std
        x[:, nh:, :] = 0.0   # padded area = 0 after normalisation (neutral for the network)
        x[:, :, nw:] = 0.0
        T = np.array([[nw / w, 0, 0], [0, nh / h, 0], [0, 0, 1]], dtype=np.float64)  # exact scales after rounding
        return dict(image=x, transform=T, valid_hw=(nh, nw), original_hw=(h, w))


def photometric_jitter(img: np.ndarray, rng: np.random.Generator, brightness=0.2, contrast=0.2) -> np.ndarray:
    """Colour-only augmentation: does not move pixels, so calibration stays valid."""
    b = 1 + rng.uniform(-brightness, brightness)
    c = 1 + rng.uniform(-contrast, contrast)
    f = img.astype(np.float32)
    f = (f - f.mean()) * c + f.mean()
    return np.clip(f * b, 0, 255).astype(np.uint8)


def denormalize(x: np.ndarray, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    """CHW normalised -> HWC uint8 (for visualisation)."""
    m = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
    s = np.array(std, dtype=np.float32).reshape(3, 1, 1)
    return np.clip((x * s + m) * 255, 0, 255).astype(np.uint8).transpose(1, 2, 0)
