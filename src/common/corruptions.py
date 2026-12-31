from __future__ import annotations

import hashlib
from typing import Callable, Dict, Protocol, Tuple

import numpy as np

# Corruption functions and their severities are registered here.
# The corruption functions are pure functions that take an image, a severity parameter, and a random number generator, and return a corrupted image.
# The severity parameter is a float that controls the strength of the corruption, and the random number generator is used to make the corruption deterministic.
class CorruptionFn(Protocol):

    def __call__(self, img: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray: ...


# The registry is the single source of truth: a corruption exists iff it has
# registered here, which keeps the severity table and the dispatch from ever
# drifting apart. Registration order fixes iteration order of CORRUPTIONS.
_REGISTRY: Dict[str, CorruptionFn] = {}
_SEVERITIES: Dict[str, Tuple[float, ...]] = {}

# Decorator for registering a corruption.
# The decorator takes the name of the corruption and the 5 severity levels, and returns a decorator that registers the function in the registry.
def corruption(
    name: str, severities: Tuple[float, float, float, float, float]
) -> Callable[[CorruptionFn], CorruptionFn]:
    if name in _REGISTRY:
        raise ValueError(f'corruption {name!r} is already registered')
    if len(severities) != 5:
        raise ValueError(f'{name!r} needs 5 severity levels, got {len(severities)}')

    def register(fn: CorruptionFn) -> CorruptionFn:
        _REGISTRY[name] = fn
        _SEVERITIES[name] = tuple(severities)
        return fn

    return register


class CORRUPTION:
    GAUSSIAN_NOISE = 'gaussian_noise'
    GAUSSIAN_BLUR = 'gaussian_blur'
    SALT_PEPPER = 'salt_pepper'
    CONTRAST = 'contrast'
    PIXEL_PERTURB = 'pixel_perturb'


# Corruptions are divided into two groups: those that are seen during training
# and those that are unseen. This is used to evaluate generalization to unseen
# corruptions. The seen corruptions are gaussian_noise and gaussian_blur, while
# the unseen corruptions are salt_pepper, contrast, and pixel_perturb.
SEEN = (CORRUPTION.GAUSSIAN_NOISE, CORRUPTION.GAUSSIAN_BLUR)
UNSEEN = (CORRUPTION.SALT_PEPPER, CORRUPTION.CONTRAST, CORRUPTION.PIXEL_PERTURB)


# The seed is used to make the corruption deterministic. The seed is combined
# with the corruption name, severity, and index to produce a unique seed for
# each image. This ensures that the same image is corrupted in the same way
# across different runs and different machines. The index is the image's
# position in its split, so that every model and every machine scores the
# identical corrupted test set.
def _seed(seed: int, name: str, severity: int, index: int) -> int:
    key = f'{seed}|{name}|{severity}|{index}'.encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'big')


def _gaussian_kernel1d(sigma: float) -> np.ndarray:
    radius = max(1, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return (k / k.sum()).astype(np.float32)


def _pixel_mask(img: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    # One draw per spatial position, so a hit replaces a whole pixel across
    # channels rather than a single channel of it.
    return rng.random(img.shape[:2]) < p


@corruption(CORRUPTION.GAUSSIAN_NOISE, (0.04, 0.08, 0.13, 0.19, 0.26))  # sigma
def _gaussian_noise(img: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    return img + rng.normal(0.0, p, img.shape).astype(np.float32)


# Separable: a 2-D Gaussian is two 1-D convolutions, which at 28x28 is cheaper
# and exactly equivalent. 'reflect' padding avoids the dark border that zero
# padding puts on every corrupted image.
@corruption(CORRUPTION.GAUSSIAN_BLUR, (0.45, 0.60, 0.75, 0.95, 1.20))  # sigma, px
def _blur(img: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    k = _gaussian_kernel1d(p)
    radius = len(k) // 2
    out = img
    for axis in (0, 1):
        pad = [(0, 0)] * img.ndim
        pad[axis] = (radius, radius)
        padded = np.pad(out, pad, mode='reflect')
        out = np.apply_along_axis(
            lambda m: np.convolve(m, k, mode='valid'), axis, padded
        )
    return out.astype(np.float32)


@corruption(CORRUPTION.SALT_PEPPER, (0.01, 0.02, 0.04, 0.07, 0.11))  # fraction of pixels
def _salt_pepper(img: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    mask = _pixel_mask(img, p, rng)
    img[mask] = rng.integers(0, 2, (int(mask.sum()), img.shape[2])).astype(np.float32)
    return img


@corruption(CORRUPTION.CONTRAST, (0.80, 0.65, 0.50, 0.35, 0.22))  # multiplier (falls)
def _contrast(img: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    # Scale deviations about the per-channel mean, which drops contrast while
    # leaving mean intensity alone.
    mean = img.mean(axis=(0, 1), keepdims=True)
    return mean + (img - mean) * p


@corruption(CORRUPTION.PIXEL_PERTURB, (0.02, 0.04, 0.07, 0.11, 0.16))  # fraction of pixels
def _pixel_perturb(img: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    mask = _pixel_mask(img, p, rng)
    img[mask] = rng.random((int(mask.sum()), img.shape[2])).astype(np.float32)
    return img


# Read-only views of the registry, for callers that enumerate corruptions.
SEVERITIES: Dict[str, Tuple[float, ...]] = dict(_SEVERITIES)
CORRUPTIONS = tuple(_SEVERITIES)
# The functions themselves, for callers that need a severity this registry does
# not define -- comparing against another benchmark's constants, say. Callers
# take on what corrupt() does for them: copy the image (several corruptions
# write in place), seed the generator, and clip to [0, 1] afterwards.
FUNCTIONS: Dict[str, CorruptionFn] = dict(_REGISTRY)


def generator(name: str, severity: int, seed: int = 0, index: int = 0) -> np.random.Generator:
    """The generator corrupt() would use, so a caller running FUNCTIONS directly
    can reproduce its exact noise realisation."""
    return np.random.default_rng(_seed(seed, name, severity, index))


def corrupt(
    image: np.ndarray,
    name: str,
    severity: int,
    seed: int = 0,
    index: int = 0,
) -> np.ndarray:
    # Validate inputs and prepare for corruption.
    if name not in _REGISTRY:
        raise ValueError(f'unknown corruption {name!r}; expected one of {CORRUPTIONS}')
    if severity == 0:
        return image.astype(np.float32, copy=True)
    if not 1 <= severity <= 5:
        raise ValueError(f'severity must be 0-5, got {severity}')

    img = image.astype(np.float32, copy=True)
    p = _SEVERITIES[name][severity - 1]
    rng = np.random.default_rng(_seed(seed, name, severity, index))

    img = _REGISTRY[name](img, p, rng)

    # Clip last: noise and contrast can both leave [0, 1].
    return np.clip(img, 0.0, 1.0).astype(np.float32)
