from __future__ import annotations

from typing import Dict, Optional, Tuple

# ImageNet-C's published severities, verbatim from Hendrycks & Dietterich's
# make_imagenet_c.py. Comparison only -- common.corruptions owns the severities
# this project runs. None marks a corruption ImageNet-C does not define, so the
# figure can leave that row empty rather than substitute a near-neighbour.
IMAGENET_C_SEVERITIES: Dict[str, Optional[Tuple[float, ...]]] = {
    'gaussian_noise': (0.08, 0.12, 0.18, 0.26, 0.38),
    'gaussian_blur': None,
    'salt_pepper': (0.03, 0.06, 0.09, 0.17, 0.27),   # their impulse_noise
    'contrast': (0.4, 0.3, 0.2, 0.1, 0.05),
    'pixel_perturb': None,
}

NO_EQUIVALENT: Dict[str, str] = {
    'gaussian_blur': 'no plain Gaussian blur in ImageNet-C\n'
                     '(defocus / glass / motion / zoom only)',
    'pixel_perturb': "no ImageNet-C equivalent\n(this project's own design)",
}

# ImageNet-C passes `amount` to skimage random_noise(mode='s&p'), a fraction of
# array ELEMENTS; salt_pepper here is a fraction of spatial POSITIONS, replacing
# a whole pixel across channels. Equal on 1 channel, ~3x apart on 3.
PIXEL_FRACTION_PARAMS = ('salt_pepper',)

UNITS: Dict[str, str] = {
    'gaussian_noise': 'sigma',
    'gaussian_blur': 'sigma px',
    'salt_pepper': 'fraction',
    'contrast': 'multiplier',
    'pixel_perturb': 'fraction',
}
