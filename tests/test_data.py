from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from common.corruptions import CORRUPTIONS, SEEN, UNSEEN, corrupt
from common.datasets import MedMNISTArray, channel_stats, class_weights
from common.subsample import FRACTIONS, stratified_subset


@pytest.fixture
def image():
    return np.random.default_rng(0).random((28, 28, 3)).astype(np.float32)


@pytest.mark.parametrize('name', CORRUPTIONS)
def test_corruption_is_deterministic(image, name):
    a = corrupt(image, name, 3, seed=42, index=7)
    b = corrupt(image, name, 3, seed=42, index=7)
    assert np.array_equal(a, b)


@pytest.mark.parametrize('name', CORRUPTIONS)
def test_severity_is_monotone(image, name):
    d = [np.linalg.norm(corrupt(image, name, s, seed=1) - image) for s in range(1, 6)]
    assert all(d[i] < d[i + 1] for i in range(4)), d


@pytest.mark.parametrize('name', CORRUPTIONS)
def test_output_stays_in_range_and_keeps_shape(image, name):
    out = corrupt(image, name, 5, seed=1)
    assert out.shape == image.shape and out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_severity_zero_is_the_identity(image):
    assert np.array_equal(corrupt(image, 'gaussian_noise', 0), image)


def test_grayscale_is_supported(image):
    assert corrupt(image[:, :, :1], 'gaussian_blur', 3, seed=1).shape == (28, 28, 1)


def test_seen_and_unseen_partition_the_corruptions():
    assert set(SEEN) | set(UNSEEN) == set(CORRUPTIONS)
    assert not set(SEEN) & set(UNSEEN)


def test_unknown_corruption_is_rejected(image):
    with pytest.raises(ValueError):
        corrupt(image, 'jpeg', 1)


# --- subsampling ---

@pytest.fixture
def labels():
    p = np.array([0.033, 0.051, 0.11, 0.012, 0.111, 0.67, 0.014])
    return np.random.default_rng(0).choice(7, size=7007, p=p / p.sum())


def test_subsets_are_nested(labels):
    sets = [set(stratified_subset(labels, f, 0).tolist()) for f in FRACTIONS]
    assert all(sets[i] < sets[i + 1] for i in range(len(sets) - 1))


def test_every_class_survives_the_smallest_fraction(labels):
    idx = stratified_subset(labels, 0.10, 0)
    assert (np.bincount(labels[idx], minlength=7) > 0).all()


def test_subset_is_a_function_of_the_seed(labels):
    assert np.array_equal(stratified_subset(labels, 0.1, 0),
                          stratified_subset(labels, 0.1, 0))
    assert not np.array_equal(stratified_subset(labels, 0.1, 0),
                              stratified_subset(labels, 0.1, 1))


def test_full_fraction_keeps_everything(labels):
    assert len(stratified_subset(labels, 1.0, 0)) == len(labels)

# --- MedMNISTArray dataset ---

@pytest.fixture
def arrays():
    rng = np.random.default_rng(0)
    return (rng.integers(0, 256, (64, 28, 28, 3), dtype=np.uint8),
            rng.integers(0, 7, 64))


def test_batch_shape_and_dtype(arrays):
    images, labels = arrays
    ds = MedMNISTArray(images, labels, *channel_stats(images))
    x, y = ds[0]
    assert x.shape == (3, 28, 28) and x.dtype == torch.float32
    assert isinstance(y, int) and 0 <= y < 7


def test_paired_mode_adds_a_view_without_disturbing_the_clean_one(arrays):
    images, labels = arrays
    stats = channel_stats(images)
    plain = MedMNISTArray(images, labels, *stats)
    paired = MedMNISTArray(images, labels, *stats, paired=True)
    clean, bad, _ = paired[0]
    assert torch.equal(clean, plain[0][0])      # clean view untouched
    assert not torch.equal(clean, bad)          # corrupted view differs


def test_class_weights_are_uniform_on_a_balanced_split():
    w = class_weights(np.arange(70) % 7, 7)
    assert torch.allclose(w, torch.ones(7), atol=1e-6)


# --- prepared artefacts on disk ---
#
# The tests above check stratified_subset() against synthetic labels. This one
# checks what scripts/prepare_data.py actually wrote, which is a different
# failure: a wrong filename format, a fraction/seed mismatch, or a stale file
# left over from an earlier run would all pass the in-memory tests.

SUBSETS = Path('data/processed/subsets')


@pytest.mark.parametrize('dataset', ['dermamnist', 'breastmnist', 'retinamnist'])
def test_written_subsets_are_nested(dataset):
    paths = [SUBSETS / f'{dataset}_frac{int(f * 100):03d}_seed0.json' for f in FRACTIONS]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        pytest.skip(f'prepare_data.py has not run: missing {missing}')

    sets = [set(json.loads(p.read_text())) for p in paths]
    for small, big, frac in zip(sets, sets[1:], FRACTIONS[1:]):
        assert small < big, f'{dataset}: subsets not nested at frac={frac}'
