from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common.corruptions import CORRUPTIONS, FUNCTIONS, SEVERITIES, generator
from common.imagenet_c_severities import (
    IMAGENET_C_SEVERITIES,
    NO_EQUIVALENT,
    PIXEL_FRACTION_PARAMS,
    UNITS,
)

N_SEVERITIES = 5


def load_test_image(dataset: str, root: Path, index: int) -> np.ndarray:
    src = root / f'{dataset}.npz'
    if not src.exists():
        have = sorted(q.stem for q in root.glob('*.npz'))
        # INFO carries the real class name; deriving it from the flag gets
        # OCTMNIST wrong.
        from medmnist import INFO
        cls = INFO.get(dataset, {}).get('python_class')
        hint = (
            f"  python -c \"import medmnist; medmnist.{cls}("
            f"split='train', root='{root}', download=True)\""
            if cls else f'  unknown dataset {dataset!r}; see medmnist.INFO'
        )
        raise SystemExit(
            f'{src} not found. Downloaded datasets: {have or "none"}.\n'
            f'Fetch it on fep (compute nodes have no internet) with:\n{hint}'
        )

    raw = np.load(src)['test_images'][index].astype(np.float32) / 255.0
    return raw[:, :, None] if raw.ndim == 2 else raw


def apply(image: np.ndarray, name: str, p: float, rng: np.random.Generator) -> np.ndarray:
    # What corrupt() does around the registry function, but with the severity
    # passed in: copy (some corruptions write in place), then clip.
    out = FUNCTIONS[name](image.astype(np.float32, copy=True), p, rng)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='breastmnist')
    ap.add_argument('--root', type=Path, default=Path('data/medmnist'))
    ap.add_argument('--image', type=int, default=0, help='test-split index')
    ap.add_argument('--seed', type=int, default=0)
    # results/ is the committed layer; images/ is gitignored.
    ap.add_argument('--out', type=Path,
                    default=Path('results/severity_comparison.png'))
    args = ap.parse_args()

    raw = load_test_image(args.dataset, args.root, args.image)
    channels = raw.shape[2]
    cmap = 'gray' if channels == 1 else None

    import matplotlib
    matplotlib.use('Agg')          # no display on a compute node
    import matplotlib.pyplot as plt

    # Two rows per corruption, plus the clean column.
    rows, cols = 2 * len(CORRUPTIONS), N_SEVERITIES + 1
    heights = [0.32 if IMAGENET_C_SEVERITIES.get(CORRUPTIONS[r // 2]) is None
               and r % 2 == 0 else 1.0 for r in range(rows)]
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, sum(heights) * 1.55),
                             gridspec_kw={'height_ratios': heights})

    notes, headers = [], []
    for c, name in enumerate(CORRUPTIONS):
        published = IMAGENET_C_SEVERITIES.get(name)
        ladders = (
            ('ImageNet-C', published),
            ('ours', SEVERITIES[name]),
        )
        for sub, (label, ladder) in enumerate(ladders):
            r = 2 * c + sub
            for s in range(cols):
                ax = axes[r, s]
                ax.set_xticks([])
                ax.set_yticks([])

                if s == 0:
                    ax.set_ylabel(f'{name}\n{label}' if sub == 0 else label,
                                  fontsize=7, rotation=0, ha='right', va='center')

                if r == 0:
                    headers.append((s, ax))

                if ladder is None:
                    # Say why, rather than substitute a near-neighbour. The
                    # clean cell is dropped too: the paired row repeats it.
                    ax.set_axis_off()
                    if s == 1:
                        notes.append((r, f'{name}: {NO_EQUIVALENT[name]}'))
                    continue

                if s == 0:
                    ax.imshow(raw.squeeze(), cmap=cmap, vmin=0, vmax=1)
                    continue

                p = ladder[s - 1]
                # Keyed on corruption and severity, never on the ladder, so
                # both rows of a pair draw the same noise.
                rng = generator(name, s, seed=args.seed, index=args.image)
                ax.imshow(apply(raw, name, p, rng).squeeze(), cmap=cmap, vmin=0, vmax=1)
                # Above the cell, not below: the value heads the image the way
                # s1..s5 heads the column. Per row, since each ladder has its
                # own unit and the two rows of a pair differ by design.
                ax.set_title(f'{UNITS[name]}={p:g}', fontsize=6.5, pad=2,
                             color='0.25')

    caveat = ''
    if channels > 1 and any(IMAGENET_C_SEVERITIES.get(n) for n in PIXEL_FRACTION_PARAMS):
        affected = ', '.join(PIXEL_FRACTION_PARAMS)
        caveat = (
            f'\nCaveat ({affected}): ImageNet-C counts the fraction over array elements, this project over whole pixels. '
            f'On {channels} channels the published row disturbs ~{channels}x more elements, each less severely.'
        )

    fig.suptitle(
        f'{args.dataset} (test #{args.image}, {raw.shape[0]}x{raw.shape[1]}): '
        f'published ImageNet-C severities vs this project\'s' + caveat,
        fontsize=9.5, y=0.998,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    # Column index above the per-cell value, in figure coordinates: set_title
    # is one slot per axes and the value already holds it.
    for s_idx, ax in headers:
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, box.y1 + 0.012,
                 'clean' if s_idx == 0 else f's{s_idx}',
                 fontsize=9, ha='center', va='bottom')

    # After layout: a note spans the severity columns, so it is placed in
    # figure coordinates rather than clipped inside one cell.
    for r, text in notes:
        first = axes[r, 1].get_position()
        last = axes[r, cols - 1].get_position()
        fig.text((first.x0 + last.x1) / 2, (first.y0 + first.y1) / 2, text,
                 fontsize=8.5, style='italic', color='0.35',
                 ha='center', va='center')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches='tight')
    print('wrote', args.out)


if __name__ == '__main__':
    main()
