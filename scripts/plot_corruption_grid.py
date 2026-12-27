from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common.corruptions import CORRUPTIONS, corrupt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='dermamnist')
    ap.add_argument('--root', type=Path, default=Path('data/medmnist'))
    ap.add_argument('--image', type=int, default=0, help='test-split index')
    ap.add_argument('--out', type=Path, default=Path('corruption_grid.png'))
    args = ap.parse_args()

    src = args.root / f'{args.dataset}.npz'
    if not src.exists():
        have = sorted(q.stem for q in args.root.glob('*.npz'))
        # INFO carries the real class name; deriving it from the flag gets
        # OCTMNIST wrong.
        from medmnist import INFO
        cls = INFO.get(args.dataset, {}).get('python_class')
        hint = (
            f"  python -c \"import medmnist; medmnist.{cls}("
            f"split='train', root='{args.root}', download=True)\""
            if cls else f'  unknown dataset {args.dataset!r}; see medmnist.INFO'
        )
        raise SystemExit(
            f'{src} not found. Downloaded datasets: {have or "none"}.\n'
            f'Fetch it on fep (compute nodes have no internet) with:\n{hint}'
        )

    import matplotlib
    matplotlib.use('Agg')          # no display on a compute node
    import matplotlib.pyplot as plt

    npz = np.load(src)
    raw = npz['test_images'][args.image].astype(np.float32) / 255.0
    if raw.ndim == 2:
        raw = raw[:, :, None]
    cmap = 'gray' if raw.shape[2] == 1 else None

    rows, cols = len(CORRUPTIONS), 6          # clean + severities 1-5
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.4, rows * 1.5))
    for r, name in enumerate(CORRUPTIONS):
        for s in range(cols):
            ax = axes[r, s]
            img = corrupt(raw, name, s, seed=0, index=args.image)
            ax.imshow(img.squeeze(), cmap=cmap, vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title('clean' if s == 0 else f's{s}', fontsize=9)
            if s == 0:
                ax.set_ylabel(name, fontsize=7, rotation=0, ha='right', va='center')
    fig.suptitle(f'{args.dataset} test[{args.image}] - frozen severities', fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches='tight')
    print('wrote', args.out)


if __name__ == '__main__':
    main()
