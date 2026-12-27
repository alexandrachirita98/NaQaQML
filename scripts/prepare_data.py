from __future__ import annotations

import argparse
import json
from pathlib import Path
from enum import Enum

import numpy as np
from medmnist import INFO

from common.corruptions import CORRUPTIONS, SEVERITIES, corrupt
from common.datasets import channel_stats
from common.subsample import stratified_subset


def load_split(flag: str, split: str, root: Path):
    npz = np.load(root / f'{flag}.npz')
    return npz[f'{split}_images'], npz[f'{split}_labels']

class DATASETS(Enum):
    DERMAMNIST = 'dermamnist'      # RGB, 7-class, imbalanced -- primary
    BREASTMNIST = 'breastmnist'    # grayscale, binary -- small-data regime, go/no-go gate
    RETINAMNIST = 'retinamnist'    # RGB, 5-grade ordinal -- see note in docs/dataset-preparation.md

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=[d.value for d in DATASETS])
    ap.add_argument('--fractions', nargs='+', type=float, default=[0.10, 0.25, 0.50, 1.00])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--out', type=Path, default=Path('data'))
    args = ap.parse_args()

    raw = args.out / 'medmnist'
    processed = args.out / 'processed'
    (processed / 'subsets').mkdir(parents=True, exist_ok=True)

    stats = {}
    for flag in args.datasets:
        info = INFO[flag]
        n_classes = len(info['label'])

        # Compute normalization stats on the TRAIN split, and save them to a JSON file.
        tr_x, tr_y = load_split(flag, 'train', raw)
        assert len(tr_x) == info['n_samples']['train'], 'split size mismatch'
        mean, std = channel_stats(tr_x)
        stats[flag] = {'mean': mean.tolist(), 'std': std.tolist(),
                       'n_classes': n_classes,
                       'n_channels': info['n_channels']}
        print(f'{flag}: mean={mean.round(4).tolist()} std={std.round(4).tolist()}')

        # Frozen stratified subsets of the TRAIN split, for each fraction and seed. Save them to JSON files.
        for frac in args.fractions:
            for seed in args.seeds:
                idx = stratified_subset(tr_y, frac, seed)
                name = f'{flag}_frac{int(frac * 100):03d}_seed{seed}.json'
                (processed / 'subsets' / name).write_text(json.dumps(idx.tolist()))
            print(f'  frac={frac:.2f} n={len(idx)}')

        # Corrupted versions of the TEST split, for each corruption and severity. Save them to NPZ files.
        te_x, te_y = load_split(flag, 'test', raw)
        out_dir = args.out / 'corrupted' / flag
        out_dir.mkdir(parents=True, exist_ok=True)
        for cname in CORRUPTIONS:
            for sev in range(1, len(SEVERITIES[cname]) + 1):
                dst = out_dir / f'{cname}_s{sev}.npz'
                if dst.exists():
                    continue
                out = np.empty((len(te_x), *te_x.shape[1:]), dtype=np.uint8)
                for i in range(len(te_x)):
                    img = te_x[i].astype(np.float32) / 255.0
                    if img.ndim == 2:
                        img = img[:, :, None]
                    bad = corrupt(img, cname, sev, seed=0, index=i)
                    out[i] = np.round(bad * 255).astype(np.uint8).reshape(te_x.shape[1:])
                np.savez_compressed(dst, images=out, labels=te_y)
            print(f'  corrupted {cname} x5')

    (processed / 'norm_stats.json').write_text(json.dumps(stats, indent=2))
    print('wrote', processed / 'norm_stats.json')


if __name__ == '__main__':
    main()
