'''
Rebuild cosine_distance/cosine_distance_<run>.csv from variant/embeddings_<run>_variant.pkl and the bed file,
for a run of predict_variant_effects_pooling_strategies.py that died before writing its csv files.

The distance of the cosine_distance score is the cosine distance between the two embeddings saved in variant/
(see the d_pos[embedding_idx] line of that script), so nothing has to be computed with the model again. The
other columns are the bed columns, with start and end holding the window the model was given.

Only rebuilds cosine_distance. avg_n{n} can be rebuilt the same way from the n{n}/ pickles, but ccs_n{n} cannot:
it sums the per-position distances over the window, and those are not saved.

    python rebuild_cosine_csv.py <bed> <model> <dataset> <run> [--extra_context 1024] [--check]
'''
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CAUSAL_MODELS = {'hyenadna'}


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('bed')
    p.add_argument('model')
    p.add_argument('dataset')
    p.add_argument('run', help='run name, e.g. tgc2048_ag')
    p.add_argument('--extra_context', type=int, default=1024)
    p.add_argument('--results', default='results/pooling_strategies')
    p.add_argument('--out', default=None, help='where to write the csv (default: next to the embeddings)')
    p.add_argument('--check', action='store_true', help='only say whether the pickle is complete')
    args = p.parse_args()

    folder = Path(args.results) / args.model / args.dataset
    pkl = folder / 'variant' / f'embeddings_{args.run}_variant.pkl'
    bed = pd.read_csv(args.bed, sep='\t')

    index, ref, alt = [], [], []
    with open(pkl, 'rb') as f:
        while True:
            try:
                i, r, a = pickle.load(f)
            except EOFError:
                break
            index.append(i); ref.append(r); alt.append(a)
    print(f'{pkl}: {len(index)} embeddings | {args.bed}: {len(bed)} variants')
    if len(index) != len(bed):
        print(f'INCOMPLETE: the run stopped after {len(index)} of {len(bed)} variants, the embeddings cannot be '
              f'used. Run the model again.', file=sys.stderr)
        return 1
    if len(set(index)) != len(index):
        print('INCOMPLETE: repeated indices in the pickle', file=sys.stderr)
        return 1
    if args.check:
        print('COMPLETE: every variant has its embedding, the csv can be rebuilt')
        return 0

    ref, alt = np.asarray(ref, np.float64), np.asarray(alt, np.float64)
    distance = 1 - (ref * alt).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(alt, axis=1))

    # the windows the script gave the model: the variant at `start`, extended by extra_context on each side
    # (only on the left for the causal models, whose variant is the last nucleotide of the window)
    causal = args.model in CAUSAL_MODELS
    table = bed.reindex(index)
    assert not table.isna().all(axis=1).any(), 'the pickle has indices that are not rows of the bed file'
    start = bed['start'].reindex(index).astype(np.int64)
    table['start'] = start - args.extra_context
    table['end'] = start + (1 if causal else args.extra_context)
    table['distance'] = distance

    out = Path(args.out) if args.out else folder / 'cosine_distance' / f'cosine_distance_{args.run}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out)
    print(f'{len(table)} rows -> {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
