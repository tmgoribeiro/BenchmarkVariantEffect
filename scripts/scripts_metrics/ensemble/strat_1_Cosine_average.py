'''
Ensemble 1: raw and z-scored mean of the distances of several models (no training).
'''
import argparse

import pandas as pd

from bend.utils.metrics_utils import (add_ensemble_args, add_cv_args, score_name, load_ensemble_scores, score_metrics,
                                      plus_minus, cv_fields, cv_run_name, print_summary, results_dir, save_results)


def main():

    parser = argparse.ArgumentParser('Ensemble: average of the distances of several models')
    add_ensemble_args(parser, default_models=['dnabert2', 'grover', 'hyenadna', 'ag'])
    parser.add_argument('--score', type=score_name, default='cosine_distance', help='Distance of each model: cosine_distance, avg_n{n}, ccs_n{n} or cls')
    add_cv_args(parser)  # stratified: overall metrics, +/- std over the folds; chrom: per-chromosome metrics (TraitGym)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    scores, y, chrom, out_files = load_ensemble_scores(parser, args)
    print(f'{len(y)} variants ({y.sum()} positive)')

    z_scores = (scores - scores.mean()) / scores.std(ddof=0)
    combined = {model: scores[model] for model in scores.columns}  # each model alone, for reference
    combined['raw mean'] = scores.mean(axis=1)
    combined['z-scored mean'] = z_scores.mean(axis=1)

    rows = [{'score_of': name, **score_metrics(y, s.to_numpy(), chrom, args)} for name, s in combined.items()]
    print_summary(f'Average of distances | {args.dataset} | {args.score} | cv {args.cv}'
                  f' (AUPRC of a random classifier: {y.mean():.4f})',
                  {r['score_of']: {'AUC': plus_minus(r, 'AUC'), 'AUPRC': plus_minus(r, 'AUPRC')} for r in rows})

    by_name = {r['score_of']: r for r in rows}
    log = {'out_files': '+'.join(out_files), 'score': args.score, 'n_variants': len(y), 'chance_AUPRC': f'{y.mean():.4f}',
           **{f'{metric}_{key}': plus_minus(by_name[name], metric, '+/-')
              for key, name in (('raw_mean', 'raw mean'), ('z_mean', 'z-scored mean')) for metric in ('AUC', 'AUPRC')},
           **cv_fields(args), 'seed': args.seed}
    save_results(results_dir(__file__, args.models, args.dataset), cv_run_name(args.score, args), pd.DataFrame(rows), [log])


if __name__ == '__main__':
    main()
