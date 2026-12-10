'''
Ensemble 2: logistic regression on the distances of several models, with stratified k-fold or
leave-one-chromosome-out cross-validation (--cv).
'''
import argparse

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bend.utils.metrics_utils import (add_ensemble_args, add_cv_args, score_name, load_ensemble_scores, cv_splits,
                                      fold_row, print_fold, summarize, plus_minus, cv_fields, cv_run_name,
                                      results_dir, save_results, summary_fields)


def main():

    parser = argparse.ArgumentParser('Ensemble: logistic regression on the distances of several models')
    add_ensemble_args(parser, default_models=['dnabert2', 'grover', 'hyenadna', 'ag'])
    parser.add_argument('--score', type=score_name, default='cosine_distance', help='Distance of each model: cosine_distance, avg_n{n}, ccs_n{n} or cls')
    add_cv_args(parser)
    parser.add_argument('--C', type=float, default=1.0, help='Inverse regularisation strength of the logistic regression')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    scores, y, chrom, out_files = load_ensemble_scores(parser, args)
    X = scores.to_numpy()
    print(f'{len(y)} variants ({y.sum()} positive) | weights in the order {list(scores.columns)}\n')

    rows = []
    for fold, tr, te in cv_splits(y, chrom, args):
        stacker = make_pipeline(StandardScaler(), LogisticRegression(C=args.C)).fit(X[tr], y[tr])
        s = stacker.decision_function(X[te])  # the stacker's logit
        weights = dict(zip(scores.columns, stacker[-1].coef_[0]))
        rows.append({**fold_row(fold, y[te], s), **{f'weight_{m}': w for m, w in weights.items()},
                     'bias': stacker[-1].intercept_[0]})
        print_fold(rows[-1], f" | weights: {stacker[-1].coef_[0].round(3)} | bias: {stacker[-1].intercept_.round(3)}")

    summary = summarize(rows, args.cv)
    print(f'\n=== Logistic regression on distances | {args.dataset} | {args.score} | cv {args.cv}')
    print(f"AUC:   {plus_minus(summary, 'AUC')}")
    print(f"AUPRC: {plus_minus(summary, 'AUPRC')} (AUPRC of a random classifier: {y.mean():.4f})")

    log = {'out_files': '+'.join(out_files), 'score': args.score, **cv_fields(args), **summary_fields(rows, y, args.cv),
           'C': args.C, 'seed': args.seed}
    save_results(results_dir(__file__, args.models, args.dataset), cv_run_name(args.score, args), pd.DataFrame(rows), [log])


if __name__ == '__main__':
    main()
