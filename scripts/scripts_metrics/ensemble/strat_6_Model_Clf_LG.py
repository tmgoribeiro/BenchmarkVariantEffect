'''
Ensemble 6: one MLP per model and a logistic regression on their out-of-fold logits (stacking).
'''
import argparse

import pandas as pd
from sklearn.linear_model import LogisticRegression

from bend.utils.metrics_utils import (add_ensemble_args, add_embedding_args, add_mlp_args, load_ensemble_embeddings,
                                      build_features, seed_everything, get_device, cv_splits, out_of_fold_logits,
                                      fold_row, print_fold, summarize, plus_minus, print_summary, results_dir,
                                      save_results, mlp_settings, cv_fields, cv_run_name, summary_fields)


def main():

    parser = argparse.ArgumentParser('Ensemble: one MLP per model, logistic regression on their logits')
    add_ensemble_args(parser, default_models=['dnabert2', 'grover', 'hyenadna', 'ag'])
    add_embedding_args(parser, default_features=['diff'])
    add_mlp_args(parser)
    parser.add_argument('--C', type=float, default=1.0, help='Inverse regularisation strength of the logistic regression')
    args = parser.parse_args()

    device = get_device()
    pairs, y, chrom, out_files = load_ensemble_embeddings(parser, args)
    splits = cv_splits(y, chrom, args)
    print(f'{len(y)} variants ({y.sum()} positive) | device: {device}')

    summary, all_rows, log_fields = {}, [], []
    for feature in args.features:
        seed_everything(args.seed)
        feats = {m: build_features(ref, alt, feature) for m, (ref, alt) in pairs.items()}
        print(f'\n=== features: {feature}')
        logits = out_of_fold_logits(feats, y, splits, args, device)

        print(f'\nStacker, weights in the order {list(feats)}')
        rows = []
        for fold, tr, te in splits:
            stacker = LogisticRegression(C=args.C).fit(logits[tr], y[tr])
            s = stacker.decision_function(logits[te])  # the stacker's logit
            rows.append({**fold_row(fold, y[te], s), **{f'weight_{m}': w for m, w in zip(feats, stacker.coef_[0])},
                         'bias': stacker.intercept_[0]})
            print_fold(rows[-1], f" | weights: {stacker.coef_[0].round(3)} | bias: {stacker.intercept_.round(3)}")

        s = summarize(rows, args.cv)
        summary[feature] = {'AUC': plus_minus(s, 'AUC'), 'AUPRC': plus_minus(s, 'AUPRC')}
        all_rows += [{'features': feature, **r} for r in rows]
        log_fields.append({'out_files': '+'.join(out_files), 'pooling': args.pooling, 'features': feature,
                           **cv_fields(args), **summary_fields(rows, y, args.cv), **mlp_settings(args),
                           'C': args.C, 'device': device})

    print_summary(f'Stacking of per-model MLPs | {args.dataset} | {"+".join(args.models)} | {args.pooling} | cv {args.cv}'
                  f' (AUPRC of a random classifier: {y.mean():.4f})', summary)
    save_results(results_dir(__file__, args.models, args.dataset), cv_run_name(args.pooling, args),
                 pd.DataFrame(all_rows), log_fields)


if __name__ == '__main__':
    main()
