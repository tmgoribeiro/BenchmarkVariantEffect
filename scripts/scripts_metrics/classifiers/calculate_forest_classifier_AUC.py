'''
Random forest on the embeddings of one model, with stratified k-fold or leave-one-chromosome-out
cross-validation (--cv).
'''
import argparse

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss

from bend.utils.metrics_utils import (add_single_model_args, add_cv_args, single_model_paths, load_pairs,
                                      load_annotation, chromosomes, build_features, impute_fold, cv_splits, fold_row, print_fold,
                                      summarize, plus_minus, print_summary, results_dir, save_results, cv_fields,
                                      cv_run_name, summary_fields)


def cross_validate(X, y, chrom, args):
    '''AUROC, AUPRC and validation loss of each fold (each chromosome with --cv chrom).'''
    rows = []
    for fold, tr, te in cv_splits(y, chrom, args):
        clf = RandomForestClassifier(n_estimators=args.n_estimators, max_depth=args.max_depth,
                                     random_state=args.seed, n_jobs=-1)
        X_tr, X_te = impute_fold(X, tr, te)  # missing values (CADD), filled from train only
        clf.fit(X_tr, y[tr])
        probs = clf.predict_proba(X_te)[:, 1]

        rows.append({**fold_row(fold, y[te], probs), 'val_loss': log_loss(y[te], probs, labels=[0, 1])})
        print_fold(rows[-1], f" | val loss = {rows[-1]['val_loss']:.4f}")
    return rows


def main():

    parser = argparse.ArgumentParser('Cross-validated random forest on the variant embeddings of one model')
    add_single_model_args(parser, default_features=['diff'])
    add_cv_args(parser)
    parser.add_argument('--n_estimators', type=int, default=500)
    parser.add_argument('--max_depth', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    emb_path, labels_path = single_model_paths(parser, args)

    idx, ref, alt = load_pairs(emb_path)
    annotation = load_annotation(labels_path, idx)
    y, chrom = annotation['label'].to_numpy(), chromosomes(annotation)
    print(f'Embeddings: {emb_path}')
    print(f'Labels:     {labels_path}')
    print(f'{len(y)} variants ({y.sum()} positive) | embedding size {ref.shape[1]}')

    summary, all_rows, log_fields = {}, [], []
    for feature in args.features:
        X = build_features(ref, alt, feature)
        print(f'\n=== features: {feature} | X: {X.shape}')
        rows = cross_validate(X, y, chrom, args)

        s = summarize(rows, args.cv)
        summary[feature] = {'AUC': plus_minus(s, 'AUC'), 'AUPRC': plus_minus(s, 'AUPRC')}
        print(f"AUC: {summary[feature]['AUC']} | AUPRC: {summary[feature]['AUPRC']} (cv {args.cv})")
        all_rows += [{'features': feature, **r} for r in rows]
        log_fields.append({'out_file': args.out_file, 'pooling': args.pooling, 'features': feature,
                           'embeddings': emb_path, **cv_fields(args), **summary_fields(rows, y, args.cv),
                           'n_estimators': args.n_estimators, 'max_depth': args.max_depth, 'seed': args.seed})

    print_summary(f'Random forest | {args.model} | {args.dataset} | {args.out_file} | {args.pooling} | cv {args.cv}'
                  f' (AUPRC of a random classifier: {y.mean():.4f})', summary)
    save_results(results_dir(__file__, args.model, args.dataset), cv_run_name(f'{args.out_file}_{args.pooling}', args),
                 pd.DataFrame(all_rows), log_fields)


if __name__ == '__main__':
    main()
