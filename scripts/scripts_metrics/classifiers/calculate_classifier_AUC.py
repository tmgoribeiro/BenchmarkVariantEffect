'''
MLP (or linear classifier) on the embeddings of one model, with stratified k-fold or leave-one-chromosome-out
cross-validation (--cv).
'''
import argparse

import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from bend.utils.metrics_utils import (add_single_model_args, add_mlp_args, single_model_paths, load_pairs,
                                      load_annotation, chromosomes, build_features, impute_fold, seed_everything, get_device,
                                      to_tensor, train_mlp, predict_logits, bce, cv_splits, fold_row, print_fold,
                                      summarize, plus_minus, print_summary, results_dir, save_results, mlp_settings,
                                      cv_fields, cv_run_name, summary_fields)


def cross_validate(X, y, chrom, args, device):
    '''AUROC, AUPRC and validation loss of each fold (each chromosome with --cv chrom).'''
    rows = []
    for fold, tr, te in cv_splits(y, chrom, args):
        # missing values (CADD) and scaling fitted on train only (no leakage)
        X_tr, X_te = impute_fold(X, tr, te)
        scaler = StandardScaler().fit(X_tr)
        X_tr, X_te = to_tensor(scaler.transform(X_tr), device), to_tensor(scaler.transform(X_te), device)
        y_tr, y_te = to_tensor(y[tr], device), to_tensor(y[te], device)

        model = train_mlp(X_tr, y_tr, args, desc=f'Fold {fold}')
        logits = predict_logits(model, X_te)
        probs = torch.sigmoid(logits).cpu().numpy()

        rows.append({**fold_row(fold, y[te], probs), 'val_loss': bce(logits, y_te)})
        print_fold(rows[-1], f" | val loss = {rows[-1]['val_loss']:.4f}\n")
    return rows


def main():

    parser = argparse.ArgumentParser('Cross-validated MLP on the variant embeddings of one model')
    add_single_model_args(parser, default_features=['diff'])
    add_mlp_args(parser)
    args = parser.parse_args()

    emb_path, labels_path = single_model_paths(parser, args)
    device = get_device()

    idx, ref, alt = load_pairs(emb_path)
    annotation = load_annotation(labels_path, idx)
    y, chrom = annotation['label'].to_numpy(), chromosomes(annotation)
    print(f'Embeddings: {emb_path}')
    print(f'Labels:     {labels_path}')
    print(f'{len(y)} variants ({y.sum()} positive) | embedding size {ref.shape[1]} | device: {device}')

    summary, all_rows, log_fields = {}, [], []
    for feature in args.features:
        seed_everything(args.seed)
        X = build_features(ref, alt, feature)
        print(f'\n=== features: {feature} | X: {X.shape}')
        rows = cross_validate(X, y, chrom, args, device)

        s = summarize(rows, args.cv)
        summary[feature] = {'AUC': plus_minus(s, 'AUC'), 'AUPRC': plus_minus(s, 'AUPRC')}
        print(f"AUC: {summary[feature]['AUC']} | AUPRC: {summary[feature]['AUPRC']} (cv {args.cv})")
        all_rows += [{'features': feature, **r} for r in rows]
        log_fields.append({'out_file': args.out_file, 'pooling': args.pooling, 'features': feature,
                           'embeddings': emb_path, **cv_fields(args), **summary_fields(rows, y, args.cv),
                           **mlp_settings(args), 'device': device})

    print_summary(f'MLP | {args.model} | {args.dataset} | {args.out_file} | {args.pooling} | cv {args.cv}'
                  f' (AUPRC of a random classifier: {y.mean():.4f})', summary)
    save_results(results_dir(__file__, args.model, args.dataset), cv_run_name(f'{args.out_file}_{args.pooling}', args),
                 pd.DataFrame(all_rows), log_fields)


if __name__ == '__main__':
    main()
