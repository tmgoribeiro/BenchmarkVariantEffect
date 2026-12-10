'''
AUROC and AUPRC of every distance column of the given csv files, overall and per consequence class.

With a chromosome column, also TraitGym's metric (Benegas et al. 2025): the AUROC and AUPRC of each chromosome,
averaged with weights = number of variants of the chromosome (AUC_by_chrom, AUPRC_by_chrom), with their bootstrap
standard error over the chromosomes (_se). Chromosomes with only positives or only negatives are left out.
'''
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bend.utils.metrics_utils import (read_table, find_consequence_column, resolve_run, results_dir, save_results,
                                      auc_auprc, fold_row, summarize)


def scores(df: pd.DataFrame, score_column: str) -> dict:
    '''AUROC and AUPRC, or NaN when there is only one class (both metrics need positives and negatives), and the
    same per chromosome (weighted mean and bootstrap standard error) when df has a chromosome column.'''
    y, s = df['label'].to_numpy(), df[score_column].astype(float).to_numpy()
    auc, auprc = auc_auprc(y, s)
    out = {'AUC': auc, 'AUPRC': auprc}
    if 'chromosome' in df.columns:
        chrom = df['chromosome'].to_numpy()
        rows = [fold_row(c, y[chrom == c], s[chrom == c]) for c in np.unique(chrom)]
        try:
            by_chrom = summarize(rows, 'chrom')
        except ValueError:  # no chromosome with both classes
            by_chrom = dict.fromkeys(('AUC', 'AUC_se', 'AUPRC', 'AUPRC_se'), float('nan'))
        for metric in ('AUC', 'AUPRC'):
            out[f'{metric}_by_chrom'], out[f'{metric}_by_chrom_se'] = by_chrom[metric], by_chrom[f'{metric}_se']
    return out


def scores_table(df: pd.DataFrame, score_column: str, consequence_column: str) -> pd.DataFrame:
    '''One row per consequence class plus an "all" row with the overall scores.'''
    rows = {'all': {'n': len(df), 'positives': int(df['label'].sum()), **scores(df, score_column)}}
    if consequence_column is not None:
        for consequence, sub_df in df.groupby(consequence_column):
            rows[consequence] = {'n': len(sub_df), 'positives': int(sub_df['label'].sum()),
                                 **scores(sub_df, score_column)}
    table = pd.DataFrame.from_dict(rows, orient='index')
    # overall row first, then the classes from the largest to the smallest
    return pd.concat([table.loc[['all']], table.drop(index='all').sort_values('n', ascending=False)])


def main():

    parser = argparse.ArgumentParser('AUROC and AUPRC per consequence')
    parser.add_argument('files', type=str, nargs='+', help='csv files written by the prediction scripts')
    parser.add_argument('--columns', type=str, nargs='+', default=None, help='Score columns. Defaults to every column starting with "distance"')
    parser.add_argument('--consequence_column', type=str, default=None, help='Name of the consequence column. Defaults to the column called consequence (any case)')
    parser.add_argument('--model', type=str, default=None, help='Model folder of the results. Defaults to the model in the path of each csv')
    parser.add_argument('--dataset', type=str, default=None, help='Dataset folder of the results. Defaults to the dataset in the path of each csv')

    args = parser.parse_args()

    for path in args.files:
        model, dataset = resolve_run(parser, path, args.model, args.dataset)
        df = read_table(path)
        score_columns = args.columns if args.columns is not None else [c for c in df.columns if c.startswith('distance')]
        consequence_column = find_consequence_column(df, args.consequence_column)

        print(f'\n=== {path}')
        if consequence_column is None:
            print('No consequence column, only the overall scores are shown')

        tables, log = [], {'file': path}
        for score_column in score_columns:
            table = scores_table(df, score_column, consequence_column)
            print(f'\n{score_column}  (classes with only positives or only negatives have no score)')
            print(table.to_string(float_format='{:.4f}'.format))
            tables.append(table.rename_axis('consequence').reset_index().assign(score=score_column))
            log[f'AUC_{score_column}'] = f"{table.loc['all', 'AUC']:.4f}"
            log[f'AUPRC_{score_column}'] = f"{table.loc['all', 'AUPRC']:.4f}"
            if 'AUPRC_by_chrom' in table.columns:
                for metric in ('AUC', 'AUPRC'):
                    log[f'{metric}_by_chrom_{score_column}'] = (f"{table.loc['all', f'{metric}_by_chrom']:.4f}+/-"
                                                                f"{table.loc['all', f'{metric}_by_chrom_se']:.4f}")

        by_chrom = [c for c in ('AUC_by_chrom', 'AUC_by_chrom_se', 'AUPRC_by_chrom', 'AUPRC_by_chrom_se')
                    if c in tables[0].columns]
        results = pd.concat(tables)[['score', 'consequence', 'n', 'positives', 'AUC', 'AUPRC', *by_chrom]]
        save_results(results_dir(__file__, model, dataset), Path(path).stem, results, [log])


if __name__ == '__main__':
    main()
