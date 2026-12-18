'''
gated_fusion_table.py: every result of the gated fusion sweep in one table.

Walks the results of scripts/run_gated_fusion_sweep.sh (results/<models>/<dataset>/<config>[_chrom]/metrics.json)
and prints, for the chosen metric:

  1. the gated fusion, one row per configuration and one column per dataset and model set, so that the
     configurations and the effect of CADD can be read side by side;
  2. the baselines of each dataset and model set (each model alone, concat, mean, stacking), which the gate has
     to beat to be worth anything;
  3. the gate's mean weight per model (the ALL row of gate_by_consequence.csv).

    python scripts/gated_fusion_table.py                      # AUPRC of every run that is there
    python scripts/gated_fusion_table.py --metric AUC
    python scripts/gated_fusion_table.py --cv chrom --out results_gated.csv

--out also writes the long form, one row per (model set, dataset, configuration, method), for a table of your own.
Runs are named as the sweep names them (default, sigmoid, consequence, ...), from the axes of their config.json
that differ from the CONFIGURAÇÃO block; a configuration the sweep does not have keeps its folder name.
'''
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

# The axes of the CONFIGURAÇÃO block of gated_fusion/gated_fusion.py and their value in the default configuration.
DEFAULTS = {'weight_fn': 'softmax', 'gate_granularity': 'model', 'gate_input': 'vectors+consequence',
            'fusion_level': 'vectors', 'base_model': None, 'top_k': None, 'modality_dropout': 0.2,
            'entropy_reg': 0.0, 'variant_features': 'diff'}

# Same names as the AXES of run_gated_fusion_sweep.sh: {what differs from the default: name}.
NAMES = {(): 'default',
         (('weight_fn', 'sigmoid'),): 'sigmoid',
         (('gate_granularity', 'dim'),): 'dim',
         (('gate_input', 'consequence'),): 'consequence',
         (('gate_input', 'vectors'),): 'vectors',
         (('fusion_level', 'scores'),): 'scores',
         (('base_model', 'ag'),): 'residual',
         (('top_k', 1),): 'sparse1',
         (('top_k', 2),): 'sparse2',
         (('top_k', 3),): 'sparse',
         (('modality_dropout', 0),): 'no_dropout',
         (('entropy_reg', 0.01),): 'entropy',
         (('variant_features', 'diff+mean+cos'),): 'diff_mean_cos'}

BASELINE_ORDER = ['mean', 'concat', 'stacking']
LMS = ['ag', 'borzoi', 'dnabert2', 'grover', 'hyenadna', 'nt']   # the six language models, collapsed to "LMs"


def models_label(models):
    '''Short name of a model set for the column headers: LMs+cadd, LMs, or the models themselves.'''
    rest = [m for m in models if m not in LMS]
    return '+'.join((['LMs'] if all(m in models for m in LMS) else [m for m in models if m in LMS]) + rest)


def config_label(config):
    '''The sweep's name for a configuration, from the axes of its config.json that are not the default ones.'''
    differs = tuple(sorted((k, config[k]) for k in DEFAULTS if config.get(k) != DEFAULTS[k]))
    return NAMES.get(differs) or '+'.join(f'{k}={v}' for k, v in differs)


def plus_minus(method, metric, decimals):
    '''"value +/- error" of a metric of one method of metrics.json, or just the value if --no_error.'''
    if decimals is None:
        return method[metric]
    value = f'{method[metric]:.{decimals}f}'
    err = next((k for k in method if k.startswith(f'{metric}_')), None)
    return value if err is None else f'{value} ± {method[err]:.{decimals}f}'


def read_runs(results_root, cv, metric, decimals):
    '''One row per (model set, dataset, configuration, method) of every metrics.json under results_root.'''
    rows, weights, missing = [], [], []
    for path in sorted(results_root.glob('*/*/*/metrics.json')):
        run_dir = path.parent
        config = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))
        metrics = json.loads(path.read_text(encoding='utf-8'))
        if cv and metrics['cv'] != cv:
            continue
        models = run_dir.parent.parent.name.split('+')
        shared = {'models': models_label(models), 'n_models': len(models), 'cadd': 'cadd' in models,
                  'dataset': config['dataset'], 'config': config_label(config), 'cv': metrics['cv'],
                  'folder': run_dir.name, 'chance_AUPRC': metrics['chance_AUPRC'],
                  'n_variants': config['n_variants'], 'n_positive': config['n_positive']}
        for name, method in metrics['methods'].items():
            rows.append({**shared, 'method': name, metric: plus_minus(method, metric, decimals),
                         f'{metric}_value': method[metric], 'pooled': method['pooled'][metric]})
        gbc = run_dir / 'gate_by_consequence.csv'
        if gbc.exists():
            table = pd.read_csv(gbc, index_col='consequence')
            weights.append({**shared, **table.loc['ALL', [c for c in table if c.startswith('w_') or c == 'g']]})
        else:
            missing.append(str(run_dir.relative_to(results_root)))
    return pd.DataFrame(rows), pd.DataFrame(weights), missing


def wide(df, metric, index, columns, order=None):
    '''index x columns, with the metric in the cells, the rows in `order` and not pivot's alphabetical one.'''
    table = df.pivot_table(index=index, columns=columns, values=metric, aggfunc='first')
    rows = list(order or []) + sorted(set(table.index) - set(order or []))
    return table.reindex([i for i in rows if i in table.index])


def main():
    for stream in (sys.stdout, sys.stderr):  # a correct "±" in the Windows terminal, as gated_fusion.py does
        stream.reconfigure(encoding='utf-8', errors='replace')
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results_root', default=str(REPO_ROOT / 'scripts' / 'gated_fusion' / 'results'),
                   help='results/<models>/<dataset>/<config>/ of the sweep')
    p.add_argument('--cv', choices=['chrom', 'stratified'], help='only the runs of this cross-validation')
    p.add_argument('--metric', default='AUPRC', choices=['AUPRC', 'AUC'])
    p.add_argument('--decimals', type=int, default=4)
    p.add_argument('--no_error', action='store_true', help='the value alone, without its +/-')
    p.add_argument('--out', help='write the long form (one row per method) to this csv')
    args = p.parse_args()

    results_root = Path(args.results_root)
    if not results_root.is_dir():
        p.error(f'{results_root} does not exist: run scripts/run_gated_fusion_sweep.sh first')
    df, weights, missing = read_runs(results_root, args.cv, args.metric,
                                     None if args.no_error else args.decimals)
    if df.empty:
        p.error(f'no metrics.json in {results_root}' + (f' with cv {args.cv}' if args.cv else ''))

    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 50)
    runs = df[['models', 'dataset', 'config', 'cv']].drop_duplicates()
    print(f'=== {len(runs)} runs in {results_root}')
    for (dataset, models), g in df.groupby(['dataset', 'models'], sort=False):
        row = g.iloc[0]
        print(f'  {dataset:10} {models:50} {row["n_variants"]:6} variants, {row["n_positive"]:5} positive, '
              f'chance AUPRC {row["chance_AUPRC"]:.4f}, cv {sorted(set(g["cv"]))}')

    column = ['dataset', 'models'] + (['cv'] if df['cv'].nunique() > 1 else [])   # both cross-validations: one column each
    print(f'\n=== Gated fusion: {args.metric} of each configuration')
    print(wide(df[df['method'] == 'gated'], args.metric, 'config', column, NAMES.values()).to_string())

    baselines = df[df['method'].isin(BASELINE_ORDER) | df['method'].str.startswith('single_')]
    if not baselines.empty:
        print(f'\n=== Baselines: {args.metric} (the same folds; computed in the default configuration)')
        print(wide(baselines, args.metric, 'method', column, BASELINE_ORDER).to_string())

    if not weights.empty:
        print("\n=== Gate's mean weight per model (ALL row of gate_by_consequence.csv)")
        print(weights.set_index(['dataset', 'models', 'config'])
              .filter(regex=r'^(w_|g$)').round(3).sort_index().to_string())
    if missing:
        print(f'\n=== {len(missing)} runs without gate_by_consequence.csv: ' + ', '.join(missing))

    if args.out:
        df.to_csv(args.out, index=False)
        print(f'\nLong form ({len(df)} rows, one per method) in {args.out}')


if __name__ == '__main__':
    main()
