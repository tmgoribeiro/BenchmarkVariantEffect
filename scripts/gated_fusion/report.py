'''
report.py: as SAÍDAS. Ficheiros de resultados, tabelas impressas no terminal e verificações do teste sintético.

Ficheiros escritos em results/<dataset>_<nome_da_config>/:
  config.json                      a configuração usada
  metrics.json                     AUPRC e AUROC por método e por fold, ablação, pesos do stacking
  oof_predictions.csv              uma linha por variante: ID, label, consequence, fold, score de cada método,
                                   pesos do gate (w_<modelo>) e g (versão 5B)
  gate_by_consequence.csv          peso médio de cada modelo por consequence (o resultado principal)
  gate_table_consequence_only.csv  só na versão 3A: a tabela aprendida pelo gate (consequence × modelo)
'''
import json

import numpy as np
import pandas as pd

ID_AND_ANNOTATION = ['chrom', 'pos', 'ref', 'alt', 'label', 'consequence', 'match_group', 'trait']


def save_json(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def oof_table(meta, fold_of, scores, mix_models, W, G):
    '''As previsões out-of-fold de todos os métodos e os pesos do gate, uma linha por variante.'''
    oof = meta[[c for c in ID_AND_ANNOTATION if c in meta]].copy()
    oof['fold'] = fold_of
    for m, s in scores.items():
        oof[f'score_{m}'] = s
    for i, m in enumerate(mix_models):
        oof[f'w_{m}'] = W[:, i]
    if G is not None:
        oof['g'] = G
    return oof


def gate_by_consequence(oof, weight_cols):
    '''Peso médio de cada modelo por tipo de consequence (e no total). O resultado principal para a dissertação.'''
    cols = weight_cols + (['g'] if 'g' in oof else [])
    table = oof.groupby('consequence').agg(n=('label', 'size'), n_pos=('label', 'sum'), **{c: (c, 'mean') for c in cols})
    total = pd.DataFrame({'n': [len(oof)], 'n_pos': [oof['label'].sum()], **{c: [oof[c].mean()] for c in cols}}, index=['ALL'])
    return pd.concat([table.sort_values('n', ascending=False), total])


def consequence_only_table(tables, categories, weight_cols):
    '''Versão 3A: média, sobre os folds, da tabela (consequence × modelo) que o gate aprendeu.'''
    table = pd.DataFrame(np.mean([w for w, _ in tables], axis=0), index=categories, columns=weight_cols)
    if tables[0][1] is not None:
        table['g'] = np.mean([g for _, g in tables], axis=0)
    return table


def ablation_summary(results, ablated):
    '''Queda de AUPRC (pooled) da gated fusion ao tirar cada modelo.'''
    full = results['gated']['pooled']['AUPRC']
    return {m: {'AUPRC_without': results[f'without_{m}']['pooled']['AUPRC'],
                'AUPRC_drop': full - results[f'without_{m}']['pooled']['AUPRC']} for m in ablated}


def summary_table(results):
    rows = {}
    for name, r in results.items():
        rows[name] = {'AUPRC (pooled)': f"{r['pooled']['AUPRC']:.4f}",
                      'AUPRC (folds)': f"{r['fold_mean']['AUPRC']:.4f} ± {r['fold_std']['AUPRC']:.4f}",
                      'AUROC (pooled)': f"{r['pooled']['AUROC']:.4f}",
                      'AUROC (folds)': f"{r['fold_mean']['AUROC']:.4f} ± {r['fold_std']['AUROC']:.4f}"}
    return pd.DataFrame.from_dict(rows, orient='index')


def print_summary(title, results, gbc, consequence_only, ablation):
    pd.set_option('display.width', 200)
    print(f'\n=== Resumo | {title}')
    print(summary_table(results).to_string())
    print('\n=== Peso médio do gate por consequence (gate_by_consequence.csv)')
    print(gbc.round(3).to_string())
    if consequence_only is not None:
        print('\n=== Tabela aprendida pelo gate (versão 3A, média dos folds): tipo de variante × modelo')
        print(consequence_only.round(3).to_string())
    if ablation:
        print('\n=== Ablação leave-one-model-out (queda de AUPRC pooled ao tirar cada modelo)')
        print(pd.DataFrame(ablation).T.round(4).sort_values('AUPRC_drop', ascending=False).to_string())


def synthetic_checks(gbc, results):
    '''Verificações esperadas no teste sintético (com BASE_MODEL = None). Devolve True se passarem todas.'''
    other = [c for c in gbc.index if c not in ('splice', 'ALL')]
    checks = [('splice: w_A > w_B e w_A > w_C', gbc.loc['splice', 'w_A'] > max(gbc.loc['splice', 'w_B'], gbc.loc['splice', 'w_C']))]
    for c in other:
        checks.append((f'{c}: w_B > w_A e w_B > w_C', gbc.loc[c, 'w_B'] > max(gbc.loc[c, 'w_A'], gbc.loc[c, 'w_C'])))
    checks.append(('C tem o menor peso médio', gbc.loc['ALL', 'w_C'] < min(gbc.loc['ALL', 'w_A'], gbc.loc['ALL', 'w_B'])))
    if 'mean' in results:
        checks.append(('AUPRC gated > AUPRC média', results['gated']['pooled']['AUPRC'] > results['mean']['pooled']['AUPRC']))
    print('\n=== Verificações do teste sintético')
    for text, ok in checks:
        print(f"  [{'OK' if ok else 'FALHOU'}] {text}")
    return all(ok for _, ok in checks)
