'''
gated_fusion.py: script principal da GATED FUSION de modelos de DNA para variant effect prediction.

Para cada variante, uma pequena rede (o gate) decide quanto peso dar a cada modelo (AlphaGenome, Borzoi,
DNABERT-2, GROVER, HyenaDNA, Nucleotide Transformer e CADD). O CADD entra como os outros modelos: o seu "vetor" são
as anotações do CADD (RawScore incluído), escritas em results/pooling_strategies/cadd/<dataset>/ pelo
scripts/predict_variant_effects_pooling_strategies.py, como os embeddings dos outros modelos.

Este ficheiro só tem a CONFIGURAÇÃO e o fio condutor (main). O resto está nos outros ficheiros da pasta:
    data.py     ler e alinhar os dados, folds, valores em falta + StandardScaler + PCA por fold, dados sintéticos
    model.py    as redes: tradutor, gate, mistura, classificador (e o baseline de concatenação)
    train.py    treino com early stopping e métricas
    methods.py  a gated fusion, os baselines, o stacking e a ablação
    report.py   os ficheiros de resultados e as tabelas do terminal

Exemplos (a partir da raiz do repositório):
    python scripts/gated_fusion/gated_fusion.py --synthetic               # teste de sanidade, dados falsos
    python scripts/gated_fusion/gated_fusion.py --dataset mendelian --data_root C:/Users/tomas/Downloads/results/results/pooling_strategies
    python scripts/gated_fusion/gated_fusion.py --dataset complex --weight_fn sigmoid --ablation
    python scripts/gated_fusion/gated_fusion.py --dataset mendelian --base_model alphagenome
    python scripts/gated_fusion/gated_fusion.py --dataset embeddings_bend_disease --run_template bd2048_{model}
    python scripts/gated_fusion/gated_fusion.py --dataset mendelian --models ag borzoi cadd --cv chrom

O dataset é qualquer pasta de results/pooling_strategies/<modelo>/ (TraitGym, BEND, ...). O run de cada modelo é o
único que estiver na pasta, ou o de --run_template se houver vários.

Validação cruzada e métricas: as mesmas dos ensembles (scripts/scripts_metrics/ensemble), para as tabelas serem
comparáveis. --cv stratified: 5 folds estratificados (seed 42), AUROC/AUPRC sobre todas as variantes ± desvio
padrão sobre os folds. --cv chrom: leave-one-chromosome-out, AUROC/AUPRC por cromossoma, média pesada pelo número
de variantes ± erro padrão por bootstrap (TraitGym). Resultados em results/<modelos>/<dataset>/<config>[_chrom]/.

A consequence que entra no gate é a coluna consequence/Consequence do bed, outra com --consequence_column, ou
nenhuma (--consequence_column none).

Os valores do bloco CONFIGURAÇÃO são os de omissão; os argumentos da linha de comando sobrepõem-nos.
'''

# ===================== CONFIGURAÇÃO =====================
# --- Pergunta 1: como transformar o output do gate em pesos ---
WEIGHT_FN = "softmax"            # ATIVA: pesos somam 1, os modelos competem
# WEIGHT_FN = "sigmoid"          # Versão 1B: um peso independente (0–1) por modelo

# --- Pergunta 2: quantos números devolve o gate ---
GATE_GRANULARITY = "model"       # ATIVA: 1 peso por modelo
# GATE_GRANULARITY = "dim"       # Versão 2B: 1 peso por modelo e por posição do vetor

# --- Pergunta 3: o que entra no gate ---
GATE_INPUT = "vectors+consequence"   # ATIVA
# GATE_INPUT = "consequence"         # Versão 3A: só a consequence (aprende uma tabela de pesos por tipo)
# GATE_INPUT = "vectors"             # Versão 3B: só os vetores dos modelos

# --- Pergunta 4: o que se mistura ---
FUSION_LEVEL = "vectors"         # ATIVA: intermediate fusion (mistura os vetores h_m)
# FUSION_LEVEL = "scores"        # Versão 4B: late fusion (cada modelo dá um score, mistura-se os scores)

# --- Pergunta 5: há modelo base? ---
BASE_MODEL = None                # ATIVA: todos os modelos com o mesmo papel
# BASE_MODEL = "alphagenome"     # Versão 5B: gated residual com o AlphaGenome como base

# --- Avançado ---
TOP_K = None                     # ATIVA: todos os modelos contam
# TOP_K = 2                      # Mixture of Experts: só os k maiores pesos contam

# --- Afinações ---
MODALITY_DROPOUT = 0.2           # esconde modelos ao acaso no treino (0 = desligado)
ENTROPY_REG = 0.0                # 0 = desligado
# ENTROPY_REG = 0.01             # > 0 penaliza pesos demasiado concentrados num só modelo
VARIANT_FEATURES = "diff"        # ATIVA: ALT − REF
# VARIANT_FEATURES = "diff+mean+cos"  # [ALT−REF, (ALT+REF)/2, distância cosseno]
# =======================================================

# --- Dados, arquitetura e treino (também alteráveis na linha de comando) ---
DATASET = "mendelian"            # qualquer pasta de results/pooling_strategies/<modelo>/ (mendelian, complex, embeddings_bend_disease, ...)
MODELS = ["ag", "borzoi", "dnabert2", "grover", "hyenadna", "nt", "cadd"]
PCA_COMPONENTS = 256             # componentes da PCA por modelo, como o strat_4 (0 = sem PCA; o CADD fica com as suas ~114)
D = 64                           # dimensão comum d dos tradutores
DROPOUT = 0.1                    # dropout dos tradutores e do classificador
LR, WEIGHT_DECAY, BATCH_SIZE = 1e-3, 1e-2, 128
MAX_EPOCHS, PATIENCE = 300, 15
CV = "stratified"                # validação cruzada exterior, como nos ensembles: stratified ou chrom
N_FOLDS = 5                      # número de folds de --cv stratified
STACK_FOLDS = 5                  # CV interior do stacking (também por cromossoma)
SEED = 42

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

# os outros ficheiros desta pasta (data.py, model.py, ...) importam-se pelo nome, como nos outros scripts do repo
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as data_utils
import methods
import report
from train import TrainConfig, metrics


# ====================================================================== configuração

def none_or(cast):
    '''argparse: "none" (ou "0" para inteiros) -> None.'''
    def parse(value):
        if value.lower() in ('none', 'null') or (cast is int and value == '0'):
            return None
        return cast(value)
    return parse


def parse_args():
    p = argparse.ArgumentParser('Gated fusion de modelos de DNA (os valores por omissão vêm do bloco CONFIGURAÇÃO)')
    p.add_argument('--weight_fn', choices=['softmax', 'sigmoid'], default=WEIGHT_FN)
    p.add_argument('--gate_granularity', choices=['model', 'dim'], default=GATE_GRANULARITY)
    p.add_argument('--gate_input', choices=['vectors+consequence', 'consequence', 'vectors'], default=GATE_INPUT)
    p.add_argument('--fusion_level', choices=['vectors', 'scores'], default=FUSION_LEVEL)
    p.add_argument('--base_model', type=none_or(str), default=BASE_MODEL, help='none ou o nome de um modelo (ex.: alphagenome)')
    p.add_argument('--top_k', type=none_or(int), default=TOP_K, help='none (ou 0) = todos os modelos contam')
    p.add_argument('--modality_dropout', type=float, default=MODALITY_DROPOUT)
    p.add_argument('--entropy_reg', type=float, default=ENTROPY_REG)
    p.add_argument('--variant_features', choices=['diff', 'diff+mean+cos'], default=VARIANT_FEATURES)

    p.add_argument('--dataset', default=DATASET, help='pasta do dataset em <data_root>/<modelo>/ (ex.: mendelian, complex, embeddings_bend_disease)')
    p.add_argument('--models', nargs='+', default=MODELS)
    p.add_argument('--data_root', default=str(data_utils.DEFAULT_DATA_ROOT), help='pasta pooling_strategies com os embeddings')
    p.add_argument('--run_template', default=None, help='nome do run, ex.: tgm2048_{model} ou {dataset}_{model}. Por omissão, o único run da pasta de cada modelo')
    p.add_argument('--consequence_column', default=None, help='coluna do bed que entra no gate como consequence. Por omissão, consequence ou Consequence; none = nenhuma')
    p.add_argument('--pca', type=int, default=PCA_COMPONENTS, help='componentes da PCA por modelo (0 = sem PCA)')
    p.add_argument('--d', type=int, default=D)
    p.add_argument('--dropout', type=float, default=DROPOUT)
    p.add_argument('--lr', type=float, default=LR)
    p.add_argument('--weight_decay', type=float, default=WEIGHT_DECAY)
    p.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    p.add_argument('--max_epochs', type=int, default=MAX_EPOCHS)
    p.add_argument('--patience', type=int, default=PATIENCE)
    p.add_argument('--cv', choices=['stratified', 'chrom'], default=CV,
                   help='os folds e a métrica dos ensembles. stratified: --folds folds estratificados, ± desvio padrão. '
                        'chrom: leave-one-chromosome-out, métrica por cromossoma pesada (TraitGym), ± erro padrão')
    p.add_argument('--folds', type=int, default=N_FOLDS, help='número de folds de --cv stratified')
    p.add_argument('--stack_folds', type=int, default=STACK_FOLDS)
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu', help='cpu por omissão; cuda só se pedido')
    p.add_argument('--threads', type=int, default=1,
                   help='threads do PyTorch em CPU. Com redes tão pequenas, 1 thread é ~10x mais rápido do que várias')

    p.add_argument('--synthetic', action='store_true', help='teste de sanidade com dados sintéticos (3 modelos A, B, C)')
    p.add_argument('--ablation', action='store_true', help='leave-one-model-out: retreina sem cada modelo')
    p.add_argument('--no_baselines', action='store_true', help='só a gated fusion (mais rápido)')
    p.add_argument('--name', default=None, help='nome da configuração (por omissão, gerado a partir dela)')
    p.add_argument('--out_root', default=str(Path(__file__).resolve().parent / 'results'))
    args = p.parse_args()

    if Path(args.dataset).name != args.dataset or args.dataset in ('', '.', '..'):
        p.error(f'--dataset é o nome de uma pasta, não um caminho: {args.dataset!r}')
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('--device cuda pedido, mas não há GPU disponível')
    args.models = ['A', 'B', 'C'] if args.synthetic else [data_utils.canonical_model(m) for m in args.models]
    args.base_model = None if args.base_model is None else (
        args.base_model if args.synthetic else data_utils.canonical_model(args.base_model))
    if args.base_model is not None and args.base_model not in args.models:
        p.error(f'--base_model {args.base_model} não está em --models {args.models}')
    if len(set(args.models)) != len(args.models):
        p.error('modelos repetidos em --models')
    if args.fusion_level == 'scores' and args.gate_granularity == 'dim':
        p.error('FUSION_LEVEL="scores" só tem um número por modelo: use GATE_GRANULARITY="model"')
    return args


def config_name(args):
    '''Nome curto e legível da configuração, para a pasta de resultados.'''
    parts = [args.weight_fn, args.gate_granularity, args.gate_input.replace('+', '-'), args.fusion_level]
    if args.base_model:
        parts.append(f'base-{args.base_model}')
    if args.top_k:
        parts.append(f'top{args.top_k}')
    parts += [f'md{args.modality_dropout:g}']
    if args.entropy_reg:
        parts.append(f'ent{args.entropy_reg:g}')
    parts += [args.variant_features.replace('+', '-'), f'pca{args.pca}', f'd{args.d}']
    return '_'.join(parts)


# ====================================================================== main

def main():
    for stream in (sys.stdout, sys.stderr):  # acentos e "±" corretos no terminal do Windows
        stream.reconfigure(encoding='utf-8', errors='replace')
    args = parse_args()
    start = time.time()
    tc = TrainConfig(lr=args.lr, weight_decay=args.weight_decay, batch_size=args.batch_size,
                     max_epochs=args.max_epochs, patience=args.patience, entropy_reg=args.entropy_reg,
                     seed=args.seed, device=args.device)
    torch.set_num_threads(args.threads)

    # ---- 1. dados: embeddings alinhados por ID, features de cada modelo, one-hot da consequence
    dataset = 'synthetic' if args.synthetic else args.dataset
    print(f'=== Dados: {dataset}')
    data = data_utils.make_synthetic(seed=args.seed) if args.synthetic else \
        data_utils.load_dataset(args.dataset, args.models, args.data_root, args.run_template, args.consequence_column)
    models, y, meta = data.models, data.y, data.meta
    chrom = meta['chrom'].to_numpy()
    feats = [data_utils.variant_features(data.ref[m], data.alt[m], args.variant_features) for m in models]
    onehot, categories = data_utils.consequence_onehot(meta['consequence'].to_numpy())
    base_idx = models.index(args.base_model) if args.base_model else None
    print(f'{len(y)} variantes ({int(y.sum())} positivas, AUPRC ao acaso = {y.mean():.4f}) | '
          f'{len(np.unique(chrom))} cromossomas | {len(categories)} consequences | features: '
          + ', '.join(f'{m} {X.shape[1]}' for m, X in zip(models, feats)))

    name = args.name or config_name(args)
    mu = data_utils._metrics_utils()
    # como os ensembles (results/<strat>/<modelos>/<dataset>/): uma pasta por combinação de modelos; _chrom com --cv chrom
    out_dir = Path(args.out_root) / '+'.join(models) / dataset / mu.cv_run_name(name, args)
    (out_dir / 'checkpoints').mkdir(parents=True, exist_ok=True)

    # ---- 2. folds: os dos ensembles (--cv), calculados UMA vez e usados por todos os métodos
    folds = data_utils.outer_folds(y, chrom, args)
    fold_of = np.empty(len(y), dtype=object)
    for fold_name, _, test in folds:
        fold_of[test] = fold_name
    report.save_json(out_dir / 'config.json', {
        **vars(args), 'config_name': name, 'dataset': dataset, 'models': models,
        'n_variants': int(len(y)), 'n_positive': int(y.sum()), 'consequence_categories': categories,
        'folds': [{'fold': f, 'n_train': int(len(tr)), 'n_test': int(len(te)), 'n_test_positive': int(y[te].sum())}
                  for f, tr, te in folds],
        'torch': torch.__version__, 'command': ' '.join(sys.argv)})

    # ---- 3. em cada fold: pré-processar, treinar cada método, guardar as previsões do teste
    ablated = methods.models_to_ablate(args, models, base_idx)
    mix_models = [m for i, m in enumerate(models) if i != base_idx]   # os modelos que recebem pesos do gate
    scores = {}                                                        # {método: score out-of-fold por variante}
    W = np.full((len(y), len(mix_models)), np.nan)                     # pesos do gate por variante
    G = np.full(len(y), np.nan) if base_idx is not None else None      # g por variante (versão 5B)
    consequence_tables, stack_coefs, train_info = [], [], []

    def store(fold_scores, test):
        for method, s in fold_scores.items():
            scores.setdefault(method, np.full(len(y), np.nan))[test] = s

    for k, (fold_name, train, test) in enumerate(folds):
        print(f'\n=== Fold {fold_name} ({k + 1}/{len(folds)}) | teste: {len(test)} variantes ({int(y[test].sum())} positivas)')
        fit, val = data_utils.inner_split(train, chrom, y)
        assert np.intersect1d(np.concatenate([fit, val]), test).size == 0
        splits = data_utils.prepare_fold(feats, onehot, y, fit, val, test, args.pca, args.seed)
        print(f'    treino {len(fit)} | validação interna {len(val)} ({", ".join(sorted(set(chrom[val])))}) | teste {len(test)}')

        net, p, info = methods.run_gated(args, splits, base_idx, tc)
        store({'gated': p['logit']}, test)
        W[test] = p['w']
        if G is not None:
            G[test] = p['g']
        train_info.append({'fold': fold_name, **info})
        torch.save(net.state_dict(), out_dir / 'checkpoints' / f'gated_fold{k}.pt')
        if args.gate_input == 'consequence':
            w_tab, g_tab = net.consequence_table()
            consequence_tables.append((w_tab.cpu().numpy(), None if g_tab is None else g_tab.cpu().numpy()))

        if not args.no_baselines:
            fold_scores, coefs = methods.run_baselines(args, splits, models, feats, onehot, y, chrom, train, tc)
            store(fold_scores, test)
            stack_coefs.append(coefs)
        store(methods.run_ablation(args, splits, models, base_idx, ablated, tc), test)

    # ---- 4. métricas e ficheiros de resultados
    for m, s in scores.items():
        assert not np.isnan(s).any(), f'{m}: há variantes sem previsão out-of-fold'
    cv_chrom = data_utils.cv_chromosomes(chrom)
    results = {m: metrics(y, s, cv_chrom, args, mu) for m, s in scores.items()}
    ablation = report.ablation_summary(results, ablated)
    report.save_json(out_dir / 'metrics.json', {'cv': args.cv, 'chance_AUPRC': float(y.mean()), 'methods': results,
                                                'ablation': ablation, 'stacking_coefficients': stack_coefs,
                                                'gated_training': train_info})

    oof = report.oof_table(meta, fold_of, scores, mix_models, W, G)
    oof.to_csv(out_dir / 'oof_predictions.csv', index=False)
    weight_cols = [f'w_{m}' for m in mix_models]
    gbc = report.gate_by_consequence(oof, weight_cols)
    gbc.to_csv(out_dir / 'gate_by_consequence.csv', index_label='consequence')
    consequence_only = None
    if consequence_tables:
        consequence_only = report.consequence_only_table(consequence_tables, categories, weight_cols)
        consequence_only.to_csv(out_dir / 'gate_table_consequence_only.csv', index_label='consequence')

    # ---- 5. resumo no terminal
    report.print_summary(f'{dataset} | {"+".join(models)} | {name} | cv {args.cv} | AUPRC ao acaso = {y.mean():.4f}', results, gbc, consequence_only, ablation)
    ok = report.synthetic_checks(gbc, results) if args.synthetic and base_idx is None else True
    print(f'\nResultados em {out_dir} ({time.time() - start:.0f}s)')
    if not ok:
        sys.exit(1)


if __name__ == '__main__':
    main()
