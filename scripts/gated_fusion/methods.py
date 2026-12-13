'''
methods.py: os MÉTODOS comparados, todos treinados e avaliados nos mesmos folds.

  gated      a gated fusion na versão escolhida na CONFIGURAÇÃO
  single_<m> baseline 1: cada modelo sozinho
  concat     baseline 2: concatenação dos vetores traduzidos
  mean       baseline 3: média (w = 1/M fixo)
  stacking   baseline 4: regressão logística sobre os scores de cada modelo sozinho
  without_<m> ablação: a gated fusion sem o modelo m

`splits` é sempre o trio (treino, validação interna, teste) de um fold, já pré-processado (ver data.py).
'''
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import data as data_utils
from model import GatedFusionNet, ConcatNet
from train import train_model, predict, seed_everything


# ====================================================================== construir as redes

def make_gated(args, in_dims, n_cons, base_idx):
    '''A gated fusion na versão escolhida na CONFIGURAÇÃO.'''
    top_k = None if args.top_k is None else min(args.top_k, len(in_dims) - (base_idx is not None))
    return GatedFusionNet(in_dims, n_cons, d=args.d, dropout=args.dropout, weight_fn=args.weight_fn,
                          granularity=args.gate_granularity, gate_input=args.gate_input,
                          fusion_level=args.fusion_level, base_idx=base_idx, top_k=top_k,
                          modality_dropout=args.modality_dropout)


def make_single(args, in_dims, n_cons):
    '''Baseline 1: um modelo sozinho. A mesma arquitetura com M = 1 (tradutor -> classificador; w = 1).'''
    return GatedFusionNet(in_dims, n_cons, d=args.d, dropout=args.dropout, weight_fn='fixed',
                          gate_input='consequence', fusion_level='vectors')


def make_mean(args, in_dims, n_cons):
    '''Baseline 3: média. Igual à gated fusion, mas com w = 1/M fixo (não há gate).'''
    return GatedFusionNet(in_dims, n_cons, d=args.d, dropout=args.dropout, weight_fn='fixed',
                          fusion_level=args.fusion_level, modality_dropout=args.modality_dropout)


def make_concat(args, in_dims, n_cons):
    '''Baseline 2: concatenação dos M vetores traduzidos.'''
    return ConcatNet(in_dims, n_cons, d=args.d, dropout=args.dropout, modality_dropout=args.modality_dropout)


# ====================================================================== treinar e prever

def only_models(splits, positions):
    '''O mesmo trio (treino, validação, teste), mas só com os modelos nessas posições.'''
    return tuple(s.subset_models(positions) for s in splits)


def fit_and_predict(builder, splits, tc, desc):
    '''
    Constrói a rede com builder(in_dims, n_cons), treina-a (early stopping na validação interna) e prevê o teste.
    Devolve (rede treinada, previsões no teste, info do treino).
    '''
    fit, val, test = splits
    seed_everything(tc.seed)  # a mesma inicialização para todos os métodos
    net = builder([x.shape[1] for x in fit.xs], fit.cons.shape[1])
    net, info = train_model(net, fit, val, tc, desc=desc)
    return net, predict(net, test, tc.device), info


def run_gated(args, splits, base_idx, tc):
    return fit_and_predict(lambda dims, c: make_gated(args, dims, c, base_idx), splits, tc, 'gated')


def run_single(args, splits, j, tc, desc=None):
    '''Logits no teste do modelo na posição j, sozinho.'''
    _, p, _ = fit_and_predict(lambda dims, c: make_single(args, dims, c), only_models(splits, [j]), tc, desc)
    return p['logit']


def run_baselines(args, splits, models, feats, onehot, y, chrom, train_idx, tc):
    '''
    Os 4 baselines num fold. Devolve ({método: logits no teste}, coeficientes da regressão logística do stacking).
    '''
    scores = {f'single_{m}': run_single(args, splits, j, tc, f'single_{m}') for j, m in enumerate(models)}
    for name, make in (('concat', make_concat), ('mean', make_mean)):
        _, p, _ = fit_and_predict(lambda dims, c: make(args, dims, c), splits, tc, name)
        scores[name] = p['logit']

    single_test = np.column_stack([scores[f'single_{m}'] for m in models]).astype(np.float64)  # (n_teste, M)
    test_idx = splits[2].idx
    scores['stacking'], coefs = stacking(args, feats, onehot, y, chrom, train_idx, test_idx, single_test, tc)
    print(f'    {"stacking":28s} pesos LR: ' + ', '.join(f'{m} {c:+.2f}' for m, c in zip(models, coefs)))
    return scores, dict(zip(models, coefs))


def stacking(args, feats, onehot, y, chrom, train_idx, test_idx, test_single_logits, tc):
    '''
    Baseline 4: stacking (a mesma ideia do strat_6_Model_Clf_LG.py, mas com folds por cromossoma).
    Uma regressão logística aprende a combinar os scores dos modelos sozinhos. Para ela não aprender com scores
    "otimistas" (de redes que já viram essas variantes), os scores do TREINO vêm de uma CV interior:
    cada variante de treino recebe o score de uma rede que não a viu. Os scores do TESTE são os dos baselines
    "modelo sozinho", treinados em todo o treino exterior.
    '''
    assert np.intersect1d(train_idx, test_idx).size == 0
    oof = np.full((len(train_idx), len(feats)), np.nan)
    groups = chrom[train_idx]
    n_splits = min(args.stack_folds, len(np.unique(groups)))
    for a_pos, b_pos in GroupKFold(n_splits=n_splits).split(train_idx, groups=groups):
        a, b = train_idx[a_pos], train_idx[b_pos]
        a_fit, a_val = data_utils.inner_split(a, chrom, y)
        inner = data_utils.prepare_fold(feats, onehot, y, a_fit, a_val, b, args.pca, args.seed)
        for j in range(len(feats)):
            oof[b_pos, j] = run_single(args, inner, j, tc)
    assert not np.isnan(oof).any(), 'há variantes de treino sem score out-of-fold'
    stacker = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(oof, y[train_idx])
    return stacker.decision_function(test_single_logits), stacker[-1].coef_[0].tolist()


def models_to_ablate(args, models, base_idx):
    '''
    Modelos a tirar, um de cada vez, na ablação (nunca o base). Têm de sobrar modelos para misturar:
    pelo menos 1 sem base, ou o base + 1 com base.
    '''
    min_models = 2 if base_idx is None else 3
    if not args.ablation or len(models) < min_models:
        return []
    return [m for m in models if m != args.base_model]


def run_ablation(args, splits, models, base_idx, ablated, tc):
    '''Leave-one-model-out: a gated fusion retreinada sem cada modelo. Devolve {without_<m>: logits no teste}.'''
    scores = {}
    for m in ablated:
        keep = [j for j, other in enumerate(models) if other != m]
        b_idx = keep.index(base_idx) if base_idx is not None else None
        _, p, _ = fit_and_predict(lambda dims, c: make_gated(args, dims, c, b_idx), only_models(splits, keep),
                                  tc, f'without_{m}')
        scores[f'without_{m}'] = p['logit']
    return scores
