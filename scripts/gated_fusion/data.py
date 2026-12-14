'''
data.py: tudo o que tem a ver com os DADOS, antes de chegar à rede neuronal.

1. Ler os embeddings REF/ALT de cada modelo (e as anotações do CADD) e os labels, de qualquer dataset
   (TraitGym, BEND, ...) que o script de previsão tenha corrido.
2. Alinhar todos os modelos pelo ID da variante (chrom, pos, ref, alt), e não pela ordem das linhas.
3. Construir a representação de cada variante a partir de REF e ALT (VARIANT_FEATURES).
4. Criar os folds (os mesmos dos ensembles: --cv stratified ou chrom) e a validação interna (por cromossoma).
5. Em cada fold: valores em falta (CADD), StandardScaler e PCA ajustados SÓ nos índices de treino (sem fuga de informação).
6. Gerar dados sintéticos para o teste de sanidade (--synthetic).

Onde estão os ficheiros (escritos por scripts/predict_variant_effects_pooling_strategies.py):

    <data_root>/<modelo>/<dataset>/variant/embeddings_<run>_variant.pkl
        tuplos (index, emb_ref, emb_alt), um por variante, em pickle, uns a seguir aos outros.
        O `index` é o número da linha do bed. Não há chrom/pos lá dentro.
    <data_root>/<modelo>/<dataset>/cosine_distance/cosine_distance_<run>.csv
        as colunas do bed (chromosome, start, end, ref, alt, label e as que o dataset tiver: consequence ou
        Consequence, match_group, split, ...). ATENÇÃO: aqui `start` e `end` são a JANELA à volta da variante,
        não a posição da variante (ver variant_ids).

Do dataset só se exige chromosome, start, end, ref, alt e label (0/1). A consequence (o que entra no gate) é
opcional: sem ela, todas as variantes ficam na categoria "all".

O CADD (modelo cadd do mesmo script) tem os mesmos dois ficheiros e a mesma janela no csv; só o pkl é diferente:
REF = as anotações do CADD (RawScore incluído) e ALT = zeros, com valores em falta (NaN).
'''
import importlib.util
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]  # scripts/gated_fusion/data.py -> raiz do repositório
DEFAULT_DATA_ROOT = REPO_ROOT / 'results' / 'pooling_strategies'

MODELS = ['ag', 'borzoi', 'dnabert2', 'grover', 'hyenadna', 'nt', 'cadd']
# nomes "longos" aceites na linha de comando -> nome curto usado nas pastas
ALIASES = {'alphagenome': 'ag', 'nucleotide_transformer': 'nt', 'hyena': 'hyenadna'}

# Modelos causais: o script de previsão só lhes dá contexto à esquerda (extra_context_right = 0), por isso a
# variante é o último nucleótido da janela. Nos outros, a variante está no meio. Ver variant_ids.
CAUSAL_MODELS = {'hyenadna'}

# Categoria de todas as variantes quando o dataset não tem consequence
NO_CONSEQUENCE = 'all'

ID_COLS = ['chrom', 'pos', 'ref', 'alt']


def canonical_model(name):
    '''alphagenome -> ag, etc. Devolve o nome usado nas pastas.'''
    return ALIASES.get(name.lower(), name.lower()) if name is not None else None


def _metrics_utils():
    '''
    Reutiliza bend/utils/metrics_utils.py (o código partilhado dos scripts de métricas). Se o pacote `bend` não
    puder ser importado (por exemplo, por faltar biopython, que o bend/utils/__init__.py carrega), lê o ficheiro
    diretamente: o metrics_utils só precisa de numpy, pandas, torch e scikit-learn.
    '''
    try:
        from bend.utils import metrics_utils
        return metrics_utils
    except ImportError:
        path = REPO_ROOT / 'bend' / 'utils' / 'metrics_utils.py'
        spec = importlib.util.spec_from_file_location('metrics_utils', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


# ====================================================================== leitura e alinhamento

@dataclass
class VariantData:
    '''
    Os dados de um dataset, já alinhados: a linha i de `meta` e a linha i de ref[m] / alt[m] são a mesma variante,
    para todos os modelos m.

    meta: DataFrame com chrom, pos, ref, alt, label, consequence e as outras colunas do bed (match_group, ...)
    ref, alt: {modelo: array (N, D_m)}, os embeddings REF e ALT de cada modelo
    '''
    meta: pd.DataFrame
    ref: dict
    alt: dict

    @property
    def models(self):
        return list(self.ref)

    @property
    def y(self):
        return self.meta['label'].to_numpy().astype(np.float32)


def model_files(data_root, model, dataset, run):
    folder = Path(data_root) / model / dataset
    return folder / 'variant' / f'embeddings_{run}_variant.pkl', folder / 'cosine_distance' / f'cosine_distance_{run}.csv'


def find_run(data_root, model, dataset, run_template=None):
    '''
    Nome do run de um modelo num dataset. Com run_template (ex.: tgm2048_{model}, ou {dataset}_{model}), é esse.
    Sem ele, é o único run da pasta do modelo que tem os dois ficheiros (pkl de variant/ e csv de cosine_distance/);
    se houver vários, é preciso escolher com --run_template.
    '''
    if run_template is not None:
        return run_template.format(model=model, dataset=dataset)
    folder = Path(data_root) / model / dataset
    runs = sorted(f.name[len('embeddings_'):-len('_variant.pkl')] for f in (folder / 'variant').glob('embeddings_*_variant.pkl'))
    runs = [r for r in runs if model_files(data_root, model, dataset, r)[1].exists()]
    if len(runs) != 1:
        found = ', '.join(runs) if runs else 'nenhum'
        raise FileNotFoundError(f'{model}: é preciso exatamente um run em {folder} com variant/embeddings_<run>_variant.pkl '
                                f'e cosine_distance/cosine_distance_<run>.csv (encontrados: {found}). Use --run_template.')
    return runs[0]


def variant_ids(annotation, model):
    '''
    (chrom, pos, ref, alt) de cada linha do csv de um modelo, com pos 1-based (como no TraitGym e no CADD).

    `start` e `end` do csv são a janela que o script de previsão deu ao modelo. A variante está no meio
    ((start + end) / 2), ou, nos modelos causais (CAUSAL_MODELS), no último nucleótido (end - 1). Assim não é
    preciso saber o --extra_context com que cada modelo foi corrido.
    '''
    start, end = annotation['start'].to_numpy(np.int64), annotation['end'].to_numpy(np.int64)
    if model in CAUSAL_MODELS:
        pos0 = end - 1
    else:
        assert ((start + end) % 2 == 0).all(), f'{model}: janelas sem centro, a posição da variante é ambígua'
        pos0 = (start + end) // 2
    return pd.DataFrame({'chrom': annotation['chromosome'].astype(str).to_numpy(),
                         'pos': pos0 + 1,
                         'ref': annotation['ref'].to_numpy(),
                         'alt': annotation['alt'].to_numpy()})


def id_keys(ids):
    '''Uma string por variante, "chr1:12345:C:T", para comparar e reordenar facilmente.'''
    return ids['chrom'].astype(str) + ':' + ids['pos'].astype(str) + ':' + ids['ref'] + ':' + ids['alt']


def load_dataset(dataset, models, data_root=DEFAULT_DATA_ROOT, run_template=None, consequence_column=None):
    '''
    Lê os embeddings e os labels de todos os modelos e alinha-os pelo ID da variante.

    Para cada modelo:
      - o índice do pkl só serve para ligar cada embedding à linha do csv DO PRÓPRIO modelo;
      - dessa linha tira-se o ID (chrom, pos, ref, alt).
    Depois, todos os modelos são reordenados para a ordem de IDs do primeiro modelo. Os asserts garantem que
    todos têm exatamente as mesmas variantes e os mesmos labels (e as mesmas consequences, nos csv que a têm).

    consequence_column: a coluna que entra no gate como consequence. None = a coluna chamada consequence, com
    maiúsculas ou não (consequence no TraitGym, Consequence no BEND); 'none' = nenhuma. Em meta chama-se sempre
    consequence; sem ela, todas as variantes ficam na categoria NO_CONSEQUENCE.

    Nem todos os csv têm as mesmas colunas: o do Borzoi, por exemplo, não tem consequence nem match_group.
    As anotações (consequence, match_group, ...) vêm do primeiro modelo cujo csv tem a consequence.
    '''
    mu = _metrics_utils()
    ref, alt, ref_keys, annotations = {}, {}, None, {}

    for model in models:
        run = find_run(data_root, model, dataset, run_template)
        pkl, csv = model_files(data_root, model, dataset, run)
        missing = [str(p) for p in (pkl, csv) if not p.exists()]
        if missing:
            raise FileNotFoundError('Ficheiros em falta: ' + ', '.join(missing))

        idx, emb_ref, emb_alt = mu.load_pairs(pkl)          # reutilizado do repositório
        table = pd.read_csv(csv, index_col=0)
        assert len(np.unique(idx)) == len(idx), f'{model}: índices repetidos em {pkl}'
        assert np.isin(idx, table.index).all(), f'{model}: há embeddings sem linha correspondente em {csv}'
        annotation = table.loc[idx].reset_index(drop=True)  # linha i = embedding i
        keys = id_keys(variant_ids(annotation, model))
        assert keys.is_unique, f'{model}: há variantes com o mesmo (chrom, pos, ref, alt)'

        if ref_keys is None:
            ref_keys = pd.Index(keys)                       # o primeiro modelo define a ordem das variantes
        # posição, neste modelo, de cada variante do primeiro modelo (-1 se não existir)
        order = pd.Index(keys).get_indexer(ref_keys)
        assert len(keys) == len(ref_keys) and (order >= 0).all(), \
            f'{model} não tem exatamente as mesmas variantes que {models[0]}'

        ref[model], alt[model] = emb_ref[order], emb_alt[order]
        annotations[model] = annotation.iloc[order].reset_index(drop=True)
        print(f'  {model:9s} {emb_ref.shape[1]:5d} dim | {pkl}')

    # a coluna da consequence de cada csv (None se não a tiver)
    if consequence_column is not None and consequence_column.lower() == 'none':
        columns = {m: None for m in models}
    else:
        columns = {m: mu.find_consequence_column(a, consequence_column) for m, a in annotations.items()}
    # as anotações vêm do primeiro modelo que tem consequence (ou do primeiro, se nenhum tiver); os outros têm de
    # concordar com ele
    source = next((m for m in models if columns[m] is not None), models[0])
    annotation = annotations[source]
    if 'label' not in annotation:
        raise ValueError(f'O csv de {source} não tem a coluna label')
    meta = pd.concat([variant_ids(annotation, source), annotation.drop(
        columns=['chromosome', 'start', 'end', 'ref', 'alt', 'distance'], errors='ignore')], axis=1)
    for model, other in annotations.items():
        for column, theirs in (('label', 'label'), ('match_group', 'match_group'), (columns[source], columns[model])):
            if column is not None and theirs is not None and column in meta and theirs in other:
                a, b = other[theirs].to_numpy(), meta[column].to_numpy()
                assert ((a == b) | (pd.isna(a) & pd.isna(b))).all(), f'{model}: coluna {theirs} diferente da de {source}'
    if columns[source] is None:
        if consequence_column is not None and consequence_column.lower() != 'none':
            raise ValueError(f'Nenhum dos csv tem a coluna {consequence_column}')
        meta['consequence'] = NO_CONSEQUENCE
        print(f'  sem consequence: todas as variantes na categoria "{NO_CONSEQUENCE}" (o gate só vê os vetores)')
    else:
        if columns[source] != 'consequence':
            meta = meta.drop(columns='consequence', errors='ignore').rename(columns={columns[source]: 'consequence'})
        meta['consequence'] = meta['consequence'].fillna('NA').astype(str)
        print(f'  consequence = coluna {columns[source]} do csv de {source}, '
              f'{meta["consequence"].nunique()} categorias')

    assert set(meta['label'].unique()) == {0, 1}, 'os labels têm de ser 0/1'
    for model in models:
        assert ref[model].shape[0] == alt[model].shape[0] == len(meta)
    return VariantData(meta=meta, ref=ref, alt=alt)


# ====================================================================== representação da variante

def variant_features(ref, alt, kind):
    '''
    Transforma (REF, ALT) num único vetor por variante.
      diff          : ALT - REF (o que muda com a mutação)
      diff+mean+cos : [ALT - REF, (ALT + REF) / 2, distância cosseno(REF, ALT)]
                      a média dá o "contexto" da sequência, o cosseno dá o tamanho da mudança num só número

    Anotações guardadas como REF com ALT = 0 (o CADD) já descrevem a variante: são usadas tal como estão, com
    qualquer `kind` (o ALT - REF seria só o sinal trocado, e a média e o cosseno não teriam informação).
    Os valores em falta ficam NaN e são preenchidos em cada fold (FoldPreprocessor).
    '''
    if kind not in ('diff', 'diff+mean+cos'):
        raise ValueError(f'VARIANT_FEATURES desconhecido: {kind}')
    if not alt.any():
        return ref.astype(np.float32)
    diff = alt - ref
    if kind == 'diff':
        return diff.astype(np.float32)
    if kind == 'diff+mean+cos':
        cos = 1 - (ref * alt).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(alt, axis=1) + 1e-8)
        return np.concatenate([diff, (alt + ref) / 2, cos[:, None]], axis=1).astype(np.float32)


def consequence_onehot(consequence):
    '''One-hot da consequence. As categorias são as que existem no dataset (por ordem alfabética).'''
    categories = sorted(pd.unique(consequence))
    codes = pd.Categorical(consequence, categories=categories).codes
    return np.eye(len(categories), dtype=np.float32)[codes], categories


# ====================================================================== folds

def cv_chromosomes(chrom):
    '''Cromossomas sem o prefixo chr (1, 2, ..., X), como os de --cv chrom nos scripts de métricas.'''
    return pd.Series(chrom).astype(str).str.replace(r'^chr', '', regex=True).to_numpy()


def outer_folds(y, chrom, cv_args):
    '''
    Validação cruzada exterior: exatamente os folds dos scripts de métricas e dos ensembles (cv_splits de
    bend/utils/metrics_utils.py), com a mesma ordem das variantes (a do pkl do primeiro modelo):

        stratified  --folds folds estratificados, baralhados com --seed
        chrom       leave-one-chromosome-out (TraitGym): um fold por cromossoma

    cv_args: um objeto com cv, folds e seed. Devolve [(nome do fold, treino, teste)], todos os métodos usam os
    mesmos folds.
    '''
    folds = [(str(name), np.sort(train), np.sort(test))
             for name, train, test in _metrics_utils().cv_splits(y, cv_chromosomes(chrom), cv_args)]
    if cv_args.cv == 'chrom':
        for _, train, test in folds:
            assert not set(chrom[train]) & set(chrom[test]), 'um cromossoma aparece no treino e no teste'
    assert np.array_equal(np.sort(np.concatenate([te for _, _, te in folds])), np.arange(len(y)))
    return folds


def inner_split(train_idx, chrom, y, n_splits=5):
    '''
    Validação interna (para o early stopping), tirada do treino e TAMBÉM por cromossoma: um dos n_splits grupos
    de cromossomas do treino vai para a validação. Devolve (fit_idx, val_idx), em índices globais.
    '''
    groups = chrom[train_idx]
    n_splits = min(n_splits, len(np.unique(groups)))
    for fit_pos, val_pos in GroupKFold(n_splits=n_splits).split(train_idx, y[train_idx], groups=groups):
        fit_idx, val_idx = train_idx[fit_pos], train_idx[val_pos]
        if len(np.unique(y[val_idx])) == 2 and len(np.unique(y[fit_idx])) == 2:
            assert not set(chrom[fit_idx]) & set(chrom[val_idx])
            return np.sort(fit_idx), np.sort(val_idx)
    raise ValueError('Não foi possível criar uma validação interna com as duas classes')


# ====================================================================== pré-processamento por fold

class FoldPreprocessor:
    '''
    Valores em falta, StandardScaler e PCA de UM modelo, ajustados SÓ nas variantes de treino de um fold.
    Depois de ajustado, aplica-se (transform) à validação e ao teste sem voltar a aprender nada com eles.
    n_pca = 0 desliga a PCA (só se normaliza).

    Os valores em falta (só as anotações do CADD os têm) passam a ser a média da coluna nas variantes de treino,
    como o SimpleImputer(strategy='mean') do TraitGym e o impute_fold de bend/utils/metrics_utils.py; uma coluna
    sem nenhum valor no treino fica a 0.
    '''

    def __init__(self, n_pca, seed):
        self.n_pca, self.seed = n_pca, seed
        self.pca = None

    def fit(self, X, fit_idx, forbidden_idx):
        # forbidden_idx = validação + teste: nunca podem ser usados para ajustar o scaler ou a PCA
        assert np.intersect1d(fit_idx, forbidden_idx).size == 0, 'o pré-processamento ia ver índices de teste/validação'
        self.fill = None
        if np.isnan(X).any():
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)  # média de uma coluna sem valores no treino
                mean = np.nanmean(X[fit_idx], axis=0)
            self.fill = np.where(np.isnan(mean), 0, mean).astype(X.dtype)
        X_fit = self.impute(X[fit_idx])
        self.scaler = StandardScaler().fit(X_fit)
        assert self.scaler.n_samples_seen_ == len(fit_idx)
        if self.n_pca > 0:
            Z = self.scaler.transform(X_fit)
            k = min(self.n_pca, *Z.shape)
            self.pca = PCA(n_components=k, svd_solver='randomized', random_state=self.seed).fit(Z)
            assert self.pca.n_samples_ == len(fit_idx)
        return self

    def impute(self, X):
        return X if self.fill is None else np.where(np.isnan(X), self.fill, X)

    def transform(self, X, idx):
        Z = self.scaler.transform(self.impute(X[idx]))
        if self.pca is not None:
            Z = self.pca.transform(Z)
        return Z.astype(np.float32)


@dataclass
class Split:
    '''Os dados de uma parte de um fold (treino, validação ou teste), prontos para a rede.'''
    idx: np.ndarray        # índices globais das variantes
    xs: list               # um array (n, D_m) por modelo, já normalizado/reduzido
    cons: np.ndarray       # one-hot da consequence, (n, C)
    y: np.ndarray          # labels, (n,)

    def subset_models(self, model_positions):
        '''A mesma split só com alguns modelos (para a ablação e os baselines de um só modelo).'''
        return Split(self.idx, [self.xs[i] for i in model_positions], self.cons, self.y)


def prepare_fold(feats, onehot, y, fit_idx, val_idx, test_idx, n_pca, seed):
    '''
    Ajusta um FoldPreprocessor por modelo em fit_idx e aplica-o a fit, val e test.
    feats: lista com um array (N, D_m) por modelo. Devolve (fit, val, test) como Split.
    '''
    # nenhuma variante de teste pode estar no treino ou na validação interna
    assert np.intersect1d(test_idx, fit_idx).size == 0, 'há variantes de teste no treino'
    assert np.intersect1d(test_idx, val_idx).size == 0, 'há variantes de teste na validação interna'
    assert np.intersect1d(fit_idx, val_idx).size == 0, 'há variantes de validação no treino'
    forbidden = np.concatenate([val_idx, test_idx])

    preps = [FoldPreprocessor(n_pca, seed).fit(X, fit_idx, forbidden) for X in feats]
    make = lambda idx: Split(idx, [p.transform(X, idx) for p, X in zip(preps, feats)], onehot[idx], y[idx])
    return make(fit_idx), make(val_idx), make(test_idx)


# ====================================================================== dados sintéticos

def make_synthetic(seed=0, n=3000, n_chrom=20, dim=32, pos_rate=0.15, signal=2.0):
    '''
    Dados falsos para verificar que a gated fusion faz o que deve, com 3 "modelos" e 3 consequences:
      - modelo A: só é informativo em variantes "splice";
      - modelo B: só é informativo nas restantes ("promoter" e "distal");
      - modelo C: é sempre ruído.
    Num modelo informativo, os positivos têm ALT - REF deslocado `signal` unidades numa direção u.
    Num modelo NÃO informativo, esse deslocamento também aparece, com a mesma frequência, mas ao acaso
    (independente do label). Assim, o modelo parece ter sinal, mas engana, e uma média simples dos modelos
    mistura sinal com ruído. Um bom gate deve aprender a ignorar A fora de splice e B em splice.
    '''
    rng = np.random.default_rng(seed)
    consequence = rng.choice(['splice', 'promoter', 'distal'], size=n)
    y = (rng.random(n) < pos_rate).astype(int)
    chrom = np.array([f'chr{k}' for k in rng.integers(1, n_chrom + 1, size=n)])

    informative = {'A': consequence == 'splice', 'B': consequence != 'splice', 'C': np.zeros(n, bool)}
    ref, alt = {}, {}
    for model, is_informative in informative.items():
        u = rng.normal(size=dim)
        u /= np.linalg.norm(u)
        fake_label = (rng.random(n) < pos_rate).astype(int)          # "sinal" falso, sem relação com y
        shift = np.where(is_informative, y, fake_label) * signal
        r = rng.normal(size=(n, dim)).astype(np.float32)
        delta = 0.5 * rng.normal(size=(n, dim)) + shift[:, None] * u
        ref[model], alt[model] = r, (r + delta).astype(np.float32)

    meta = pd.DataFrame({'chrom': chrom, 'pos': np.arange(1, n + 1), 'ref': 'N', 'alt': 'N', 'label': y,
                         'consequence': consequence, 'match_group': ''})
    return VariantData(meta=meta, ref=ref, alt=alt)
