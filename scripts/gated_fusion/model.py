'''
model.py: as redes neuronais.

Notação: M = número de modelos, d = dimensão comum, B = tamanho do batch, C = número de consequences.

A gated fusion tem quatro peças:

    x_1 ──Tradutor_1──> h_1 ─┐
    x_2 ──Tradutor_2──> h_2 ─┼──> H (B, M, d) ──> Gate ──> pesos w (B, M)
    ...                      │                           │
    x_M ──Tradutor_M──> h_M ─┘                           v
                                    Mistura: h = Σ_m w_m · h_m  (B, d) ──> Classificador ──> logit

1. Tradutor (um por modelo): cada modelo tem embeddings de tamanho diferente (D_m). O tradutor põe-nos todos
   no mesmo "idioma": um vetor h_m de tamanho d.
2. Gate: uma rede pequena que olha para a variante (os vetores h_m e/ou a consequence) e decide quanto
   confiar em cada modelo para ESTA variante.
3. Mistura: a soma pesada dos h_m com os pesos do gate.
4. Classificador: transforma o vetor misturado num logit (score antes da sigmoid).
'''
import torch
import torch.nn as nn

MASKED = -1e9  # logit do gate de um modelo escondido: depois do softmax, o peso dele fica 0


class Translator(nn.Module):
    '''Tradutor de um modelo: LayerNorm(D_m) -> Linear(D_m, d) -> GELU -> Dropout. (B, D_m) -> (B, d)'''

    def __init__(self, d_in, d, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Classifier(nn.Module):
    '''Classificador final: LayerNorm -> Linear(d_in, d) -> GELU -> Dropout -> Linear(d, 1). (B, d_in) -> (B,)'''

    def __init__(self, d_in, d, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d, 1))

    def forward(self, h):
        return self.net(h).squeeze(1)


class SmallMLP(nn.Module):
    '''
    MLP do gate: Linear(entrada, d) -> GELU -> Linear(d, saída).
    A última camada começa com pesos 0 e bias `init_bias`. Assim, no início, a saída é igual a `init_bias`
    para TODAS as variantes, qualquer que seja a entrada ("inicialização neutra"):
      - softmax com bias 0  -> w = 1/M (todos os modelos com o mesmo peso)
      - sigmoid com bias 0  -> w = 0.5
      - g do residual, bias -4 -> g = sigmoid(-4) ≈ 0.02 (quase só o modelo base)
    '''

    def __init__(self, d_in, d_hidden, d_out, init_bias=0.0):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU())
        self.last = nn.Linear(d_hidden, d_out)
        nn.init.zeros_(self.last.weight)
        nn.init.constant_(self.last.bias, init_bias)

    def forward(self, x):
        return self.last(self.hidden(x))


def modality_mask(B, M, p, training, device, always_keep=None):
    '''
    Modality dropout: no TREINO, esconde cada modelo de cada variante com probabilidade p, para a rede não
    ficar dependente de um só modelo. Garante que fica pelo menos 1 modelo visível por variante.
    Devolve uma máscara (B, M): 1 = visível, 0 = escondido. Fora do treino (ou com p = 0) é tudo 1.
    always_keep: índice de um modelo que nunca é escondido (o modelo base da versão 5B).
    '''
    mask = torch.ones(B, M, device=device)
    if not training or p <= 0 or M == 1:
        return mask
    mask = (torch.rand(B, M, device=device) >= p).float()
    if always_keep is not None:
        mask[:, always_keep] = 1
    empty = mask.sum(1) == 0
    if empty.any():  # variantes com todos os modelos escondidos: voltar a mostrar um, ao acaso
        chosen = torch.randint(0, M, (int(empty.sum()),), device=device)
        mask[empty.nonzero(as_tuple=True)[0], chosen] = 1
    return mask


def translate(translators, xs, p, training, always_keep=None):
    '''
    Passos comuns à gated fusion e à concatenação: traduz cada modelo para o espaço comum, empilha
    (H com forma (B, M, d)) e aplica o modality dropout (os modelos escondidos ficam com o vetor a zero).
    Devolve (H, visible), em que visible é a máscara (B, M) de modelos visíveis.
    '''
    H = torch.stack([t(x) for t, x in zip(translators, xs)], dim=1)
    B, M = H.shape[:2]
    visible = modality_mask(B, M, p, training, H.device, always_keep=always_keep)
    return H * visible[:, :, None], visible


def keep_top_k(a, k):
    '''Mixture of Experts: ao longo dos modelos (dim 1), mantém só os k maiores logits; os outros passam a -inf.'''
    top = a.topk(k, dim=1).indices
    keep = torch.zeros_like(a, dtype=torch.bool).scatter(1, top, True)
    return a.masked_fill(~keep, float('-inf'))


def weights_entropy(w, weight_fn):
    '''
    Entropia média dos pesos ao longo dos modelos (dim 1). É alta quando os pesos estão espalhados por vários
    modelos e baixa quando estão concentrados num só. Com sigmoid, os pesos não somam 1, por isso são primeiro
    normalizados para uma distribuição: p_m = w_m / Σ w.
    '''
    p = w if weight_fn in ('softmax', 'fixed') else w / (w.sum(1, keepdim=True) + 1e-8)
    return -(p * torch.log(p + 1e-8)).sum(1).mean()


class GatedFusionNet(nn.Module):
    '''
    A gated fusion, com todas as versões da CONFIGURAÇÃO:

      weight_fn       'softmax' (pesos somam 1) | 'sigmoid' (peso independente 0-1) |
                      'fixed' (sem gate, w = 1/M: é o baseline "média")
      granularity     'model' (1 peso por modelo) | 'dim' (1 peso por modelo e por posição do vetor)
      gate_input      'vectors+consequence' | 'consequence' | 'vectors'
      fusion_level    'vectors' (mistura os h_m) | 'scores' (cada modelo dá um score s_m, mistura-se os scores)
      base_idx        None | posição do modelo base (gated residual: h = h_base + g · mistura_dos_outros)
      top_k           None | k (só os k maiores pesos contam)
      modality_dropout probabilidade de esconder cada modelo no treino
    '''

    def __init__(self, in_dims, n_cons, d=64, dropout=0.1, weight_fn='softmax', granularity='model',
                 gate_input='vectors+consequence', fusion_level='vectors', base_idx=None, top_k=None,
                 modality_dropout=0.0):
        super().__init__()
        self.M, self.d, self.C = len(in_dims), d, n_cons
        self.weight_fn, self.granularity, self.gate_input = weight_fn, granularity, gate_input
        self.fusion_level, self.base_idx, self.top_k = fusion_level, base_idx, top_k
        self.modality_dropout = modality_dropout
        if fusion_level == 'scores' and granularity == 'dim':
            raise ValueError('FUSION_LEVEL="scores" só tem um número por modelo: use GATE_GRANULARITY="model"')
        if base_idx is not None and self.M < 2:
            raise ValueError('O gated residual (BASE_MODEL) precisa de pelo menos 2 modelos')

        # os modelos que entram na mistura gated: todos, ou todos menos o base (versão 5B)
        self.mix_idx = [m for m in range(self.M) if m != base_idx]
        self.K = len(self.mix_idx)
        if top_k is not None and not 1 <= top_k <= self.K:
            raise ValueError(f'TOP_K tem de estar entre 1 e {self.K}')

        # 1. tradutores: um por modelo
        self.translators = nn.ModuleList([Translator(D, d, dropout) for D in in_dims])

        # 2. gate (não existe no baseline "fixed")
        gate_in = {'vectors+consequence': self.M * d + n_cons, 'consequence': n_cons, 'vectors': self.M * d}[gate_input]
        n_out = self.K * (d if granularity == 'dim' else 1)
        if weight_fn != 'fixed':
            self.gate = SmallMLP(gate_in, d, n_out, init_bias=0.0)  # softmax -> 1/K ; sigmoid -> 0.5
        if base_idx is not None:
            self.g_gate = SmallMLP(gate_in, d, 1, init_bias=-4.0)  # g ≈ 0.02 no início

        # 4. classificador (vectors) ou uma cabeça Linear(d, 1) por modelo (scores)
        if fusion_level == 'vectors':
            self.classifier = Classifier(d, d, dropout)
        else:
            self.heads = nn.ModuleList([nn.Linear(d, 1) for _ in range(self.M)])

    def _gate_features(self, H, cons):
        '''O que entra no gate: H achatado (B, M·d), a consequence one-hot (B, C), ou os dois juntos.'''
        if self.gate_input == 'consequence':
            return cons
        flat = H.flatten(1)
        return flat if self.gate_input == 'vectors' else torch.cat([flat, cons], dim=1)

    def _weights(self, gate_x, visible, B):
        '''Logits do gate -> pesos w, com máscara de modelos escondidos e top-k. (B, K) ou (B, K, d).'''
        shape = (B, self.K, self.d) if self.granularity == 'dim' else (B, self.K)
        if self.weight_fn == 'fixed':
            a = torch.zeros(shape, device=visible.device)       # todos iguais -> softmax dá 1/K
        else:
            a = self.gate(gate_x).view(shape)
        mask = visible[:, self.mix_idx]
        if self.granularity == 'dim':
            mask = mask[:, :, None]
        a = a.masked_fill(mask == 0, MASKED)                    # modelo escondido -> peso 0
        if self.top_k is not None:
            a = keep_top_k(a, self.top_k)
        if self.weight_fn in ('softmax', 'fixed'):
            w = torch.softmax(a, dim=1)                         # normaliza ao longo dos modelos
            assert torch.allclose(w.sum(1), torch.ones_like(w.sum(1)), atol=1e-4), 'os pesos não somam 1'
        else:
            w = torch.sigmoid(a)                                # cada peso entre 0 e 1, sem normalizar
        return w

    def forward(self, xs, cons):
        B = cons.shape[0]
        assert len(xs) == self.M

        # 1. traduzir cada modelo para o espaço comum, empilhar e aplicar o modality dropout
        H, visible = translate(self.translators, xs, self.modality_dropout, self.training, always_keep=self.base_idx)
        assert H.shape == (B, self.M, self.d), H.shape

        # 2. gate -> pesos
        gate_x = self._gate_features(H, cons)
        w = self._weights(gate_x, visible, B)
        g = torch.sigmoid(self.g_gate(gate_x)).squeeze(1) if self.base_idx is not None else None

        # 3. mistura + 4. classificador
        H_mix = H[:, self.mix_idx]                                          # (B, K, d)
        if self.fusion_level == 'vectors':
            if self.granularity == 'model':
                assert w.shape == (B, self.K)
                h = torch.einsum('bm,bmd->bd', w, H_mix)                   # h = Σ_m w_m · h_m
            else:
                assert w.shape == (B, self.K, self.d)
                h = (w * H_mix).sum(1)                                     # h[k] = Σ_m w_m[k] · h_m[k]
            if self.base_idx is not None:
                h = H[:, self.base_idx] + g[:, None] * h                   # gated residual
            assert h.shape == (B, self.d)
            logit = self.classifier(h)
        else:
            s = torch.cat([head(H[:, m]) for m, head in enumerate(self.heads)], dim=1)   # (B, M): score de cada modelo
            logit = (w * s[:, self.mix_idx]).sum(1)                                     # Σ_m w_m · s_m
            if self.base_idx is not None:
                logit = s[:, self.base_idx] + g * logit
        assert logit.shape == (B,)

        # para reportar: um peso por modelo (na versão 'dim', a média sobre as d posições)
        w_report = w.mean(-1) if self.granularity == 'dim' else w
        return {'logit': logit, 'w': w_report, 'w_full': w, 'g': g}

    @torch.no_grad()
    def consequence_table(self):
        '''
        Versão 3A (o gate só vê a consequence): os pesos aprendidos para cada tipo de variante, ou seja, a tabela
        (C, K) que o gate aprendeu. Devolve (w, g), com g = None se não houver modelo base.
        '''
        assert self.gate_input == 'consequence'
        was_training = self.training
        self.eval()
        eye = torch.eye(self.C, device=next(self.parameters()).device)
        visible = torch.ones(self.C, self.M, device=eye.device)
        w = self._weights(eye, visible, self.C)
        w = w.mean(-1) if self.granularity == 'dim' else w
        g = torch.sigmoid(self.g_gate(eye)).squeeze(1) if self.base_idx is not None else None
        self.train(was_training)
        return w, g


class ConcatNet(nn.Module):
    '''
    Baseline "concatenação": os mesmos tradutores, mas em vez de um gate junta-se os M vetores lado a lado
    (B, M·d) e usa-se o mesmo classificador (só a primeira camada fica maior). Também usa modality dropout.
    '''

    def __init__(self, in_dims, n_cons, d=64, dropout=0.1, modality_dropout=0.0):
        super().__init__()
        self.M, self.d, self.modality_dropout = len(in_dims), d, modality_dropout
        self.translators = nn.ModuleList([Translator(D, d, dropout) for D in in_dims])
        self.classifier = Classifier(self.M * d, d, dropout)

    def forward(self, xs, cons):
        H, _ = translate(self.translators, xs, self.modality_dropout, self.training)
        assert H.shape == (cons.shape[0], self.M, self.d)
        logit = self.classifier(H.flatten(1))
        return {'logit': logit, 'w': None, 'w_full': None, 'g': None}
