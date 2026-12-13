'''
train.py: o TREINO de uma rede e as métricas.

- Loss: BCEWithLogitsLoss com pos_weight = n_negativos / n_positivos (do treino), para compensar haver muito
  menos positivos do que negativos (no TraitGym, 1 positivo para 9 negativos).
- Otimizador: AdamW.
- Early stopping: depois de cada época mede-se a AUPRC na validação interna. Guarda-se o estado da melhor
  época e para-se quando passam `patience` épocas sem melhorar. No fim, a rede volta ao melhor estado.
'''
import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from model import weights_entropy


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 128
    max_epochs: int = 300
    patience: int = 15
    entropy_reg: float = 0.0
    seed: int = 42
    device: str = 'cpu'


def seed_everything(seed):
    '''Seeds fixas: o mesmo comando dá sempre os mesmos resultados.'''
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_device(split, device):
    xs = [torch.as_tensor(x, device=device) for x in split.xs]
    return xs, torch.as_tensor(split.cons, device=device), torch.as_tensor(split.y, device=device)


@torch.no_grad()
def predict(model, split, device, batch_size=2048):
    '''Previsões em modo de avaliação (sem dropout nem modality dropout): logits, pesos w e g por variante.'''
    model.eval()
    xs, cons, _ = to_device(split, device)
    outs = {'logit': [], 'w': [], 'g': []}
    for i in range(0, len(cons), batch_size):
        out = model([x[i:i + batch_size] for x in xs], cons[i:i + batch_size])
        for k in outs:
            if out[k] is not None:
                outs[k].append(out[k].cpu())
    return {k: (torch.cat(v).numpy() if v else None) for k, v in outs.items()}


def train_model(model, fit, val, tc, desc=None):
    '''
    Treina `model` em `fit`, com early stopping pela AUPRC em `val`. Devolve (modelo no melhor estado, info).
    '''
    seed_everything(tc.seed)
    model.to(tc.device)
    xs, cons, y = to_device(fit, tc.device)
    n_pos = float(fit.y.sum())
    pos_weight = torch.tensor((len(fit.y) - n_pos) / n_pos, device=tc.device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    weight_fn = getattr(model, 'weight_fn', None)

    best_auprc, best_state, best_epoch, wait = -np.inf, None, 0, 0
    for epoch in range(1, tc.max_epochs + 1):
        model.train()
        perm = torch.randperm(len(y), device=tc.device)
        for i in range(0, len(y), tc.batch_size):
            b = perm[i:i + tc.batch_size]
            out = model([x[b] for x in xs], cons[b])
            loss = loss_fn(out['logit'], y[b])
            # Regularização de entropia. SINAL: subtrai-se a entropia, por isso minimizar a loss AUMENTA a
            # entropia. Com ENTROPY_REG > 0, a rede é empurrada para pesos mais equilibrados entre modelos,
            # em vez de pôr tudo num só.
            if tc.entropy_reg > 0 and out['w_full'] is not None and weight_fn != 'fixed':
                loss = loss - tc.entropy_reg * weights_entropy(out['w_full'], weight_fn)
            opt.zero_grad()
            loss.backward()
            opt.step()

        val_auprc = average_precision_score(val.y, predict(model, val, tc.device)['logit'])
        if val_auprc > best_auprc + 1e-6:
            best_auprc, best_epoch, wait = val_auprc, epoch, 0
            best_state = copy.deepcopy(model.state_dict())   # o melhor estado até agora
        else:
            wait += 1
            if wait >= tc.patience:
                break

    model.load_state_dict(best_state)
    if desc:
        print(f'    {desc:28s} melhor época {best_epoch:3d}/{epoch:3d} | AUPRC val = {best_auprc:.4f}')
    return model, {'best_epoch': best_epoch, 'epochs_run': epoch, 'val_auprc': best_auprc}


def metrics(y, score, fold_of):
    '''
    AUPRC e AUROC: (1) sobre as previsões out-of-fold de TODOS os folds juntas ("pooled") e
    (2) em cada fold separadamente, com média ± desvio padrão.
    '''
    per_fold = []
    for k in np.unique(fold_of):
        sel = fold_of == k
        per_fold.append({'fold': int(k), 'n': int(sel.sum()), 'n_pos': int(y[sel].sum()),
                         'AUPRC': float(average_precision_score(y[sel], score[sel])),
                         'AUROC': float(roc_auc_score(y[sel], score[sel]))})
    auprc = [f['AUPRC'] for f in per_fold]
    auroc = [f['AUROC'] for f in per_fold]
    return {'pooled': {'AUPRC': float(average_precision_score(y, score)), 'AUROC': float(roc_auc_score(y, score))},
            'fold_mean': {'AUPRC': float(np.mean(auprc)), 'AUROC': float(np.mean(auroc))},
            'fold_std': {'AUPRC': float(np.std(auprc)), 'AUROC': float(np.std(auroc))},
            'per_fold': per_fold}
