"""Sistemas fuzzy ajustados como logística convexa, que contêm a logística como caso particular.

Um TSK de primeira ordem com antecedentes fixos é linear nos parâmetros dos consequentes: o logit é
sum_r mu_r(x) (a_r' z). Com pertinências fixas, ajustar os consequentes é uma logística com atributos mu_r(x) z.
Por isso dá para treinar a base de regras com o mesmo otimizador convexo da logística, sem descida de gradiente
não convexa (que é o que deixa a v9-z um pouco abaixo da logística).

Métodos (todos com padronização, penalização L2 e C escolhido por log-loss em validação cruzada no conjunto limpo):
  lr_rcv   controle: a mesma logística da linha de base, mas com a validação repetida usada abaixo (2 x 3 dobras).
  gamfz    modelo fuzzy aditivo: logit = a'z + s * sum_j sum_t w_jt mu_t(x_j), termos baixa/média/alta de cada entrada
           ("SE x_j é alta ENTÃO soma w"). s em {0, 0,25, 0,5, 1} encolhe os termos fuzzy; s = 0 é a logística.
  tsk2     TSK de 2 regras na variável v (margem, entropia ou vizinhos limpos, escolhida pela validação):
           SE v é baixa ENTÃO logit = a_1' z;  SE v é alta ENTÃO logit = a_2' z, com mu_baixa = 1 - v, mu_alta = v.
           Escrito como a'z + s (v - 1/2) d'z; s = 0 é a logística.
  tsk3     igual, com 3 regras (baixa/média/alta em Bernstein: (1-v)^2, 2v(1-v), v^2).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss

CS = [0.001, 0.01, 0.1, 1, 10, 100]
ESCALAS = [0.0, 0.25, 0.5, 1.0]
VARS = {"margem": 18, "entropia": 19, "vizinhos": 20}         # posições em seletiva.NOMES_ENTRADAS


def _graus(X):
    X = np.clip(X, 0, 1)
    return np.concatenate([(1 - X) ** 2, 4 * X * (1 - X), X ** 2], 1)


class Base:
    """Transforma X (percentis 0..1) nos atributos do modelo; o escalonador é ajustado só no treino."""

    def __init__(self, tipo, s, v=None):
        self.tipo, self.s, self.v = tipo, s, v

    def fit(self, X):
        self.e1 = StandardScaler().fit(X)
        if self.tipo == "gamfz":
            G = _graus(X); self.mg = G.mean(0); self.sg = G.std(0) + 1e-9
        return self

    def __call__(self, X):
        z = self.e1.transform(X)
        if self.tipo in ("lr", ) or self.s == 0:
            return z
        if self.tipo == "gamfz":
            return np.hstack([z, self.s * (_graus(X) - self.mg) / self.sg])
        v = np.clip(X[:, VARS[self.v]], 0, 1)[:, None]
        if self.tipo == "tsk2":
            return np.hstack([z, self.s * (v - 0.5) * 2 * z])
        # tsk3: base de Bernstein centrada na regra média
        return np.hstack([z, self.s * ((1 - v) ** 2 - 0.25) * 4 * z, self.s * (v ** 2 - 0.25) * 4 * z])


def _grade(tipo):
    if tipo == "lr_rcv":
        return [dict(tipo="lr", s=0.0)]
    if tipo == "gamfz":
        return [dict(tipo="gamfz", s=s) for s in ESCALAS]
    return [dict(tipo=tipo, s=0.0)] + [dict(tipo=tipo, s=s, v=v) for v in VARS for s in ESCALAS[1:]]


def ajustar(tipo, Xtr, ytr, Xte, seed, reps=2):
    cv = RepeatedStratifiedKFold(n_splits=3, n_repeats=reps, random_state=seed)
    dobras = list(cv.split(Xtr, ytr))
    melhor = None
    for g in _grade(tipo):
        for C in CS:
            ll = []
            for tr, va in dobras:
                b = Base(**g).fit(Xtr[tr])
                m = LogisticRegression(C=C, solver="newton-cholesky", max_iter=300).fit(b(Xtr[tr]), ytr[tr])
                ll.append(log_loss(ytr[va], m.predict_proba(b(Xtr[va]))[:, 1], labels=[0, 1]))
            if melhor is None or np.mean(ll) < melhor[0] - 1e-12:
                melhor = (np.mean(ll), g, C)
    _, g, C = melhor
    b = Base(**g).fit(Xtr)
    m = LogisticRegression(C=C, solver="newton-cholesky", max_iter=300).fit(b(Xtr), ytr)
    return m.predict_proba(b(Xte))[:, 1], g, C, m
