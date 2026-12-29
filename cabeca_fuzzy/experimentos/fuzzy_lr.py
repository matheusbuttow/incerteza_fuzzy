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


def _grade(tipo, d=21):
    vs = [v for v in VARS if VARS[v] < d]
    if tipo == "lr_rcv":
        return [dict(tipo="lr", s=0.0)]
    if tipo == "gamfz":
        return [dict(tipo="gamfz", s=s) for s in ESCALAS]
    return [dict(tipo=tipo, s=0.0)] + [dict(tipo=tipo, s=s, v=v) for v in vs for s in ESCALAS[1:]]


def erro_vizinhos(Xtr, etr, Xte, k=10, m=2.0):
    """kNN fuzzy de Keller, Gray & Givens (1985) para a classe 'erro', no espaço das 21 entradas padronizadas:
    u(x) = sum_j e_j d_j^(-2/(m-1)) / sum_j d_j^(-2/(m-1)) sobre os k vizinhos limpos. No treino, deixa o próprio
    exemplo de fora. Devolve (u_treino, u_teste) em [0, 1]."""
    from sklearn.neighbors import NearestNeighbors
    esc = StandardScaler().fit(Xtr); A, B = esc.transform(Xtr), esc.transform(Xte)
    k = min(k, len(A) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(A)

    def u(d, i):
        w = 1.0 / np.maximum(d, 1e-9) ** (2 / (m - 1))
        return (w * etr[i]).sum(1) / w.sum(1)
    d, i = nn.kneighbors(A); utr = u(d[:, 1:], i[:, 1:])
    d, i = nn.kneighbors(B, n_neighbors=k); ute = u(d, i)
    return utr, ute


VARS["erro_vizinhos"] = 21


def ajustar(tipo, Xtr, ytr, Xte, seed, reps=2):
    cv = RepeatedStratifiedKFold(n_splits=3, n_repeats=reps, random_state=seed)
    dobras = list(cv.split(Xtr, ytr))
    melhor = None
    for g in _grade(tipo, Xtr.shape[1]):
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


# ---------------------------------------------------------------- correção fuzzy em cima do ensemble (offset)
def _logistica_offset(Z, y, o, C, w0=None):
    """Logística com termo fixo o (offset) e penalização L2 1/(2C)|w|^2 (intercepto livre). L-BFGS."""
    from scipy.optimize import minimize
    n, p = Z.shape

    def f(t):
        b, w = t[0], t[1:]
        eta = o + b + Z @ w
        ll = np.logaddexp(0, eta) - y * eta
        g = 1 / (1 + np.exp(-eta)) - y
        return ll.sum() + 0.5 / C * (w @ w), np.concatenate([[g.sum()], Z.T @ g + w / C])
    t0 = np.zeros(p + 1) if w0 is None else w0
    return minimize(f, t0, jac=True, method="L-BFGS-B", options=dict(maxiter=500)).x


def ajustar_offset(tipo, Xtr, ytr, Xte, rtr, rte, seed, reps=1):
    """Parte do risco do ensemble profundo (logit de rtr/rte) e aprende só a correção: logit = logit(r_ens) + b + w' phi(x),
    phi = entradas padronizadas ('lr'), TSK de 2 regras ('tsk2') ou termos fuzzy aditivos ('gamfz'). C muito pequeno
    deixa w ~ 0, e o risco ordena os exemplos como o ensemble sozinho."""
    lg = lambda r: np.log(np.clip(r, 1e-4, 1 - 1e-4) / (1 - np.clip(r, 1e-4, 1 - 1e-4)))
    otr, ote = lg(rtr), lg(rte)
    cv = RepeatedStratifiedKFold(n_splits=3, n_repeats=reps, random_state=seed)
    dobras = list(cv.split(Xtr, ytr))
    grade = [dict(tipo="lr", s=0.0)] if tipo == "lr" else [g for g in _grade(tipo, Xtr.shape[1]) if g["s"] > 0] + [dict(tipo="lr", s=0.0)]
    melhor = None
    for g in grade:
        for C in [1e-4] + CS:
            ll = []
            for tr, va in dobras:
                b = Base(**g).fit(Xtr[tr]); Z = b(Xtr[tr])
                t = _logistica_offset(Z, ytr[tr], otr[tr], C)
                eta = ote_va = otr[va] + t[0] + b(Xtr[va]) @ t[1:]
                ll.append(log_loss(ytr[va], 1 / (1 + np.exp(-eta)), labels=[0, 1]))
            if melhor is None or np.mean(ll) < melhor[0] - 1e-12:
                melhor = (np.mean(ll), g, C)
    _, g, C = melhor
    b = Base(**g).fit(Xtr)
    t = _logistica_offset(b(Xtr), ytr, otr, C)
    return 1 / (1 + np.exp(-(ote + t[0] + b(Xte) @ t[1:]))), g, C, t
