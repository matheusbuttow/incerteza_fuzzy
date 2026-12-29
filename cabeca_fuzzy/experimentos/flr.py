"""Regressão logística fuzzy (FLR) como detector do erro da rede, nas mesmas 21 entradas.

Duas famílias da literatura, adaptadas a rótulos 0/1 nítidos (erro da rede ou não):

flr_tk  Possibilística (Tanaka et al. 1982; Pourahmad, Ayatollahi & Taheri 2011): coeficientes triangulares simétricos
        (centro a_j, espalhamento c_j >= 0), saída = log das "chances possibilísticas" w_i = ln(mu_i / (1 - mu_i)).
        Programa linear: minimiza a vagueza total sum_i c'|x_i| sujeita a que o número fuzzy previsto contenha w_i
        no nível h. Como o rótulo é nítido, mu_i = 1 - eps para erro e eps para acerto.
flr_ls  Mínimos quadrados fuzzy (Diamond 1988; Pourahmad et al. 2011b; Namdari et al. 2015 usa a versão L1):
        saída triangular (w_i, espalhamento e), minimiza a distância de Diamond entre o previsto e o observado,
        com penalização ridge (lam) para não explodir com poucos exemplos.

Risco para a recusa: o valor esperado do número fuzzy previsto (Dubois e Prade), que no caso simétrico é o centro.
Variantes "_sup": centro + espalhamento (o limite superior da possibilidade de erro), que dá peso à vagueza.
eps, h e lam são escolhidos por validação cruzada no conjunto limpo (AUROC), como nos outros métodos.
"""
import numpy as np
from scipy.optimize import linprog
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score


def _logit(y, eps):
    if np.ndim(y) == 2:                                         # rótulo fuzzy já dado: coluna 1 é mu
        mu = np.clip(y[:, 1], eps, 1 - eps)
    else:
        mu = np.where(y == 1, 1 - eps, eps)
    return np.log(mu / (1 - mu))


def rotulo_keller(X, y, k=7):
    """Rótulos fuzzy de Keller, Gray & Givens (1985): mu = 0,51 + 0,49 f se o exemplo é erro, 0,49 f se não,
    com f a fração de erros entre os k vizinhos (sem ele mesmo) no conjunto limpo. Devolve [y, mu]."""
    from sklearn.neighbors import NearestNeighbors
    k = min(k, len(X) - 1)
    idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    f = y[idx].mean(1)
    return np.column_stack([y, np.where(y == 1, 0.51 + 0.49 * f, 0.49 * f)])


def _comx(X):
    return np.column_stack([np.ones(len(X)), X])


def ajustar_tanaka(X, y, eps=0.1, h=0.0):
    Z = _comx(X); A = np.abs(Z); n, p = Z.shape; w = _logit(y, eps)
    # variáveis: a (p, livres), c (p, >= 0)
    custo = np.concatenate([np.zeros(p), A.sum(0)])
    k = 1 - h
    # a'z + k c'|z| >= w   ->  -a'z - k c'|z| <= -w ;   a'z - k c'|z| <= w
    Aub = np.vstack([np.hstack([-Z, -k * A]), np.hstack([Z, -k * A])])
    bub = np.concatenate([-w, w])
    lim = [(None, None)] * p + [(0, None)] * p
    r = linprog(custo, A_ub=Aub, b_ub=bub, bounds=lim, method="highs")
    if not r.success:
        raise RuntimeError(r.message)
    return r.x[:p], r.x[p:]


def ajustar_ls(X, y, eps=0.1, e=1.0, lam=1.0):
    """Distância de Diamond com coeficientes simétricos (a, c) e saída (w, e, e):
    d^2 = (w - a'z)^2 + ((w - e) - (a'z - c'|z|))^2 + ((w + e) - (a'z + c'|z|))^2
        = 3 (w - a'z)^2 + 2 (e - c'|z|)^2   -> centro por ridge, espalhamento por mínimos quadrados não negativos."""
    from scipy.optimize import nnls
    Z = _comx(X); A = np.abs(Z); p = Z.shape[1]; w = _logit(y, eps)
    R = lam * np.eye(p); R[0, 0] = 0
    a = np.linalg.solve(Z.T @ Z + R, Z.T @ w)
    c, _ = nnls(A, np.full(len(X), e))
    return a, c


def prever(a, c, X):
    Z = _comx(X)
    return Z @ a, np.abs(Z) @ c


def _cv(ajuste, grade, X, y, seed, sup, keller=False):
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    melhor = None
    for g in grade:
        aucs = []
        for tr, va in cv.split(X, y):
            try:
                alvo = rotulo_keller(X[tr], y[tr]) if keller else y[tr]
                a, c = ajuste(X[tr], alvo, **g)
            except Exception:
                aucs = []; break
            m, s = prever(a, c, X[va])
            if len(np.unique(y[va])) == 2:
                aucs.append(roc_auc_score(y[va], m + s if sup else m))
        v = np.mean(aucs) if aucs else -np.inf
        if melhor is None or v > melhor[0]:
            melhor = (v, g)
    return melhor[1]


GRADE_TK = [dict(eps=e, h=h) for e in (0.05, 0.2) for h in (0.0, 0.5)]
GRADE_LS = [dict(eps=e, lam=l) for e in (0.05, 0.2) for l in (0.1, 1.0, 10.0)]


def risco(metodo, Xtr, ytr, Xte, seed):
    """metodo em flr_tk, flr_tk_sup, flr_ls. Devolve (risco, número de coeficientes não nulos, idem do espalhamento)."""
    sup = metodo.endswith("_sup"); kel = "_k" in metodo         # _k: rótulos fuzzy de Keller no lugar dos nítidos
    alvo = rotulo_keller(Xtr, ytr) if kel else ytr
    if metodo.startswith("flr_tk"):
        g = _cv(ajustar_tanaka, GRADE_TK, Xtr, ytr, seed, sup, kel); a, c = ajustar_tanaka(Xtr, alvo, **g)
    else:
        g = _cv(ajustar_ls, GRADE_LS, Xtr, ytr, seed, sup, kel); a, c = ajustar_ls(Xtr, alvo, **g)
    m, s = prever(a, c, Xte)
    return (m + s if sup else m), int((np.abs(a[1:]) > 1e-9).sum()), int((c > 1e-9).sum())
