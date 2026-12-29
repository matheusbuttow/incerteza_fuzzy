"""Agente B: detector de erro fuzzy com POUCAS regras LEGÍVEIS e vocabulário linguístico FIXO.

Cada uma das 21 entradas (percentis do conjunto limpo, em [0, 1]) tem 3 conjuntos fixos: baixa / média / alta.
  tri : triangulares (partição de Ruspini): baixa = max(0, 1-2x), média = max(0, 1-|2x-1|), alta = max(0, 2x-1)
  bern: suaves (Bernstein): baixa = (1-x)^2, média = 4x(1-x), alta = x^2  (nunca zero no interior -> menos empates)
Uma regra é a conjunção (t-norma produto ou mínimo) de 1 a `max_ant` pares (entrada, rótulo).

Dois modelos de saída:
  tsk0 : ordem 0 normalizado, com uma regra padrão de disparo constante d:
         risco(x) = (d * a_0 + sum_l f_l(x) a_l) / (d + sum_l f_l(x)),   a_l em [0, 1] (probabilidade de erro)
         consequentes por máxima verossimilhança (EM exato para esta mistura; problema côncavo) com prior Beta
         (alpha pseudo-contagens na taxa de erro do conjunto limpo).
  logit: logit(risco) = b + sum_l w_l f_l(x)   (logística L2 nas forças de disparo; w_l > 0 = regra que aumenta o risco)

Seleção gulosa SÓ no conjunto limpo (Xtr, etr), por log-verossimilhança em validação cruzada estratificada repetida:
  fase 1: adiciona L regras de 1 antecedente, uma por vez, a que mais melhora a LL de validação;
  fase 2: estende uma regra por um antecedente (entrada ainda não usada nela) enquanto a LL de validação melhorar > tol.
Depois ajusta os consequentes em todo o conjunto limpo e calcula o risco no teste.

    python agente_B.py rodar   # todas as variantes, casos de 40% de ruído dos 36 datasets de desenvolvimento
"""
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import seletiva as sl                   # noqa: E402

W = os.environ.get("CS_WORKDIR", "/root/claude-science-work/claude-042486f3")
CACHE = f"{W}/.cache/v9_r3/cache"
RISCOS_COMP = f"{W}/.cache/v9z/riscos"
SAIDA = f"{W}/.cache/v9z0_agenteB"
ROTULOS = ("baixa", "média", "alta")

VARIANTES = {
    # nome: (modelo, pertinência, t-norma, L regras, máx. antecedentes)
    "tsk_bern_L4_a2": ("tsk0", "bern", "prod", 4, 2),
    "tsk_bern_L6_a3": ("tsk0", "bern", "prod", 6, 3),
    "tsk_tri_L5_a3": ("tsk0", "tri", "min", 5, 3),
    "logit_bern_L5_a3": ("logit", "bern", "prod", 5, 3),
}


# ---------------------------------------------------------------- vocabulário
def pertinencias(X, tipo):
    """(n, 21) -> (n, 21, 3) graus em baixa/média/alta."""
    X = np.clip(X, 0, 1)
    if tipo == "tri":
        return np.stack([np.maximum(0, 1 - 2 * X), np.maximum(0, 1 - np.abs(2 * X - 1)), np.maximum(0, 2 * X - 1)], -1)
    return np.stack([(1 - X) ** 2, 4 * X * (1 - X), X ** 2], -1)


def disparo(M, regra, tnorma):
    g = np.stack([M[:, j, k] for j, k in regra], 1)
    return g.prod(1) if tnorma == "prod" else g.min(1)


# ---------------------------------------------------------------- ajuste em lote (candidatos x dobras)
def ajustar_tsk0(Fr, e, Wt, d=0.2, alpha=2.0, iters=30):
    """Fr (C, n, L) disparos; Wt (F, n) pesos de treino. Devolve a (C, F, L+1) [a_0 = padrão]. EM com prior Beta."""
    C, n, L = Fr.shape
    Phi = np.concatenate([np.full((C, n, 1), d), Fr], 2)
    Phi = Phi / Phi.sum(2, keepdims=True)                                     # (C, n, R)
    m = (Wt * e).sum(1) / Wt.sum(1)                                           # (F,)
    a = np.broadcast_to(m[None, :, None], (C, Wt.shape[0], L + 1)).copy()
    W1, W0 = (Wt * e)[None], (Wt * (1 - e))[None]                            # (1, F, n)
    PhiT = np.swapaxes(Phi, 1, 2)                                             # (C, R, n)
    for _ in range(iters):
        p = np.matmul(a, PhiT).clip(1e-6, 1 - 1e-6)                           # (C, F, n)
        S1 = a * np.matmul(W1 / p, Phi)                                       # sum_n w e r_nl
        S0 = (1 - a) * np.matmul(W0 / (1 - p), Phi)
        a = (S1 + alpha * m[None, :, None]) / (S1 + S0 + alpha)
    return a, Phi


def prever_tsk0(Phi, a):
    return np.matmul(a, np.swapaxes(Phi, 1, 2)).clip(1e-6, 1 - 1e-6)


def ajustar_logit(Fr, e, Wt, lam=1.0, iters=10):
    C, n, L = Fr.shape
    Z = np.concatenate([np.ones((C, n, 1)), Fr], 2)                           # (C, n, R)
    R = L + 1
    D = np.eye(R); D[0, 0] = 0
    F = Wt.shape[0]
    m = (Wt * e).sum(1) / Wt.sum(1)
    b = np.zeros((C, F, R)); b[:, :, 0] = np.log(m / (1 - m))[None]
    ZT = np.swapaxes(Z, 1, 2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(np.matmul(b, ZT), -30, 30)))
        g = np.matmul(Wt[None] * (e[None, None] - p), Z) - lam * b * np.diag(D)
        h = Wt[None] * p * (1 - p)                                            # (C, F, n)
        H = np.matmul(np.swapaxes(h[..., None] * Z[:, None], 2, 3), Z[:, None]) + lam * D + 1e-6 * np.eye(R)
        b = np.clip(b + np.linalg.solve(H, g[..., None])[..., 0], -30, 30)
    return b, Z


def prever_logit(Z, b):
    return (1 / (1 + np.exp(-np.clip(np.matmul(b, np.swapaxes(Z, 1, 2)), -30, 30)))).clip(1e-6, 1 - 1e-6)


def dobras(e, seed, k=5, rep=2):
    """Pesos de treino (F, n) de k-fold estratificado repetido."""
    rng = np.random.default_rng(seed)
    n = len(e)
    Wt = []
    for _ in range(rep):
        f = np.empty(n, int)
        for c in (0, 1):
            idx = rng.permutation(np.nonzero(e == c)[0])
            f[idx] = np.arange(len(idx)) % k
        for q in range(k):
            Wt.append((f != q).astype(float))
    return np.array(Wt)


def ll_validacao(Fr, e, Wt, modelo):
    """Log-verossimilhança média por exemplo de validação, para cada candidato (C,)."""
    if modelo == "tsk0":
        a, Phi = ajustar_tsk0(Fr, e, Wt)
        p = prever_tsk0(Phi, a)
    else:
        b, Z = ajustar_logit(Fr, e, Wt)
        p = prever_logit(Z, b)
    ll = e * np.log(p) + (1 - e) * np.log(1 - p)                              # (C, F, n)
    Wv = 1 - Wt
    return (ll * Wv[None]).sum((1, 2)) / Wv.sum()


# ---------------------------------------------------------------- seleção gulosa
N_MAX_SELECAO = 250


def subamostra_selecao(etr, seed, nmax=N_MAX_SELECAO):
    """Índices (estratificados) do conjunto limpo usados SÓ na seleção das regras quando ele passa de nmax."""
    if len(etr) <= nmax:
        return np.arange(len(etr))
    rng = np.random.default_rng(seed + 12345)
    idx = []
    for c in (0, 1):
        i = np.nonzero(etr == c)[0]
        q = max(2, int(round(nmax * len(i) / len(etr)))) if len(i) else 0
        idx.append(rng.choice(i, min(q, len(i)), replace=False))
    return np.sort(np.concatenate(idx))


def selecionar(Xtr, etr, seed, modelo, tipo, tnorma, L, max_ant, tol=1e-3):
    M = pertinencias(Xtr, tipo)
    n, J, K = M.shape
    Wt = dobras(etr, seed)
    pares = [(j, k) for j in range(J) for k in range(K)]
    regras, hist = [], []
    base = None
    # fase 1: L regras de um antecedente
    for _ in range(L):
        cands = [p for p in pares if [p] not in regras]
        Fex = np.stack([disparo(M, r, tnorma) for r in regras], 1) if regras else np.zeros((n, 0))
        Fr = np.stack([np.column_stack([Fex, disparo(M, [p], tnorma)]) for p in cands])
        ll = ll_validacao(Fr, etr, Wt, modelo)
        i = int(np.argmax(ll))
        regras.append([cands[i]]); base = ll[i]; hist.append(("add", float(base)))
    # fase 2: estender um antecedente por vez
    while True:
        cands = []
        for l, r in enumerate(regras):
            if len(r) >= max_ant:
                continue
            usados = {j for j, _ in r}
            for p in pares:
                if p[0] in usados:
                    continue
                nova = sorted(r + [p])
                if nova in regras:
                    continue
                cands.append((l, nova))
        if not cands:
            break
        Fbase = np.stack([disparo(M, r, tnorma) for r in regras], 1)
        Fr = np.empty((len(cands), n, L))
        for c, (l, nova) in enumerate(cands):
            Fr[c] = Fbase; Fr[c, :, l] = disparo(M, nova, tnorma)
        ll = ll_validacao(Fr, etr, Wt, modelo)
        i = int(np.argmax(ll))
        if ll[i] <= base + tol:
            break
        l, nova = cands[i]
        regras[l] = nova; base = ll[i]; hist.append(("ext", float(base)))
    return regras, base, hist


def ajustar_final(Xtr, etr, Xte, regras, modelo, tipo, tnorma):
    Mtr, Mte = pertinencias(Xtr, tipo), pertinencias(Xte, tipo)
    Ftr = np.stack([disparo(Mtr, r, tnorma) for r in regras], 1)[None]
    Fte = np.stack([disparo(Mte, r, tnorma) for r in regras], 1)[None]
    Wt = np.ones((1, len(etr)))
    if modelo == "tsk0":
        a, _ = ajustar_tsk0(Ftr, etr, Wt, iters=200)
        Phi = np.concatenate([np.full((1, Fte.shape[1], 1), 0.2), Fte], 2)
        Phi = Phi / Phi.sum(2, keepdims=True)
        return prever_tsk0(Phi, a)[0, 0], a[0, 0]
    b, _ = ajustar_logit(Ftr, etr, Wt, iters=40)
    Z = np.concatenate([np.ones((1, Fte.shape[1], 1)), Fte], 2)
    return prever_logit(Z, b)[0, 0], b[0, 0]


def em_palavras(regras, cons, modelo, nomes=sl.NOMES_ENTRADAS):
    """Regras como texto. tsk0: consequente = probabilidade de erro; logit: peso no logit (b = intercepto)."""
    linhas = []
    for r, c in zip(regras, cons[1:]):
        se = " E ".join(f"«{nomes[j]}» é {ROTULOS[k]}" for j, k in r)
        linhas.append(f"SE {se} ENTÃO risco de erro = {c:.2f}" if modelo == "tsk0"
                      else f"SE {se} ENTÃO logit do risco {'+' if c >= 0 else '-'}{abs(c):.2f}")
    linhas.append(f"SENÃO (regra padrão) risco de erro = {cons[0]:.2f}" if modelo == "tsk0"
                  else f"intercepto do logit = {cons[0]:+.2f}")
    return linhas


# ---------------------------------------------------------------- execução
def rodar(variantes=None, limite=None):
    from sklearn.metrics import roc_auc_score
    import pandas as pd
    variantes = variantes or list(VARIANTES)
    os.makedirs(f"{SAIDA}/riscos_todas", exist_ok=True)
    os.makedirs(f"{SAIDA}/por_caso", exist_ok=True)
    arqs = sorted(glob.glob(f"{CACHE}/*__r40.npz"))[:limite]
    linhas, regras_todas = [], {}
    t0 = time.time()
    for ia, arq in enumerate(arqs):
        nome = os.path.basename(arq)
        f_caso = f"{SAIDA}/por_caso/{nome}.json"
        if os.path.exists(f_caso):
            c = json.load(open(f_caso)); linhas += c["linhas"]; regras_todas.update(c["regras"])
            continue
        n_lin0, regras_caso = len(linhas), {}
        comp = np.load(f"{RISCOS_COMP}/{nome}")
        if "pulado" in comp.files:
            continue
        Xtr, etr, Xte, ete, seed, ruido = sl.entradas_v9z(arq)
        assert np.array_equal(comp["erro"], ete), nome
        ds = nome.split("__")[0]
        base = dict(dataset=ds, semente=int(seed), arquivo=nome, n_limpo=len(etr), erro_limpo=float(etr.mean()),
                    n_selecao=int(min(len(etr), N_MAX_SELECAO)))
        out = dict(erro=ete)
        for c in ("v9z", "softmax", "lr_viz", "confidnet"):
            r = comp[f"r_{c}"]
            linhas.append(dict(base, metodo=c, auroc=roc_auc_score(ete, r), acc_80=sl.acuracia_aceitos(r, ete, 0.8)))
        for v in variantes:
            modelo, tipo, tn, L, ma = VARIANTES[v]
            tv = time.time()
            isel = subamostra_selecao(etr, seed)
            regras, llcv, hist = selecionar(Xtr[isel], etr[isel], seed, modelo, tipo, tn, L, ma)
            r, cons = ajustar_final(Xtr, etr, Xte, regras, modelo, tipo, tn)
            out[f"r_v9z0_B_{v}"] = r
            regras_caso[f"{nome}|{v}"] = dict(regras=[[list(map(int, p)) for p in rr] for rr in regras],
                                               consequentes=[float(x) for x in cons], modelo=modelo, pertinencia=tipo,
                                               tnorma=tn, ll_cv=float(llcv),
                                               antecedentes=[len(rr) for rr in regras])
            linhas.append(dict(base, metodo=v, auroc=roc_auc_score(ete, r), acc_80=sl.acuracia_aceitos(r, ete, 0.8),
                               ll_cv=llcv, n_regras=len(regras), n_termos=sum(len(rr) for rr in regras),
                               max_termos=max(len(rr) for rr in regras), seg=time.time() - tv))
        np.savez(f"{SAIDA}/riscos_todas/{nome}", **out)
        regras_todas.update(regras_caso)
        with open(f_caso, "w") as f:
            json.dump(dict(linhas=linhas[n_lin0:], regras=regras_caso), f, ensure_ascii=False, default=float)
        if ia % 10 == 0:
            print(f"{ia + 1}/{len(arqs)} {nome} {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(linhas)
    df.to_csv(f"{SAIDA}/por_caso_r40.csv", index=False)
    with open(f"{SAIDA}/regras_r40.json", "w") as f:
        json.dump(regras_todas, f, ensure_ascii=False, indent=1)
    return df


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "rodar":
        rodar()
