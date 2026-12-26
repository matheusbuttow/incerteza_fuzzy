"""Artigo 2: agregação fuzzy de detectores de erro da rede.

Ideia: cada detector que lê a rede (v9, ensemble, logística na penúltima camada, softmax...) dá um risco de erro por
exemplo. A integral de Choquet junta esses riscos com uma medida fuzzy aprendida no conjunto limpo; os índices de
Shapley dizem quanto cada detector pesa, e os de interação dizem quando dois detectores se complementam (> 0) ou são
redundantes (< 0). Este módulo compara o Choquet com as agregações que um revisor pediria.

Fluxo (os caches .npz vêm de `deteccao_erro.py extrair`):

    # 1) uma vez: guarda os riscos de cada detector por exemplo (fora da dobra no conjunto limpo; teste)
    python agregacao.py escores CACHE --saida escores_dir [--parte 1/2]
    # 2) quantas vezes quiser (segundos por caso): treina e avalia as agregações
    python agregacao.py agregar escores_dir --saida res_dir [--pool 4|6]
    # 3) estatística com o dataset como unidade (Wilcoxon + Holm, por nível de ruído)
    python agregacao.py analisar res_dir/resultados_agregacao.csv --saida analise_dir
    # 4) numa branch choquet/<mudança>: compara um método contra a versão base, dataset a dataset
    python agregacao.py comparar base/resultados_agregacao.csv nova/resultados_agregacao.csv --metodo "Choquet completo"
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analise_features as af          # noqa: E402
import deteccao_erro as de             # noqa: E402

DETECTORES = ["v9", "ensemble", "penultima", "softmax", "knn_fuzzy", "confidnet"]
NOMES = {"v9": "v9 fuzzy (TSK)", "ensemble": "ensemble de 5 redes", "penultima": "logística na penúltima camada",
         "softmax": "softmax (1 - p máx.)", "knn_fuzzy": "kNN fuzzy (vizinhos limpos)", "confidnet": "ConfidNet (Corbière 2019)"}
POOLS = {4: DETECTORES[:4], 6: DETECTORES}
# grupos de datasets (os 36 de desenvolvimento do artigo 2; o conjunto final fica num cache separado)
AJUSTE_V9 = ["satimage", "page_blocks", "vehicle", "texture", "waveform_40", "segmentation"]
TESTE_NOVO_R4 = ["wine_quality_white", "optdigits", "waveform_21", "mfeat_karhunen", "mfeat_fourier", "tokyo1", "spectf",
                 "bupa", "haberman", "biomed"]


# ---------------------------------------------------------------- 1) riscos de cada detector, por exemplo
def _oof_alvo(ajusta, X, estrat, alvo, Xte, seed, dobras=3):
    """Como de.fora_da_dobra, mas com um alvo de treino diferente do usado para estratificar (ConfidNet: TCP)."""
    oof = np.zeros(len(estrat))
    for tr, va in StratifiedKFold(dobras, shuffle=True, random_state=seed).split(X, estrat):
        oof[va] = ajusta(X[tr], alvo[tr], X[va])
    return oof, ajusta(X, alvo, Xte)


def escores_caso(arq, k=10, m=2.0):
    """Riscos dos 6 detectores no conjunto limpo (fora da dobra; kNN fuzzy deixa-um-de-fora) e no teste, com as
    mesmas escolhas da rodada 4 (v9 com L e lambda escolhidos no conjunto limpo inteiro). None = poucos erros."""
    d = np.load(arq)
    y, yhat, prob, Hpen = d["y"], d["yhat"], d["prob"], d["Hpen"]
    i_fis, i_te, seed, K = d["i_fis"], d["i_te"], int(d["seed"]), int(d["K"])
    erro, ar = (yhat != y).astype(int), np.arange(len(y))
    ps_ = np.sort(prob, 1)
    F = np.stack([d[f"g_{c}"] for c in de.V9_GLOBAIS] + [d[f"c_{c}"] for c in de.V9_CLASSE]
                 + [ps_[:, -1] - ps_[:, -2], -(prob * np.log(prob + de.EPS)).sum(1)], 1)
    Fn = de.ecdf_cols(F[i_fis], F)
    i_sub = af.subamostrar(y, i_fis, None, seed)
    etr, ete = erro[i_sub], erro[i_te]
    if not (2 <= etr.sum() <= len(etr) - 2 and 0 < ete.sum() < len(ete)):
        return None
    tr, te = {}, {}
    # v9: tamanho escolhido no conjunto limpo; escores fora da dobra com esse tamanho fixo (como na rodada 4)
    _, L, lam, _ = de.fis_risco_escolhido(Fn[i_sub], etr, Fn[i_te], "tsk", seed)
    aj_v9 = lambda Xa, ea, Xb: de.treinar_fis_risco(Xa, ea, Xb, "tsk", L, lam, seed, inicio=de.logistica_crua(Xa, ea, seed))[0]
    tr["v9"], te["v9"] = de.fora_da_dobra(aj_v9, Fn[i_sub], etr, Fn[i_te], seed)
    prob_todas = np.concatenate([prob[None], d["prob_ens"]])
    ens = 1 - prob_todas[:, ar, yhat].mean(0)
    tr["ensemble"], te["ensemble"] = ens[i_sub], ens[i_te]
    aj_lr = lambda Xa, ea, Xb: de.lr_binaria(Xa, ea, Xb, seed)
    tr["penultima"], te["penultima"] = de.fora_da_dobra(aj_lr, Hpen[i_sub], etr, Hpen[i_te], seed)
    sm = 1 - prob.max(1)
    tr["softmax"], te["softmax"] = sm[i_sub], sm[i_te]
    Hs = StandardScaler().fit(Hpen[i_sub]).transform(Hpen)
    pos = np.full(len(y), -1); pos[i_sub] = np.arange(len(i_sub))
    viz = 1 - de.knn_fuzzy(Hs[i_sub], y[i_sub], Hs, K, k=k, m=m, pos_ref=pos)[ar, yhat]
    tr["knn_fuzzy"], te["knn_fuzzy"] = viz[i_sub], viz[i_te]
    aj_cn = lambda Xa, ta, Xb: de.confidnet(Xa, ta, Xb, seed)
    tr["confidnet"], te["confidnet"] = _oof_alvo(aj_cn, Hpen[i_sub], etr, prob[i_sub, y[i_sub]], Hpen[i_te], seed)
    return dict(tr=np.column_stack([tr[c] for c in DETECTORES]), te=np.column_stack([te[c] for c in DETECTORES]),
                etr=etr, ete=ete, detectores=np.array(DETECTORES), L_v9=L, lam_v9=lam,
                dataset=os.path.basename(arq).split("__")[0], semente=seed, ruido=float(d["ruido"]))


# ---------------------------------------------------------------- 2) agregações
def _treinar(modulo, Ztr, etr, Zte, seed, epocas=400, lr=0.05):
    """Laço comum: perda logística, 20% do conjunto limpo para guardar a melhor época (como treinar_choquet)."""
    torch.manual_seed(seed)
    Xt, et = torch.tensor(Ztr, dtype=torch.float32), torch.tensor(etr, dtype=torch.float32)
    opt = torch.optim.Adam(modulo.parameters(), lr=lr)
    perm = torch.randperm(len(et), generator=torch.Generator().manual_seed(seed))
    va, trn = perm[: len(et) // 5], perm[len(et) // 5:]
    bce = nn.functional.binary_cross_entropy_with_logits
    melhor, estado = np.inf, None
    for ep in range(epocas):
        opt.zero_grad(); bce(modulo(Xt[trn]), et[trn]).backward(); opt.step()
        if ep % 10 == 9:
            with torch.no_grad():
                nll = bce(modulo(Xt[va]), et[va]).item()
            if nll < melhor:
                melhor, estado = nll, {k: v.clone() for k, v in modulo.state_dict().items()}
    modulo.load_state_dict(estado)
    with torch.no_grad():
        return torch.sigmoid(modulo(torch.tensor(Zte, dtype=torch.float32))).numpy()


class MediaPonderada(nn.Module):
    """logit = alfa * sum_i w_i z_i + b, com w = softmax(v) (pesos >= 0 somando 1). Começa com pesos iguais."""
    def __init__(self, n):
        super().__init__()
        self.v = nn.Parameter(torch.zeros(n))
        self.log_alfa, self.b = nn.Parameter(torch.tensor(np.log(4.0), dtype=torch.float32)), nn.Parameter(torch.tensor(-2.0))

    def pesos(self):
        return torch.softmax(self.v, 0)

    def agregado(self, X):
        return X @ self.pesos()

    def forward(self, X):
        return torch.exp(self.log_alfa) * self.agregado(X) + self.b


class Choquet2Aditivo(nn.Module):
    """Choquet 2-aditivo na representação de Möbius: C(x) = sum_i m_i x_i + sum_{i<j} m_ij min(x_i, x_j).
    Monotonicidade (m_i + soma dos m_ij negativos de i >= 0) garantida por m_i = softplus(u_i) - sum_j min(0, m_ij);
    tudo dividido pelo total (mu(N) = 1). Com m_ij = 0 vira uma média ponderada; começa com pesos iguais."""
    def __init__(self, n):
        super().__init__()
        self.n = n
        self.pares = [(i, j) for i in range(n) for j in range(i + 1, n)]
        self.u = nn.Parameter(torch.full((n,), float(np.log(np.expm1(1.0 / n)))))
        self.mij = nn.Parameter(torch.zeros(len(self.pares)))
        self.log_alfa, self.b = nn.Parameter(torch.tensor(np.log(4.0), dtype=torch.float32)), nn.Parameter(torch.tensor(-2.0))

    def mobius(self):
        neg = torch.zeros(self.n)
        for p, (i, j) in enumerate(self.pares):
            neg = neg.index_add(0, torch.tensor([i, j]), torch.minimum(self.mij[p], torch.tensor(0.0)).repeat(2))
        mi = nn.functional.softplus(self.u) - neg
        total = mi.sum() + self.mij.sum()
        return mi / total, self.mij / total

    def agregado(self, X):
        mi, mij = self.mobius()
        out = X @ mi
        for p, (i, j) in enumerate(self.pares):
            out = out + mij[p] * torch.minimum(X[:, i], X[:, j])
        return out

    def forward(self, X):
        return torch.exp(self.log_alfa) * self.agregado(X) + self.b

    def shapley_interacao(self):
        with torch.no_grad():
            mi, mij = self.mobius()
        phi = mi.numpy().copy()
        inter = {}
        for p, (i, j) in enumerate(self.pares):
            phi[i] += 0.5 * mij[p].item(); phi[j] += 0.5 * mij[p].item()
            inter[(i, j)] = mij[p].item()
        return phi, inter


def stacking(Ztr, etr, Zte, seed):
    m = LogisticRegressionCV(Cs=np.logspace(-3, 2, 12), cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                             scoring="neg_log_loss", max_iter=2000)
    m.fit(Ztr, etr)
    return m.predict_proba(Zte)[:, 1], m.coef_[0]


def agregar_caso(e, pool):
    """Linhas de métricas (uma por método) e linhas de pesos para um caso de escores, com o pool dado."""
    cols = [list(e["detectores"]).index(c) for c in POOLS[pool]]
    Rtr, Rte, etr, ete, seed = e["tr"][:, cols], e["te"][:, cols], e["etr"], e["ete"], int(e["semente"])
    Ztr = np.column_stack([de.percentil(Rtr[:, j], Rtr[:, j]) for j in range(len(cols))])
    Zte = np.column_stack([de.percentil(Rtr[:, j], Rte[:, j]) for j in range(len(cols))])
    base = dict(dataset=str(e["dataset"]), semente=seed, ruido=float(e["ruido"]), pool=pool, n_limpos=len(etr),
                erros_treino=int(etr.sum()), erros_teste=int(ete.sum()), n_teste=len(ete))
    linhas, pesos = [], []
    for j, c in enumerate(POOLS[pool]):                         # cada detector sozinho (o percentil não muda o AUROC)
        linhas.append(dict(base, metodo=NOMES[c], **de.avaliar_risco(Rte[:, j], ete, probabilidade=c in ("ensemble", "softmax"))))
    linhas.append(dict(base, metodo="média simples", **de.avaliar_risco(Zte.mean(1), ete, probabilidade=False)))
    mp = MediaPonderada(len(cols)); r = _treinar(mp, Ztr, etr, Zte, seed)
    linhas.append(dict(base, metodo="média ponderada", **de.avaliar_risco(r, ete)))
    with torch.no_grad():
        w = mp.pesos().numpy()
    pesos.append(dict(base, metodo="média ponderada", **{f"peso_{c}": w[j] for j, c in enumerate(POOLS[pool])}))
    r, coef = stacking(Ztr, etr, Zte, seed)
    linhas.append(dict(base, metodo="stacking logístico", **de.avaliar_risco(r, ete)))
    pesos.append(dict(base, metodo="stacking logístico", **{f"coef_{c}": coef[j] for j, c in enumerate(POOLS[pool])}))
    r, mch = de.treinar_choquet(Ztr, etr, Zte, seed)
    linhas.append(dict(base, metodo="Choquet completo", **de.avaliar_risco(r, ete)))
    phi, inter, _ = de.shapley_interacao(mch)
    pesos.append(dict(base, metodo="Choquet completo", **{f"shapley_{c}": phi[j] for j, c in enumerate(POOLS[pool])},
                      **{f"interacao_{POOLS[pool][i]}_{POOLS[pool][jj]}": v for (i, jj), v in inter.items()}))
    c2 = Choquet2Aditivo(len(cols)); r = _treinar(c2, Ztr, etr, Zte, seed)
    linhas.append(dict(base, metodo="Choquet 2-aditivo", **de.avaliar_risco(r, ete)))
    phi, inter = c2.shapley_interacao()
    pesos.append(dict(base, metodo="Choquet 2-aditivo", **{f"shapley_{c}": phi[j] for j, c in enumerate(POOLS[pool])},
                      **{f"interacao_{POOLS[pool][i]}_{POOLS[pool][jj]}": v for (i, jj), v in inter.items()}))
    return linhas, pesos


# ---------------------------------------------------------------- 3) comparação entre versões (fluxo de branches)
def comparar(base_csv, nova_csv, metodo, metricas=("auroc", "augrc")):
    """Mesmo método em duas versões do código: diferença por dataset x ruído (média das sementes), vitórias e Wilcoxon."""
    from scipy.stats import wilcoxon
    chave = ["dataset", "ruido"]
    a, b = pd.read_csv(base_csv), pd.read_csv(nova_csv)
    if "pool" in a and "pool" in b:
        a, b = a[a.pool == a.pool.min()], b[b.pool == b.pool.min()]
    linhas = []
    for met in metricas:
        sinal = -1 if met in ("aurc", "augrc") else 1
        ma = a[a.metodo == metodo].groupby(chave)[met].mean()
        mb = b[b.metodo == metodo].groupby(chave)[met].mean()
        dd = (sinal * (mb - ma)).dropna()
        p = wilcoxon(dd, zero_method="zsplit").pvalue if (dd != 0).any() else 1.0
        linhas.append(dict(metrica=met, unidades=len(dd), dif_media=dd.mean(), nova_ganha=int((dd > 0).sum()),
                           nova_perde=int((dd < 0).sum()), p=p))
    t = pd.DataFrame(linhas)
    print(f"{metodo}: versão nova contra a base (diferença positiva = nova melhor)\n{t.round(4).to_string(index=False)}")
    return t


def main():
    ap = argparse.ArgumentParser(description="Artigo 2: agregação fuzzy de detectores de erro")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("escores"); a1.add_argument("cache"); a1.add_argument("--saida", required=True)
    a1.add_argument("--parte", default="1/1"); a1.add_argument("--filtro", default="")
    a2 = sub.add_parser("agregar"); a2.add_argument("escores"); a2.add_argument("--saida", required=True)
    a2.add_argument("--pool", type=int, nargs="*", default=[4, 6])
    a3 = sub.add_parser("analisar"); a3.add_argument("resultados"); a3.add_argument("--saida", required=True)
    a3.add_argument("--pool", type=int, default=4)
    a3.add_argument("--focais", nargs="*", default=["Choquet completo", "Choquet 2-aditivo"])
    a4 = sub.add_parser("comparar"); a4.add_argument("base"); a4.add_argument("nova"); a4.add_argument("--metodo", required=True)
    a = ap.parse_args()
    if a.cmd == "escores":
        os.makedirs(a.saida, exist_ok=True)
        i, n = map(int, a.parte.split("/"))
        arqs = sorted(f for f in glob.glob(os.path.join(a.cache, "*.npz")) if a.filtro in os.path.basename(f))[i - 1::n]
        for f in arqs:
            alvo = os.path.join(a.saida, os.path.basename(f))
            if os.path.exists(alvo):
                continue
            t0 = time.time(); e = escores_caso(f)
            if e is None:
                np.savez(alvo, pulado=True)
            else:
                np.savez_compressed(alvo, **e)
            print(f"escores {os.path.basename(f)} ({time.time() - t0:.0f}s)", flush=True)
    elif a.cmd == "agregar":
        os.makedirs(a.saida, exist_ok=True)
        linhas, pesos = [], []
        for f in sorted(glob.glob(os.path.join(a.escores, "*.npz"))):
            e = np.load(f, allow_pickle=False)
            if "pulado" in e.files:
                continue
            for p in a.pool:
                li, pe = agregar_caso(e, p)
                linhas += li; pesos += pe
        pd.DataFrame(linhas).to_csv(os.path.join(a.saida, "resultados_agregacao.csv"), index=False)
        pd.DataFrame(pesos).to_csv(os.path.join(a.saida, "shapley_agregacao.csv"), index=False)
        print(f"{len(linhas)} linhas em {a.saida}")
    elif a.cmd == "analisar":
        r = pd.read_csv(a.resultados)
        r = r[r.pool == a.pool]
        tmp = os.path.join(a.saida, f"_pool{a.pool}.csv"); os.makedirs(a.saida, exist_ok=True); r.to_csv(tmp, index=False)
        # artigo 2: os 36 datasets são todos de desenvolvimento, num grupo só ("teste" na saída de de.analisar)
        de.analisar([tmp], [], a.saida, focais=a.focais, novos=[], metricas=("auroc", "augrc", "aurc"))
        os.replace(os.path.join(a.saida, "testes_v9_por_dataset.csv"), os.path.join(a.saida, "testes_agregacao.csv"))
        os.remove(tmp)
        pesos = os.path.join(os.path.dirname(a.resultados), "shapley_agregacao.csv")
        if os.path.exists(pesos):                                   # Shapley e interação médios por nível de ruído
            s = pd.read_csv(pesos)
            s = s[(s.pool == a.pool) & s.metodo.str.startswith("Choquet")]
            cols = [c for c in s.columns if c.startswith(("shapley_", "interacao_"))]
            s.groupby(["metodo", "ruido"])[cols].mean().dropna(axis=1, how="all").round(4).to_csv(os.path.join(a.saida, "shapley_resumo.csv"))
    else:
        comparar(a.base, a.nova, a.metodo)


if __name__ == "__main__":
    main()
