"""Junta os riscos dos classificadores fuzzy conhecidos (fuzzy_conhecidos.py) com os da v9-z, da v9-z0 escolhida e dos
concorrentes, confere que o erro de teste é o mesmo, e mede AUROC, AUGRC e acurácia aceita por caso.

    python analise_fz.py --fz DIR [DIR ...] --saida DIR [--ruido 40] [--nome resultados_fuzzy_conhecidos.csv]
Resumo por dataset (média nas sementes) e testes pareados contra a logística: testes_fuzzy_conhecidos.csv
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
import seletiva as sl  # noqa: E402

W = os.environ.get("CS_WORKDIR", ".")
BASE = f"{W}/.cache/v9z/riscos"
V9Z0 = f"{W}/.cache/v9z0_B/riscos"
CHAVE_V9Z0 = "r_v9z0_B_tsk_bern_L4_a2"

NOMES = {"fz_gbm": "gradient boosting", "fz_rf": "random forest", "fz_ftree": "árvore fuzzy", "fz_fbag": "árvores fuzzy (bagging)",
         "fz_exfz": "genético fuzzy (ex-fuzzy)", "fz_l1b3": "logística L1 nos graus (3 termos)",
         "fz_l1t5": "logística L1 nos graus (5 triangulares)", "fz_lrb3": "logística L1: entradas + graus",
         "fz_fr2": "regras fuzzy de 1–2 antecedentes + L1", "fz_flr_ls": "FLR mínimos quadrados",
         "fz_flr_tk": "FLR possibilística", "fz_flr_tk_k": "FLR possibilística, rótulos de Keller",
         "fz_flr_ls_k": "FLR mínimos quadrados, rótulos de Keller", "B_tsk_bern_L4_a2": "v9-z0 (4 regras)",
         "fz_cvx_lr_rcv": "controle: logística, mesma validação", "fz_cvx_gamfz": "fuzzy aditivo convexo (logística + termos)",
         "fz_cvx_tsk2": "TSK 2 regras convexo", "fz_cvx_tsk3": "TSK 3 regras convexo"}


def carregar(dirs_fz, ruido, ignorar=(), base=None, opcionais=()):
    """ignorar: métodos (ex.: 'ftree') cujas chaves não são lidas destas pastas."""
    linhas, regras = [], []
    global falhas
    falhas = []
    padrao = "*.npz" if ruido == "todos" else f"*__r{ruido}.npz"
    sl.METODOS.setdefault(CHAVE_V9Z0[2:], "v9-z0 " + CHAVE_V9Z0[len("r_v9z0_"):])
    for d in dirs_fz:                                            # registra antes todos os métodos, para que uma falha vire risco constante
        for q in glob.glob(os.path.join(d, padrao)):
            for k in np.load(q, allow_pickle=True).files:
                if k.startswith("r_v9z0_fz_") and k[len("r_v9z0_fz_"):] not in ignorar:
                    sl.METODOS.setdefault(k[2:], "v9-z0 " + k[len("r_v9z0_"):])
    for f in sorted(glob.glob(os.path.join(base or BASE, padrao))):
        nome = os.path.basename(f)
        z = np.load(f)
        if "pulado" in z.files:
            continue
        z = dict(z)
        v = os.path.join(V9Z0, nome)
        if os.path.exists(v):
            zv = np.load(v); assert np.array_equal(zv["erro"], z["erro"]), nome
            z[CHAVE_V9Z0] = zv[CHAVE_V9Z0]
        achou = 0
        for d in dirs_fz:
            q = os.path.join(d, nome)
            if not os.path.exists(q):
                continue
            achou += 0 if d in opcionais else 1
            zf = np.load(q, allow_pickle=True)
            if "pulado" in zf.files:
                achou = -99
                continue
            assert np.array_equal(zf["erro"], z["erro"]), nome                       # mesma ordem dos exemplos de teste
            for k in zf.files:
                if k.startswith("r_v9z0_fz_") and k[len("r_v9z0_fz_"):] in ignorar:
                    continue
                if k.startswith("r_v9z0_fz_"):
                    z[k] = zf[k]
                    mt = k[len("r_v9z0_fz_"):]
                    regras.append(dict(dataset=str(z["dataset"]), semente=int(z["semente"]), ruido=float(z["ruido"]),
                                       metodo=f"fz_{mt}", regras=float(zf[f"regras_{mt}"]), termos=float(zf[f"termos_{mt}"]),
                                       segundos=float(zf[f"seg_{mt}"]), empates=1 - len(np.unique(zf[k])) / len(zf[k])))
                elif k.startswith("falha_"):
                    print("falha", nome, k, str(zf[k])[:120])
                    falhas.append(dict(dataset=str(z["dataset"]), semente=int(z["semente"]), metodo=f"fz_{k[6:]}",
                                       erro=str(zf[k])[:200]))
        if achou < len([d for d in dirs_fz if d not in opcionais]) or achou < 0:                                 # caso ainda não rodado em alguma pasta: fica de fora
            continue
        for k in sl.METODOS:                                     # método que falhou neste caso: risco constante (não recusa melhor que o acaso)
            if k.startswith("v9z0_") and f"r_{k}" not in z:
                z[f"r_{k}"] = np.zeros(len(z["erro"]))
        linhas += sl.seletiva_caso(z)
    df = pd.DataFrame(linhas)
    df["chave"] = df["metodo"].map({v: k for k, v in sl.METODOS.items()})
    df["chave"] = df["chave"].fillna(df["metodo"]).str.replace("v9z0_", "", regex=False).str.replace("v9-z0 ", "", regex=False)
    df["nome"] = df["chave"].map(lambda c: NOMES.get(c, sl.METODOS.get(c, c)))
    rg = pd.DataFrame(regras)
    if len(rg):                                                  # a última pasta que tem o método vale (como nos riscos)
        rg = rg.drop_duplicates(["dataset", "semente", "ruido", "metodo"], keep="last")
    return df, rg


def testes(df, ref="lr_viz", metricas=("auroc", "augrc", "acc_80")):
    g = df[df.chave != "ideal"].groupby(["ruido", "dataset", "chave"])[list(metricas)].mean().reset_index()
    out = []
    for r, gr in g.groupby("ruido"):
        piv = {m: gr.pivot(index="dataset", columns="chave", values=m) for m in metricas}
        for c in piv[metricas[0]].columns:
            if c == ref:
                continue
            lin = dict(ruido=r, chave=c, nome=NOMES.get(c, sl.METODOS.get(c, c)))
            for m in metricas:
                p = piv[m][[c, ref]].dropna()
                d = p[c] - p[ref]
                if m == "augrc":
                    d = -d                                                              # positivo = melhor que a logística
                lin[f"{m}"] = p[c].mean(); lin[f"{m}_lr"] = p[ref].mean(); lin[f"d_{m}"] = d.mean()
                lin[f"ganha_{m}"] = int((d > 1e-12).sum()); lin[f"perde_{m}"] = int((d < -1e-12).sum())
                lin[f"p_{m}"] = wilcoxon(d).pvalue if (d.abs() > 1e-12).sum() >= 5 else np.nan
                lin["n_datasets"] = len(p)
            out.append(lin)
    t = pd.DataFrame(out)
    for m in metricas:                                                                  # Holm dentro de cada ruído
        for r in t.ruido.unique():
            s = t.ruido == r
            p = t.loc[s, f"p_{m}"].values; o = np.argsort(np.nan_to_num(p, nan=1)); k = len(p)
            adj = np.full(k, np.nan); run = 0
            for i, j in enumerate(o):
                if np.isnan(p[j]):
                    continue
                run = max(run, min(1, (k - i) * p[j])); adj[j] = run
            t.loc[s, f"holm_{m}"] = adj
    return t.sort_values(["ruido", "d_auroc"], ascending=[True, False])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fz", nargs="+", required=True); ap.add_argument("--saida", required=True)
    ap.add_argument("--ruido", default="40"); ap.add_argument("--nome", default="resultados_fuzzy_conhecidos.csv")
    a = ap.parse_args()
    df, rg = carregar(a.fz, a.ruido)
    os.makedirs(a.saida, exist_ok=True)
    df.to_csv(os.path.join(a.saida, a.nome), index=False)
    rg.to_csv(os.path.join(a.saida, a.nome.replace(".csv", "_regras.csv")), index=False)
    t = testes(df); t.to_csv(os.path.join(a.saida, a.nome.replace("resultados", "testes")), index=False)
    print(t[["ruido", "nome", "n_datasets", "auroc", "d_auroc", "ganha_auroc", "perde_auroc", "holm_auroc", "d_acc_80"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
