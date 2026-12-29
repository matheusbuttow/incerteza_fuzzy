"""Resumo do agente B: médias por dataset (5 sementes), comparação com v9-z / logística / softmax / ConfidNet,
Wilcoxon pareado (dataset como unidade), arquivos de risco das 2 melhores variantes e regras em palavras."""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agente_B as B   # noqa: E402

S = B.SAIDA
COMP = ["v9z", "lr_viz", "softmax", "confidnet"]


def main():
    df = pd.read_csv(f"{S}/por_caso_r40.csv")
    por_ds = df.groupby(["dataset", "metodo"], as_index=False)[["auroc", "acc_80"]].mean()
    por_ds.to_csv(f"{S}/resumo_por_dataset_r40.csv", index=False)
    met = list(B.VARIANTES) + COMP
    piv = {m: por_ds.pivot(index="dataset", columns="metodo", values=m) for m in ("auroc", "acc_80")}
    linhas = []
    for v in met:
        lin = dict(metodo=v, n_datasets=int(piv["auroc"][v].notna().sum()))
        for m in ("auroc", "acc_80"):
            lin[f"{m}_media"] = piv[m][v].mean()
            if v in B.VARIANTES:
                for c in ("v9z", "lr_viz"):
                    d = (piv[m][v] - piv[m][c]).dropna()
                    lin[f"{m}_vs_{c}_V/E/D"] = f"{(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}"
                    lin[f"{m}_vs_{c}_p"] = wilcoxon(d).pvalue if (d != 0).any() else np.nan
        if v in B.VARIANTES:
            s = df[df.metodo == v]
            lin.update(regras_media=s.n_regras.mean(), termos_total_media=s.n_termos.mean(),
                       termos_por_regra_media=(s.n_termos / s.n_regras).mean(), max_termos_max=int(s.max_termos.max()),
                       seg_por_caso=s.seg.mean())
        linhas.append(lin)
    tab = pd.DataFrame(linhas)
    tab.to_csv(f"{S}/tabela_medias_r40.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(tab.to_string(float_format=lambda x: f"{x:.4f}"))
    return df, tab


def salvar_melhores(nomes, curtos):
    os.makedirs(f"{S}/riscos", exist_ok=True)
    for f in sorted(os.listdir(f"{S}/riscos_todas")):
        z = np.load(f"{S}/riscos_todas/{f}")
        np.savez(f"{S}/riscos/{f}", erro=z["erro"], **{f"r_v9z0_B_{c}": z[f"r_v9z0_B_{n}"] for n, c in zip(nomes, curtos)})


def regras_texto(arquivo, variante):
    R = json.load(open(f"{S}/regras_r40.json"))[f"{arquivo}|{variante}"]
    return B.em_palavras(R["regras"], R["consequentes"], R["modelo"])


if __name__ == "__main__":
    main()
