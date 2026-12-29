"""Monta as tabelas finais dos classificadores fuzzy conhecidos (triagem a 40%, melhores em todos os ruídos e confirmação
nos 11 datasets novos). Chame montar(W, saida) com W = pasta de trabalho (CS_WORKDIR)."""
import contextlib
import importlib
import io
import os

import numpy as np
import pandas as pd

import analise_fz as AF

NOMES_EXTRA = {"fz_ens": "ensemble profundo (5 redes)", "fz_mc": "MC dropout", "fz_cvx_lr_rcv_ens": "logística + risco do ensemble",
               "fz_cvx_tsk2_ens": "TSK 2 regras + risco do ensemble", "fz_cvx_gamfz_ens": "fuzzy aditivo + risco do ensemble",
               "fz_cvx_lr_rcv_ke": "logística + kNN fuzzy de erro", "fz_cvx_tsk2_ke": "TSK 2 regras + kNN fuzzy de erro",
               "fz_cvx_gamfz_ke": "fuzzy aditivo + kNN fuzzy de erro", "fz_off_lr": "ensemble + correção logística",
               "fz_off_tsk2": "ensemble + correção TSK 2 regras", "fz_off_gamfz": "ensemble + correção fuzzy aditiva"}


def _carregar(*a, **k):
    importlib.reload(AF.sl); importlib.reload(AF); AF.NOMES.update(NOMES_EXTRA)
    with contextlib.redirect_stdout(io.StringIO()):
        return AF.carregar(*a, **k)


def montar(W, saida="."):
    F, CF = f"{W}/.cache/fuzzy_conhecidos", f"{W}/.cache/conf_fuzzy"
    # 1) triagem a 40%: tudo nos 36 de desenvolvimento
    pastas = [f"{F}/riscos", f"{F}/riscos_exfz", f"{F}/riscos_ftree", f"{F}/riscos_fbag", f"{F}/riscos_fr2", f"{F}/riscos2",
              f"{F}/riscos_ke", f"{F}/riscos_ens"]
    d40, rg = _carregar(pastas, "40", opcionais=(f"{F}/riscos_fr2", f"{F}/riscos_exfz"), ignorar=("flr_tk",))
    # fr2 (regras de 2 antecedentes) pode não ter rodado em todos os casos: fica só onde rodou, em vez de risco constante
    tem = set(map(tuple, rg[rg.metodo == "fz_fr2"][["dataset", "semente"]].values))
    fora = (d40.chave == "fz_fr2") & ~pd.Series([(a, b) in tem for a, b in zip(d40.dataset, d40.semente)], index=d40.index)
    d40 = d40[~fora]
    # 2) melhores em 0% e 20%, mais a correção sobre o ensemble a 0% (exploratória)
    d0, rg0 = _carregar([f"{F}/riscos_todos", f"{F}/riscos_off"], "0")
    d20, rg20 = _carregar([f"{F}/riscos_todos"], "20")
    dev = pd.concat([d40, d0, d20]); dev["grupo"] = "desenvolvimento (36)"
    # 3) confirmação
    conf = pd.concat([_carregar([f"{CF}/riscos_fz"], r, base=f"{CF}/riscos")[0] for r in ("0", "20", "40")])
    conf = conf[~conf.chave.isin(["v9", "v9z", "B_tsk_bern_L4_a2"])]; conf["grupo"] = "confirmação (11 novos)"
    tudo = pd.concat([dev, conf])
    tudo = tudo[tudo.chave != "ideal"]
    # métodos que faltaram num caso viram risco constante (AUROC 0,5) dentro de carregar; aqui só ficam os que existem
    tudo.to_csv(os.path.join(saida, "resultados_fuzzy_conhecidos.csv"), index=False)
    testes = []
    for grp, dg in tudo.groupby("grupo"):
        for ref in ("lr_viz", "fz_ens"):
            t = AF.testes(dg, ref=ref); t["referencia"] = ref; t["grupo"] = grp; testes.append(t)
    testes = pd.concat(testes)
    testes.to_csv(os.path.join(saida, "testes_fuzzy_conhecidos.csv"), index=False)
    rgs = pd.concat([rg, rg0, rg20]).drop_duplicates(["dataset", "semente", "ruido", "metodo"], keep="last")
    rgs.to_csv(os.path.join(saida, "regras_fuzzy_conhecidos.csv"), index=False)
    return tudo, testes, rgs
