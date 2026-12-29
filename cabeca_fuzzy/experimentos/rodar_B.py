"""Roda as duas melhores variantes do agente B (vocabulário fixo baixa/média/alta) em todos os casos e ruídos,
exatamente como em agente_B.rodar. Guarda r_v9z0_B_<variante> e as regras por caso.

    python rodar_B.py CACHE [CACHE2 ...] --saida DIR [--parte 1/2]
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import agente_B as B  # noqa: E402

VARS = ["tsk_bern_L4_a2", "tsk_bern_L6_a3"]


def caso(arq):
    Xtr, etr, Xte, ete, seed, ruido = B.sl.entradas_v9z(arq)
    if not (2 <= etr.sum() <= len(etr) - 2 and 0 < ete.sum() < len(ete)):
        return None, None
    out = dict(erro=ete, dataset=os.path.basename(arq).split("__")[0], semente=seed, ruido=ruido)
    regras_caso = {}
    for v in VARS:
        modelo, tipo, tn, L, ma = B.VARIANTES[v]
        isel = B.subamostra_selecao(etr, seed)
        regras, llcv, _ = B.selecionar(Xtr[isel], etr[isel], seed, modelo, tipo, tn, L, ma)
        r, cons = B.ajustar_final(Xtr, etr, Xte, regras, modelo, tipo, tn)
        out[f"r_v9z0_B_{v}"] = r
        regras_caso[v] = dict(regras=[[list(map(int, p)) for p in rr] for rr in regras],
                              consequentes=[float(x) for x in cons])
    return out, regras_caso


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("caches", nargs="+"); ap.add_argument("--saida", required=True); ap.add_argument("--parte", default="1/1")
    a = ap.parse_args()
    os.makedirs(a.saida, exist_ok=True)
    i, n = map(int, a.parte.split("/"))
    for f in sorted(q for c in a.caches for q in glob.glob(os.path.join(c, "*.npz")))[i - 1::n]:
        dest = os.path.join(a.saida, os.path.basename(f))
        if os.path.exists(dest):
            continue
        t0 = time.time(); z, rg = caso(f)
        if z is None:
            np.savez(dest, pulado=True)
        else:
            with open(dest.replace(".npz", ".regras.json"), "w") as fh:
                json.dump(rg, fh)
            np.savez_compressed(dest, **z)
        print(f"B {os.path.basename(f)} ({time.time() - t0:.0f}s)", flush=True)
