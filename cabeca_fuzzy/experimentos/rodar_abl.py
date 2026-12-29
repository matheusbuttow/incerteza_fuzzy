"""Roda a variante do agente A que mais se aproximou da v9-z (poda progressiva por ablação, 'abl_r1') em todos os casos
(todos os ruídos, os 36 de desenvolvimento e os 12 finais), exatamente como em agente_A.caso, para 6 regras x 4 termos e
4 regras x 4 termos. Guarda r_v9z0_abl_L{L}_k{k} e as regras por caso.

    python rodar_abl.py CACHE [CACHE2 ...] --saida DIR [--parte 1/2]
"""
import argparse
import glob
import os
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import agente_A as A  # noqa: E402

CONFIGS = [(6, 4), (4, 4)]


def caso(arq):
    warnings.filterwarnings("ignore")
    Xtr, etr, Xte, ete, seed, ruido = A.se.entradas_v9z(arq)
    if not (2 <= etr.sum() <= len(etr) - 2 and 0 < ete.sum() < len(ete)):
        return None
    Xv = torch.tensor(Xte, dtype=torch.float32)
    out = dict(erro=ete, dataset=os.path.basename(arq).split("__")[0], semente=seed, ruido=ruido)
    for L, k in CONFIGS:
        fis0, Xt, et, i_tr, i_va = A.ajusta(Xtr, etr, L, k, seed, 0, None)      # 1 inicialização (ini = 0), como abl_r1
        nll, f = A.poda_e_reajusta(fis0, Xt, et, i_tr, i_va, k, "abl")
        out[f"r_v9z0_abl_L{L}_k{k}"] = torch.sigmoid(f(Xv)).detach().numpy()
        c, m, a, p = A.pacote(f, np.arange(21))
        out[f"c_abl_L{L}_k{k}"], out[f"m_abl_L{L}_k{k}"], out[f"a_abl_L{L}_k{k}"], out[f"p_abl_L{L}_k{k}"] = c, m, a, p
    return out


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
        t0 = time.time(); z = caso(f)
        np.savez_compressed(dest, **(z if z is not None else dict(pulado=True)))
        print(f"abl {os.path.basename(f)} ({time.time() - t0:.0f}s)", flush=True)
