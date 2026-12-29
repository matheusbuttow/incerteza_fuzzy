"""v9-z: a v9 + vizinhos limpos (rodada 4, commit b8bb028, sem nenhuma mudança no modelo) usada para classificação
seletiva: a rede responde sozinha os exemplos de risco baixo e recusa (passa a um especialista) os de risco alto.

    # 1) uma vez: risco de cada exemplo de teste, para a v9-z e os concorrentes (caches de `deteccao_erro.py extrair`)
    python seletiva.py riscos CACHE [CACHE2 ...] --saida riscos_dir [--parte 1/2]
    # 2) acurácia entre os aceitos por cobertura, AUROC/AUGRC e testes com o dataset como unidade
    python seletiva.py seletiva riscos_dir --saida res_dir
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analise_features as af          # noqa: E402
import deteccao_erro as de             # noqa: E402

# nome no arquivo -> nome nas tabelas (iguais aos de resultados_v9_r4.csv, para a conferência)
METODOS = {
    "v9z": "v9-z (v9 + vizinhos limpos, TSK)",
    "v9": "v9 fuzzy (TSK)",
    "lr_viz": "logística nas features da v9 + vizinhos",
    "softmax": "softmax (1 - p máx.)",
    "doctor": "DOCTOR",
    "doctor_T": "DOCTOR com temperatura",
    "relu": "REL-U (Dadalto 2024)",
    "confidnet": "ConfidNet (Corbière 2019)",
}
NOME_R4 = {"v9z": "v9 + vizinhos limpos (TSK)"}             # o mesmo método, com o nome da rodada 4
COBERTURAS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
AJUSTE_V9 = ["satimage", "page_blocks", "vehicle", "texture", "waveform_40", "segmentation"]
FINAL = ["prnn_crabs", "prnn_synth", "schizo", "cars", "clean1", "analcatdata_authorship", "Hill_Valley_with_noise",
         "mfeat_zernike", "mfeat_factors", "hypothyroid", "churn", "banana"]


# ---------------------------------------------------------------- 1) risco de cada exemplo de teste
def riscos_caso(arq, k=10, m=2.0):
    """Mesmas entradas, conjunto limpo (todos) e teste de rodar_deteccao + rodada4. None = poucos erros."""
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
    r = {}
    r["softmax"] = 1 - prob[i_te].max(1)
    r["doctor"] = 1 - (prob[i_te] ** 2).sum(1)
    T = af.temperatura(prob[i_sub], y[i_sub])                       # temperatura escolhida no conjunto limpo
    pT = af.aplicar_temperatura(prob, T)
    r["doctor_T"] = 1 - (pT[i_te] ** 2).sum(1)
    r["relu"] = de.rel_u(prob[i_sub], etr, prob[i_te], seed)
    r["confidnet"] = de.confidnet(Hpen[i_sub], prob[i_sub, y[i_sub]], Hpen[i_te], seed)
    rapido = os.environ.get("SELETIVA_SEM_V9") == "1"                # confirmação: pula a v9 e a v9-z (TSK lentos)
    if rapido:
        r["v9"], L9, lam9 = np.zeros(len(i_te)), np.nan, np.nan
    else:
        r["v9"], L9, lam9, _ = de.fis_risco_escolhido(Fn[i_sub], etr, Fn[i_te], "tsk", seed)
    Hs = StandardScaler().fit(Hpen[i_sub]).transform(Hpen)        # vizinhos limpos, como em rodada4
    pos = np.full(len(y), -1); pos[i_sub] = np.arange(len(i_sub))
    viz = de.knn_fuzzy(Hs[i_sub], y[i_sub], Hs, K, k=k, m=m, pos_ref=pos)[ar, yhat]
    F21 = np.column_stack([F, viz]); Fn21 = de.ecdf_cols(F21[i_fis], F21)
    r["lr_viz"] = de.lr_binaria(Fn21[i_sub], etr, Fn21[i_te], seed)
    if rapido:
        r["v9z"], L, lam, regras = np.zeros(len(i_te)), np.nan, np.nan, {"termos_media": np.nan}
    else:
        r["v9z"], L, lam, fis = de.fis_risco_escolhido(Fn21[i_sub], etr, Fn21[i_te], "tsk", seed)
        regras = de.interpretar_tsk(fis)
    return dict(**{f"r_{c}": v for c, v in r.items()}, erro=ete, temperatura=T, L_v9z=L, lam_v9z=lam, L_v9=L9, lam_v9=lam9,
                termos_por_regra=regras["termos_media"], dataset=os.path.basename(arq).split("__")[0],
                semente=seed, ruido=float(d["ruido"]), n_limpos=len(i_sub), K=K)


# ---------------------------------------------------------------- 1b) v9-z0: poucas regras de ordem 0, poucos termos
NOMES_ENTRADAS = list(de.V9_GLOBAIS) + [f"{c} (classe prevista)" for c in de.V9_CLASSE] + \
    ["margem do softmax", "entropia do softmax", "vizinhos limpos concordam"]
CONFIGS_Z0 = [(L, k) for L in (4, 5, 6) for k in (2, 3, 4)]


def entradas_v9z(arq, k=10, m=2.0):
    """As 21 entradas da v9-z (normalizadas pela ECDF do conjunto limpo), o conjunto limpo, o teste e os erros."""
    d = np.load(arq)
    y, yhat, prob, Hpen = d["y"], d["yhat"], d["prob"], d["Hpen"]
    i_fis, i_te, seed, K = d["i_fis"], d["i_te"], int(d["seed"]), int(d["K"])
    erro, ar = (yhat != y).astype(int), np.arange(len(y))
    ps_ = np.sort(prob, 1)
    F = np.stack([d[f"g_{c}"] for c in de.V9_GLOBAIS] + [d[f"c_{c}"] for c in de.V9_CLASSE]
                 + [ps_[:, -1] - ps_[:, -2], -(prob * np.log(prob + de.EPS)).sum(1)], 1)
    i_sub = af.subamostrar(y, i_fis, None, seed)
    Hs = StandardScaler().fit(Hpen[i_sub]).transform(Hpen)
    pos = np.full(len(y), -1); pos[i_sub] = np.arange(len(i_sub))
    viz = de.knn_fuzzy(Hs[i_sub], y[i_sub], Hs, K, k=k, m=m, pos_ref=pos)[ar, yhat]
    F21 = np.column_stack([F, viz]); Fn21 = de.ecdf_cols(F21[i_fis], F21)
    return Fn21[i_sub], erro[i_sub], Fn21[i_te], erro[i_te], seed, float(d["ruido"])


def _treinar_mascarado(fis, Xt, et, i_tr, i_va, epocas, lr):
    """Perda logística, guarda a melhor época na validação interna (como treinar_tsk0, sem penalização)."""
    import torch
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    opt = torch.optim.Adam(fis.parameters(), lr=lr)
    melhor, estado = np.inf, None
    for ep in range(epocas):
        opt.zero_grad(); bce(fis(Xt[i_tr]), et[i_tr]).backward(); opt.step()
        if ep % 10 == 9:
            with torch.no_grad():
                nll = bce(fis(Xt[i_va]), et[i_va]).item()
            if nll < melhor:
                melhor, estado = nll, {q: v.clone() for q, v in fis.state_dict().items()}
    fis.load_state_dict(estado)
    return melhor


def tsk0_teto(Xtr, etr, Xte, L, k, seed, epocas=300, p0=4.0):
    """Ordem 0 com L regras fixas e exatamente k termos por regra: treina as L regras com todas as entradas, mantém em
    cada regra as k entradas cuja pertinência mais varia em [0, 1], deixa as outras planas e reajusta. Nenhuma regra
    some (ao contrário da poda por limiar da rodada 4). Devolve (risco no teste, modelo)."""
    import torch
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    Xt, et = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(etr, dtype=torch.float32)
    N = len(et)
    ie, ia = torch.where(et == 1)[0], torch.where(et == 0)[0]
    pega = lambda idx, q: idx[torch.randint(len(idx), (q,), generator=g)] if len(idx) else torch.randint(N, (q,), generator=g)
    taxa = float(et.mean().clamp(0.01, 0.99))
    fis = de.TSK0Risco(Xt[torch.cat([pega(ie, L - L // 2), pega(ia, L // 2)])], np.log(taxa / (1 - taxa)), p0=p0)
    perm = torch.randperm(N, generator=g); i_tr, i_va = perm[N // 5:], perm[:N // 5]
    _treinar_mascarado(fis, Xt, et, i_tr, i_va, epocas, 0.05)
    with torch.no_grad():                                         # variação da pertinência de cada termo em [0, 1]
        x = torch.linspace(0, 1, 101)
        mu = torch.exp(-0.5 * fis.precisao()[:, :, None] * (x - fis.c[:, :, None]) ** 2)
        var = mu.max(-1).values - mu.min(-1).values
        mask = torch.zeros_like(var); mask.scatter_(1, var.topk(k, dim=1).indices, 1.0)
        fis.mascara.copy_(mask)
    _treinar_mascarado(fis, Xt, et, i_tr, i_va, epocas // 2, 0.02)
    with torch.no_grad():
        return torch.sigmoid(fis(torch.tensor(Xte, dtype=torch.float32))).numpy(), fis


def regras_em_palavras(fis, nomes=NOMES_ENTRADAS):
    """Cada regra como texto: 'SE <entrada> é baixa/média/alta (centro em percentil) E ... ENTÃO risco = r'."""
    import torch
    with torch.no_grad():
        c, msk, a = fis.c.numpy(), fis.mascara.numpy(), torch.sigmoid(fis.a).numpy()
    rotulo = lambda v: "baixa" if v < 1 / 3 else ("média" if v < 2 / 3 else "alta")
    linhas = []
    for l in np.argsort(-a):
        termos = [f"{nomes[j]} é {rotulo(c[l, j])} (perto do percentil {100 * np.clip(c[l, j], 0, 1):.0f})"
                  for j in np.nonzero(msk[l])[0]]
        linhas.append(f"SE {' E '.join(termos) if termos else 'qualquer caso'} ENTÃO risco de erro = {a[l]:.2f}")
    return linhas


def riscos_z0_caso(arq):
    Xtr, etr, Xte, ete, seed, ruido = entradas_v9z(arq)
    if not (2 <= etr.sum() <= len(etr) - 2 and 0 < ete.sum() < len(ete)):
        return None
    out = dict(erro=ete, dataset=os.path.basename(arq).split("__")[0], semente=seed, ruido=ruido)
    for L, k in CONFIGS_Z0:
        r, fis = tsk0_teto(Xtr, etr, Xte, L, k, seed)
        out[f"r_v9z0_L{L}_k{k}"] = r
        out[f"c_L{L}_k{k}"] = fis.c.detach().numpy(); out[f"m_L{L}_k{k}"] = fis.mascara.numpy()
        out[f"a_L{L}_k{k}"] = fis.a.detach().numpy(); out[f"p_L{L}_k{k}"] = fis.precisao().detach().numpy()
    return out


# ---------------------------------------------------------------- 2) classificação seletiva
def acuracia_aceitos(risco, erro, cobertura):
    """Aceita a fração `cobertura` de menor risco (desempate pela ordem, estável) e devolve a acurácia entre eles."""
    n = max(1, int(np.ceil(cobertura * len(erro))))
    return 1 - erro[np.argsort(risco, kind="stable")[:n]].mean()


def cobertura_para_alvo(risco, erro, alvo):
    """Maior fração aceita cujo erro entre os aceitos fica <= alvo (0 se nem o primeiro exemplo cumpre)."""
    e = erro[np.argsort(risco, kind="stable")].astype(float)
    erro_ac = np.cumsum(e) / np.arange(1, len(e) + 1)
    ok = np.nonzero(erro_ac <= alvo + 1e-12)[0]
    return 0.0 if len(ok) == 0 else (ok.max() + 1) / len(e)


def seletiva_caso(z):
    erro = z["erro"]
    base = dict(dataset=str(z["dataset"]), semente=int(z["semente"]), ruido=float(z["ruido"]), n_teste=len(erro),
                erros_teste=int(erro.sum()), acuracia_rede=1 - erro.mean())
    alvo = erro.mean() / 2                                          # cortar o erro da rede pela metade
    linhas = []
    riscos = {c: z[f"r_{c}"] for c in METODOS}
    for chave in z:                                                  # configurações da v9-z0, se o arquivo extra veio
        if chave.startswith("r_v9z0_"):
            resto = chave[len("r_v9z0_"):]
            partes = resto.split("_")
            rot = (f"v9-z0 ({partes[0][1:]} regras, {partes[1][1:]} termos)" if len(partes) == 2 and partes[0][:1] == "L"
                   and partes[1][:1] == "k" else f"v9-z0 {resto}")
            riscos[chave[2:]] = z[chave]
            METODOS.setdefault(chave[2:], rot)
    riscos["ideal"] = erro.astype(float)                             # aceita todos os acertos antes dos erros
    for c, risco in riscos.items():
        lin = dict(base, metodo=METODOS.get(c, "ideal (todos os acertos primeiro)"))
        for cob in COBERTURAS:
            lin[f"acc_{int(cob * 100)}"] = acuracia_aceitos(risco, erro, cob)
        lin["cobertura_meio_erro"] = cobertura_para_alvo(risco, erro, alvo)
        if c != "ideal":
            lin.update(de.avaliar_risco(risco, erro, probabilidade=False))
        linhas.append(lin)
    return linhas


def main():
    ap = argparse.ArgumentParser(description="v9-z: classificação seletiva com a v9 + vizinhos limpos")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("riscos"); a1.add_argument("caches", nargs="+"); a1.add_argument("--saida", required=True)
    a1.add_argument("--parte", default="1/1")
    a2 = sub.add_parser("seletiva"); a2.add_argument("riscos"); a2.add_argument("--saida", required=True)
    a2.add_argument("--extra", default="", help="pasta com os riscos da v9-z0 (comando riscos0), juntados por caso")
    a2.add_argument("--nome", default="seletiva_v9z.csv")
    a3 = sub.add_parser("riscos0"); a3.add_argument("caches", nargs="+"); a3.add_argument("--saida", required=True)
    a3.add_argument("--parte", default="1/1")
    a = ap.parse_args()
    if a.cmd in ("riscos", "riscos0"):
        os.makedirs(a.saida, exist_ok=True)
        i, n = map(int, a.parte.split("/"))
        arqs = sorted(f for c in a.caches for f in glob.glob(os.path.join(c, "*.npz")))[i - 1::n]
        fazer = riscos_caso if a.cmd == "riscos" else riscos_z0_caso
        for f in arqs:
            alvo = os.path.join(a.saida, os.path.basename(f))
            if os.path.exists(alvo):
                continue
            t0 = time.time(); z = fazer(f)
            if z is None:
                np.savez(alvo, pulado=True)
            else:
                np.savez_compressed(alvo, **z)
            print(f"riscos {os.path.basename(f)} ({time.time() - t0:.0f}s)", flush=True)
    else:
        os.makedirs(a.saida, exist_ok=True)
        linhas = []
        for f in sorted(glob.glob(os.path.join(a.riscos, "*.npz"))):
            z = np.load(f)
            if "pulado" in z.files:
                continue
            z = dict(z)
            if a.extra:
                z2 = np.load(os.path.join(a.extra, os.path.basename(f)))
                assert np.array_equal(z2["erro"], z["erro"]), f"teste diferente em {f}"
                z.update({q: z2[q] for q in z2.files if q.startswith("r_v9z0_")})
            linhas += seletiva_caso(z)
        pd.DataFrame(linhas).to_csv(os.path.join(a.saida, a.nome), index=False)
        print(f"{len(linhas)} linhas")


if __name__ == "__main__":
    main()
