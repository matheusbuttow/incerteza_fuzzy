"""Agente A: tentativas de melhorar a v9-z0 (TSK de ordem 0 com <= 6 regras e <= 4 termos por regra).

NOTA: por orçamento de tempo, a rodada final (função `caso`) só roda base, var_r1, var_rs2 (2 inicializações),
abl_r1 e voc8_var, todas com L=6, k=4. A lista abaixo é o plano inicial (testado só em 2 casos).

Tudo é escolhido só com o conjunto LIMPO de treino (validação interna = 20% dele); o teste só é usado para avaliar.
Variantes (todas L=6 regras, k=4 termos por regra; 'L4k3' = 4 regras, 3 termos):
  base       se.tsk0_teto (método atual), sem mudança
  var_r1     reimplementação: 1 inicialização, termos escolhidos pela variação da pertinência (= base, outra semente)
  var_rs     3 inicializações, fica a de menor log-loss de validação (critério da base)
  varA_rs    3 inicializações, importância = variação x |a_l - média ponderada de a|
  abl_r1     poda progressiva por ablação (21 -> 8 -> k termos por regra; remove o termo cuja retirada menos piora a
             log-loss no conjunto limpo), 1 inicialização
  abl_rs     o mesmo com 3 inicializações (escolha pela log-loss de validação)
  voc_abl_rs vocabulário de 8 entradas (|coef| da logística L1 no conjunto limpo), depois abl_rs nessas 8
  voc_var_rs vocabulário de 8 entradas, termos pela variação, 3 inicializações
  p0 escolhido entre {2, 4, 8} pela validação é testado em 'abl_p0' (1 inicialização por p0)

    python agente_A.py rodar   [--max-casos N]      # um caso por vez, guarda um npz por caso (retoma se cair)
    python agente_A.py analisar                      # tabela, vitórias/derrotas, Wilcoxon, CSV, riscos das melhores
"""
import glob
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, "/home/claude/incerteza_fuzzy/cabeca_fuzzy")
import torch  # noqa: E402

torch.set_num_threads(1)
import deteccao_erro as de  # noqa: E402
import seletiva as se  # noqa: E402

W = os.environ.get("CS_WORKDIR", "/root/claude-science-work/claude-042486f3") + "/.cache"
CACHE = W + "/v9_r3/cache"
RIVAIS = W + "/v9z/riscos"
SAIDA = W + "/v9z0_agenteA"
CASOS = SAIDA + "/casos"
bce = torch.nn.functional.binary_cross_entropy_with_logits


def arquivos():
    fs = sorted(glob.glob(CACHE + "/*__r40.npz"))
    sem = lambda f: int(os.path.basename(f).split("__s")[1].split("__")[0])
    return sorted(fs, key=lambda f: ([1, 2, 7, 42, 2026].index(sem(f)), f))   # semente por semente


# ---------------------------------------------------------------- modelo
def novo_fis(Xt, et, L, p0, g):
    N = len(et)
    ie, ia = torch.where(et == 1)[0], torch.where(et == 0)[0]
    pega = lambda idx, q: idx[torch.randint(len(idx), (q,), generator=g)] if len(idx) else torch.randint(N, (q,), generator=g)
    taxa = float(et.mean().clamp(0.01, 0.99))
    return de.TSK0Risco(Xt[torch.cat([pega(ie, L - L // 2), pega(ia, L // 2)])], np.log(taxa / (1 - taxa)), p0=p0)


def variacao(fis):
    with torch.no_grad():
        x = torch.linspace(0, 1, 101)
        mu = torch.exp(-0.5 * fis.precisao()[:, :, None] * (x - fis.c[:, :, None]) ** 2)
        return mu.max(-1).values - mu.min(-1).values


def mascara_topk(fis, score, k):
    with torch.no_grad():
        s = score.clone(); s[fis.mascara == 0] = -np.inf
        m = torch.zeros_like(s); m.scatter_(1, s.topk(k, dim=1).indices, 1.0)
        fis.mascara.copy_(m * fis.mascara)


def score_varA(fis, Xt):
    """variação x |a_l - média de a ponderada pela força média das regras|: termos de regras com consequente perto do
    'nível médio' pouco mudam a saída."""
    with torch.no_grad():
        d = fis.precisao() * (Xt[:, None, :] - fis.c) ** 2
        w = torch.softmax(-0.5 * d.sum(-1), -1).mean(0)
        abar = (w * fis.a).sum()
        return variacao(fis) * (fis.a - abar).abs()[:, None]


def score_ablacao(fis, Xt, et):
    """Aumento da log-loss (no conjunto limpo inteiro) quando o termo (l, j) é retirado (fica plano)."""
    with torch.no_grad():
        base = bce(fis(Xt), et).item()
        s = torch.full_like(fis.mascara, -np.inf)
        m0 = fis.mascara.clone()
        for l, j in zip(*torch.nonzero(m0, as_tuple=True)):
            fis.mascara[l, j] = 0.0
            s[l, j] = bce(fis(Xt), et).item() - base
            fis.mascara[l, j] = 1.0
        fis.mascara.copy_(m0)
        return s


def ajusta(Xtr, etr, L, k, seed, ini, modo, p0=4.0, epocas=300):
    """Uma inicialização ('ini'), divisão de validação fixa pela semente do caso. Devolve (val nll, fis)."""
    torch.manual_seed(seed + 1000 * ini)
    Xt, et = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(etr, dtype=torch.float32)
    N = len(et)
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(seed + 99))
    i_tr, i_va = perm[N // 5:], perm[:N // 5]
    fis = novo_fis(Xt, et, L, p0, torch.Generator().manual_seed(seed + 1000 * ini))
    se._treinar_mascarado(fis, Xt, et, i_tr, i_va, epocas, 0.05)
    return fis, Xt, et, i_tr, i_va


def poda_e_reajusta(fis, Xt, et, i_tr, i_va, k, modo, epocas=300):
    if modo == "var":
        mascara_topk(fis, variacao(fis), k)
    elif modo == "varA":
        mascara_topk(fis, score_varA(fis, Xt), k)
    elif modo == "abl":
        n = fis.mascara.shape[1]
        for m in [q for q in (8,) if k < q < n]:
            mascara_topk(fis, score_ablacao(fis, Xt, et), m)
            se._treinar_mascarado(fis, Xt, et, i_tr, i_va, epocas // 3, 0.02)
        mascara_topk(fis, score_ablacao(fis, Xt, et), k)
    nll = se._treinar_mascarado(fis, Xt, et, i_tr, i_va, epocas // 2, 0.02)
    return nll, fis


def copia(fis):
    novo = de.TSK0Risco(fis.c.detach().clone(), 0.0)
    novo.load_state_dict({q: v.clone() for q, v in fis.state_dict().items()})
    return novo


def vocabulario(Xtr, etr, seed, m=8):
    from sklearn.linear_model import LogisticRegressionCV
    lr = LogisticRegressionCV(Cs=10, cv=3, penalty="l1", solver="liblinear", scoring="neg_log_loss",
                              random_state=seed).fit(Xtr, etr)
    coef = np.abs(lr.coef_[0])
    return np.sort(np.argsort(-coef, kind="stable")[:m])


def pacote(fis, cols, n=21):
    """c, máscara, a, precisão expandidos para as 21 entradas (colunas fora do vocabulário = planas)."""
    L = fis.c.shape[0]
    c, m, p = np.zeros((L, n)), np.zeros((L, n)), np.zeros((L, n))
    c[:, cols] = fis.c.detach().numpy(); m[:, cols] = fis.mascara.numpy(); p[:, cols] = fis.precisao().detach().numpy()
    return c, m, fis.a.detach().numpy(), p


def caso(arq):
    """Versão enxuta (orçamento de tempo): base L6k4; 2 inicializações com todas as entradas (var nas duas, abl só na
    primeira); vocabulário de 8 entradas com var (1 inicialização)."""
    import warnings
    warnings.filterwarnings("ignore")
    Xtr, etr, Xte, ete, seed, ruido = se.entradas_v9z(arq)
    if not (2 <= etr.sum() <= len(etr) - 2 and 0 < ete.sum() < len(ete)):
        return None
    Xv = torch.tensor(Xte, dtype=torch.float32)
    risco = lambda f, cols: torch.sigmoid(f(Xv[:, cols])).detach().numpy()
    out, mods, allc = dict(erro=ete, seed=seed), {}, np.arange(21)
    r, f = se.tsk0_teto(Xtr, etr, Xte, 6, 4, seed); out["r_base"] = r; mods["base"] = (f, allc)
    var = []
    for ini in range(2):
        fis0, Xt, et, i_tr, i_va = ajusta(Xtr, etr, 6, 4, seed, ini, None)
        if ini == 0:
            nll, f = poda_e_reajusta(copia(fis0), Xt, et, i_tr, i_va, 4, "abl")
            out["r_abl_r1"] = risco(f, allc); mods["abl_r1"] = (f, allc); out["nll_abl_r1"] = nll
        var.append(poda_e_reajusta(fis0, Xt, et, i_tr, i_va, 4, "var"))
    out["r_var_r1"] = risco(var[0][1], allc); mods["var_r1"] = (var[0][1], allc)
    fb = min(var, key=lambda t: t[0])[1]
    out["r_var_rs2"] = risco(fb, allc); mods["var_rs2"] = (fb, allc)
    out["nll_var"] = [t[0] for t in var]
    cols = vocabulario(Xtr, etr, seed); out["vocab"] = cols
    fis0, Xt, et, i_tr, i_va = ajusta(Xtr[:, cols], etr, 6, 4, seed, 0, None)
    nll, f = poda_e_reajusta(fis0, Xt, et, i_tr, i_va, 4, "var")
    out["r_voc8_var"] = risco(f, cols); mods["voc8_var"] = (f, cols); out["nll_voc8_var"] = nll
    for nm, (f, cs) in mods.items():
        c, m, a, p = pacote(f, cs)
        out[f"c_{nm}"], out[f"m_{nm}"], out[f"a_{nm}"], out[f"p_{nm}"] = c, m, a, p
    return out


def rodar(max_casos=None):
    os.makedirs(CASOS, exist_ok=True)
    fs = arquivos()[:max_casos]
    t0 = time.time()
    for i, arq in enumerate(fs):
        dest = os.path.join(CASOS, os.path.basename(arq))
        if os.path.exists(dest):
            continue
        t = time.time()
        out = caso(arq)
        np.savez(dest, **(out if out is not None else dict(pulado=1)))
        print(f"{i + 1}/{len(fs)} {os.path.basename(arq)} {time.time() - t:.1f}s (total {time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------- análise
def analisar():
    import pandas as pd
    from scipy.stats import wilcoxon
    from sklearn.metrics import roc_auc_score
    linhas, termos = [], []
    for f in sorted(glob.glob(CASOS + "/*.npz")):
        d = np.load(f); nm = os.path.basename(f)
        if "pulado" in d.files:
            continue
        rv = np.load(os.path.join(RIVAIS, nm))
        if "pulado" in rv.files:
            continue
        assert np.array_equal(d["erro"], rv["erro"]), nm
        e = d["erro"]
        riscos = {k[2:]: d[k] for k in d.files if k.startswith("r_")}
        riscos.update({k: rv["r_" + k] for k in ("v9z", "softmax", "lr_viz", "confidnet")})
        for met, r in riscos.items():
            linhas.append(dict(dataset=nm.split("__")[0], arquivo=nm, metodo=met, auroc=roc_auc_score(e, r),
                               acc_80=se.acuracia_aceitos(r, e, 0.8)))
        for k in d.files:
            if k.startswith("m_"):
                termos.append(dict(metodo=k[2:], termos_media=d[k].sum(1).mean(), termos_max=d[k].sum(1).max(),
                                   regras=d[k].shape[0]))
    df = pd.DataFrame(linhas)
    pords = df.groupby(["dataset", "metodo"])[["auroc", "acc_80"]].mean().reset_index()
    pords.to_csv(SAIDA + "/resumo_por_dataset.csv", index=False)
    n_casos = df.groupby("metodo").size()
    tab = pords.groupby("metodo")[["auroc", "acc_80"]].mean()
    tab["n_casos"] = n_casos
    for ref in ("v9z", "base"):
        for met_ in ("auroc", "acc_80"):
            piv = pords.pivot(index="dataset", columns="metodo", values=met_)
            v, l, p = [], [], []
            for m in tab.index:
                dlt = piv[m] - piv[ref]
                v.append(int((dlt > 1e-12).sum())); l.append(int((dlt < -1e-12).sum()))
                p.append(np.nan if m == ref or np.allclose(dlt, 0) else wilcoxon(piv[m], piv[ref]).pvalue)
            tab[f"{met_}_V/D_vs_{ref}"] = [f"{a}/{b}" for a, b in zip(v, l)]
            tab[f"{met_}_p_vs_{ref}"] = p
    tab = tab.sort_values("auroc", ascending=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(f"datasets: {pords.dataset.nunique()}, casos por método:\n{n_casos.to_string()}")
    print(tab.round(4).to_string())
    tab.to_csv(SAIDA + "/tabela_medias_r40.csv")
    tt = pd.DataFrame(termos).groupby("metodo").agg(regras=("regras", "mean"), termos_media=("termos_media", "mean"),
                                                    termos_max=("termos_max", "max"))
    print(tt.to_string())
    return df, pords, tab


def salvar_riscos(nomes):
    """nomes: {variante interna: shortname}; grava riscos/<arquivo> com erro e r_v9z0_A_<shortname>."""
    os.makedirs(SAIDA + "/riscos", exist_ok=True)
    for f in sorted(glob.glob(CASOS + "/*.npz")):
        d = np.load(f)
        if "pulado" in d.files:
            np.savez(os.path.join(SAIDA, "riscos", os.path.basename(f)), pulado=1); continue
        np.savez(os.path.join(SAIDA, "riscos", os.path.basename(f)), erro=d["erro"],
                 **{f"r_v9z0_A_{s}": d[f"r_{v}"] for v, s in nomes.items()})


def regras_caso(arq_caso, variante):
    d = np.load(arq_caso)
    c, m, a = d[f"c_{variante}"], d[f"m_{variante}"], 1 / (1 + np.exp(-d[f"a_{variante}"]))
    p = d[f"p_{variante}"]
    rot = lambda v: "low" if v < 1 / 3 else ("medium" if v < 2 / 3 else "high")
    out = []
    for l in np.argsort(-a):
        t = [f"{se.NOMES_ENTRADAS[j]} is {rot(c[l, j])} (centre pct {100 * np.clip(c[l, j], 0, 1):.0f}, "
             f"width sd={1 / np.sqrt(max(p[l, j], 1e-9)):.2f})" for j in np.nonzero(m[l])[0]]
        out.append(f"IF {' AND '.join(t) if t else 'anything'} THEN risk = {a[l]:.2f}")
    return out


if __name__ == "__main__":
    if sys.argv[1] == "rodar":
        rodar(int(sys.argv[sys.argv.index("--max-casos") + 1]) if "--max-casos" in sys.argv else None)
    elif sys.argv[1] == "analisar":
        analisar()
