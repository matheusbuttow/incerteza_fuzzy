"""v9: detectar quando a rede errou, com um sistema fuzzy de risco ao lado da softmax.

A rede decide a classe; o detector diz o risco de a resposta estar errada (alvo: y_hat != y, aprendido no conjunto
de rótulos limpos). Duas etapas, para poder ajustar os detectores sem retreinar redes:

    # 1) treina a rede (rótulos ruidosos, parada antecipada) e guarda sondas e features
    python deteccao_erro.py extrair dados/*.csv --ruido 0 0.2 0.4 --sementes 42 7 2026 1 2 --cache cache_v9
    # 2) treina os detectores a partir do que foi guardado
    python deteccao_erro.py detectar cache_v9 --limpos 50 todos --saida resultados_v9

Reaproveita de analise_features.py: dividir, com_ruido, treinar_rede, ler_rede, treinar_sondas, aplicar_sondas,
metricas, familiaridade, subamostrar, SCBRFClasse e TSKClasse.
"""
import argparse, glob, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # analise_features.py fica na mesma pasta
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.linear_model import LogisticRegressionCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
import analise_features as af

EPS = 1e-6
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))

# entradas da v9: nomes legíveis (globais e da classe prevista)
V9_GLOBAIS = ["p", "H_media", "A", "J", "D", "TV", "curvatura", "suporte_contra", "coerencia", "esforco_tardio", "nu", "delta"]
V9_CLASSE = ["A_k", "margem_escore_k", "meio_k", "estabiliza_k", "subida_k", "suporte_contra_k"]
V9_REDE = ["margem_rede", "entropia_rede"]                    # rodada 2: margem e entropia da softmax da rede
V9_NOMES = V9_GLOBAIS + V9_CLASSE + V9_REDE
GRADE_V9 = [(L, lam) for L in (1, 4, 8) for lam in (0.0, 1.0, 10.0)]   # rodada 2: lam puxa as regras para a logística

# ---------------------------------------------------------------- 1) extrair: rede + sondas + features
def extrair(caminho, seed, ruido, pasta):
    nome = os.path.splitext(os.path.basename(caminho))[0]
    arq = os.path.join(pasta, f"{nome}__s{seed}__r{int(round(ruido * 100))}.npz")
    if os.path.exists(arq):
        return arq
    X, y = af.ler_csv(caminho)
    K = int(y.max()) + 1
    X, i_rede, i_fis, i_te = af.dividir(X, y, seed)
    y_rede = af.com_ruido(y, i_rede, ruido, K, seed)
    rede = af.treinar_rede(X[i_rede], y_rede[i_rede], K, seed, parada=True)
    prob, camadas = af.ler_rede(rede, X)
    yhat = prob.argmax(1)
    i_ref = i_rede[:5000]
    sondas = af.treinar_sondas([A[i_ref] for A in camadas], yhat[i_ref])
    P = af.aplicar_sondas(sondas, camadas, K)
    gl, pc = af.metricas(P, prob, yhat)
    Hpen = camadas[-1]
    _, dref = af.familiaridade(Hpen[i_ref], yhat[i_ref], Hpen[i_ref], yhat[i_ref], mesmo=True)
    nu, dist = af.familiaridade(Hpen, yhat, Hpen[i_ref], yhat[i_ref])
    gl["nu"], gl["delta"] = nu, dist / (np.median(dref) + EPS)
    na = lambda M: M[np.arange(len(yhat)), yhat]                  # valor da métrica por classe na classe prevista
    np.savez_compressed(arq, y=y, yhat=yhat, prob=prob, P=P.astype(np.float32), Hpen=Hpen.astype(np.float32),
                        i_fis=i_fis, i_te=i_te, K=K, ruido=ruido, seed=seed,
                        **{f"g_{m}": gl[m] for m in V9_GLOBAIS}, **{f"c_{m}": na(pc[m]) for m in V9_CLASSE})
    return arq

# ---------------------------------------------------------------- 2) detectores
def ecdf_cols(ref, Z):
    return np.stack([np.searchsorted(np.sort(ref[:, j]), Z[:, j], side="right") / len(ref) for j in range(Z.shape[1])], 1)

class FISRisco(nn.Module):
    """Risco de erro com regras fuzzy sobre as entradas normalizadas em [0, 1].
    'tsk': 'Se x é A_l então logit(erro) = theta_l . x + b_l' (com L = 1, uma logística).
    'cc':  'Se x é A_l então erro com peso RW_l,erro e acerto com peso RW_l,acerto'; o passo 3 junta as regras de
           cada saída com a CC-integral (cópula mínimo, medida de potência com q aprendido por saída)."""
    def __init__(self, centros, modelo):
        super().__init__()
        self.modelo = modelo
        self.nucleo = af.TSKClasse(centros, 2) if modelo == "tsk" else af.SCBRFClasse(centros, 2, "cc")

    def forward(self, X):                                          # X (N, n) -> logits (N, 2): [acerto, erro]
        return self.nucleo(X[:, None, :].expand(-1, 2, -1))

def treinar_fis_risco(Xtr, etr, Xte, modelo, L, lam, seed, i_val=None, epocas=300, devolver=False, inicio=None):
    """inicio (rodada 2, só TSK): (w, b) de uma logística; todas as regras começam com essa conclusão e a
    penalização puxa as conclusões de volta para ela. Assim a v9 parte da logística e só se afasta se ajudar."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    Xt, et, Xv_te = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(etr), torch.tensor(Xte, dtype=torch.float32)
    N = len(et)
    # centros: metade de exemplos com erro, metade de acerto (quando houver)
    ie, ia = torch.where(et == 1)[0], torch.where(et == 0)[0]
    pega = lambda idx, k: idx[torch.randint(len(idx), (k,), generator=g)] if len(idx) else torch.randint(N, (k,), generator=g)
    centros = Xt[torch.cat([pega(ie, L - L // 2), pega(ia, L // 2)])]
    fis = FISRisco(centros, modelo)
    if modelo == "tsk" and inicio is not None:
        with torch.no_grad():
            fis.nucleo.theta[:, 1, :] = torch.tensor(inicio[0], dtype=torch.float32)
            fis.nucleo.b[:, 1] = float(inicio[1])
    c0, s0 = fis.nucleo.c.detach().clone(), fis.nucleo.log_s.detach().clone()
    th0 = fis.nucleo.theta.detach().clone() if hasattr(fis.nucleo, "theta") else None
    b0 = fis.nucleo.b.detach().clone() if hasattr(fis.nucleo, "b") else None
    opt = torch.optim.Adam(fis.parameters(), lr=0.05)
    perm = torch.randperm(N, generator=g)
    i_tr, i_va = perm[N // 5:], perm[:N // 5]
    if i_val is not None:
        m = torch.zeros(N, dtype=torch.bool); m[torch.as_tensor(i_val)] = True
        i_tr, i_va = torch.where(~m)[0], torch.where(m)[0]
    def pen():
        if lam <= 0:
            return 0.0
        p = ((fis.nucleo.c - c0) ** 2).mean() + ((fis.nucleo.log_s - s0) ** 2).mean()
        if hasattr(fis.nucleo, "theta"):
            p = p + ((fis.nucleo.theta - th0) ** 2).mean() + ((fis.nucleo.b - b0) ** 2).mean()
        return lam * p
    melhor, estado = np.inf, None
    for ep in range(epocas):
        opt.zero_grad()
        (nn.functional.cross_entropy(fis(Xt[i_tr]), et[i_tr]) + pen()).backward()
        opt.step()
        if ep % 10 == 9:
            with torch.no_grad():
                nll = nn.functional.cross_entropy(fis(Xt[i_va]), et[i_va]).item()
            if nll < melhor:
                melhor, estado = nll, {k: v.clone() for k, v in fis.state_dict().items()}
    fis.load_state_dict(estado)
    with torch.no_grad():
        risco = torch.softmax(fis(Xv_te), 1)[:, 1].numpy()
    return (risco, melhor, fis) if devolver else (risco, melhor)

def logistica_crua(Xtr, etr, seed):
    """Logística (C por validação cruzada) devolvida nas unidades das entradas: logit = w . x + b."""
    esc = StandardScaler().fit(Xtr)
    m = LogisticRegressionCV(Cs=[0.001, 0.01, 0.1, 1, 10, 100], cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                             scoring="neg_log_loss", max_iter=5000).fit(esc.transform(Xtr), etr)
    sd = esc.scale_ + EPS
    w = m.coef_[0] / sd
    return w, float(m.intercept_[0] - (m.coef_[0] * esc.mean_ / sd).sum())

def fis_risco_escolhido(Xtr, etr, Xte, modelo, seed, dobras=3):
    """Escolhe (L, lam) pela NLL média numa validação cruzada estratificada no conjunto limpo; treina de novo."""
    cv = StratifiedKFold(dobras, shuffle=True, random_state=seed)
    partes = [va for _, va in cv.split(np.zeros(len(etr)), etr)]
    inicios = [None] * dobras
    if modelo == "tsk":                                            # logística de cada dobra, sem ver a validação dela
        inicios = [logistica_crua(np.delete(Xtr, va, 0), np.delete(etr, va), seed) for va in partes]
    melhor = None
    for L, lam in GRADE_V9:
        nll = np.mean([treinar_fis_risco(Xtr, etr, Xte, modelo, L, lam, seed, i_val=va, inicio=inicios[k])[1]
                       for k, va in enumerate(partes)])
        if melhor is None or nll < melhor[0]:
            melhor = (nll, L, lam)
    _, L, lam = melhor
    ini = logistica_crua(Xtr, etr, seed) if modelo == "tsk" else None
    risco, _, fis = treinar_fis_risco(Xtr, etr, Xte, modelo, L, lam, seed, devolver=True, inicio=ini)
    return risco, L, lam, fis

def lr_binaria(Xtr, etr, Xte, seed):
    esc = StandardScaler().fit(Xtr)
    m = LogisticRegressionCV(Cs=[0.001, 0.01, 0.1, 1, 10, 100], cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                             scoring="neg_log_loss", max_iter=5000).fit(esc.transform(Xtr), etr)
    return m.predict_proba(esc.transform(Xte))[:, 1]

def gbm_binaria(Xtr, etr, Xte, seed):
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, early_stopping=len(etr) >= 100, random_state=seed)
    return m.fit(Xtr, etr).predict_proba(Xte)[:, 1]

# ---------------------------------------------------------------- 3) métricas do risco
def aurc(risco, erro):
    ordem = np.argsort(risco, kind="stable")                       # aceita primeiro os de menor risco
    e = erro[ordem].astype(float)
    return (np.cumsum(e) / np.arange(1, len(e) + 1)).mean()

def avaliar_risco(risco, erro, probabilidade=True, bins=15):
    r = dict(auroc=roc_auc_score(erro, risco), aupr_erro=average_precision_score(erro, risco), aurc=aurc(risco, erro))
    r["e_aurc"] = r["aurc"] - aurc(erro.astype(float), erro)      # AURC ideal: todos os acertos antes dos erros
    if probabilidade:
        r["brier"] = ((risco - erro) ** 2).mean()
        ece = 0.0
        for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
            m = (risco > lo) & (risco <= hi)
            if m.any():
                ece += m.mean() * abs(erro[m].mean() - risco[m].mean())
        r["ece"] = ece
    return r

# ---------------------------------------------------------------- 4) uma combinação dataset x semente x ruído
def rodar_deteccao(arq, limpos, versoes=("tsk", "cc")):
    d = np.load(arq)
    y, yhat, prob, P, Hpen = d["y"], d["yhat"], d["prob"], d["P"], d["Hpen"]
    i_fis, i_te, seed = d["i_fis"], d["i_te"], int(d["seed"])
    nome = os.path.basename(arq).split("__")[0]
    erro = (yhat != y).astype(int)
    ps_ = np.sort(prob, 1)
    margem_rede, entropia_rede = ps_[:, -1] - ps_[:, -2], -(prob * np.log(prob + EPS)).sum(1)
    F = np.stack([d[f"g_{m}"] for m in V9_GLOBAIS] + [d[f"c_{m}"] for m in V9_CLASSE] + [margem_rede, entropia_rede], 1)
    Fn = ecdf_cols(F[i_fis], F)                                    # normalização com a parte do FIS (sem usar rótulos)
    sondas = P.reshape(len(y), -1)
    ps = np.sort(prob, 1)
    linhas, regras = [], []
    for n in limpos:
        i_sub = af.subamostrar(y, i_fis, n, seed)
        etr, ete = erro[i_sub], erro[i_te]
        rot = "todos" if n is None else str(n)
        base = dict(dataset=nome, semente=seed, ruido=float(d["ruido"]), limpos_por_classe=rot, n_limpos=len(i_sub),
                    erros_treino=int(etr.sum()), erros_teste=int(ete.sum()), n_teste=len(i_te))
        if not (2 <= etr.sum() <= len(etr) - 2 and 0 < ete.sum() < len(ete)):
            continue                                               # sem erros suficientes para aprender ou avaliar
        # temperatura no conjunto limpo
        T = af.temperatura(prob[i_sub], y[i_sub])
        pT = af.aplicar_temperatura(prob, T)
        scores = {
            "softmax (1 - p máx.)": (1 - prob.max(1), True),
            "softmax + temperatura": (1 - pT.max(1), True),
            "entropia": (-(prob * np.log(prob + EPS)).sum(1), False),
            "margem": (-(ps[:, -1] - ps[:, -2]), False),
            "DOCTOR": (1 - (prob ** 2).sum(1), False),
            "distância kNN (δ)": (d["g_delta"], False),
        }
        for k, (s, pr) in scores.items():
            linhas.append(dict(base, metodo=k, **avaliar_risco(s[i_te], ete, probabilidade=pr)))
        aprendidos = {
            "sondas + logística (Chen 2019)": lambda: lr_binaria(sondas[i_sub], etr, sondas[i_te], seed),
            "sondas + boosting (Chen 2019)": lambda: gbm_binaria(sondas[i_sub], etr, sondas[i_te], seed),
            "logística nas features da v9": lambda: lr_binaria(Fn[i_sub], etr, Fn[i_te], seed),
            "logística na penúltima camada": lambda: lr_binaria(Hpen[i_sub], etr, Hpen[i_te], seed),
        }
        for k, f in aprendidos.items():
            linhas.append(dict(base, metodo=k, **avaliar_risco(f(), ete)))
        for modelo in versoes:
            risco, L, lam, fis = fis_risco_escolhido(Fn[i_sub], etr, Fn[i_te], modelo, seed)
            linhas.append(dict(base, metodo=f"v9 fuzzy ({'TSK' if modelo == 'tsk' else 'CC-integral'})", regras_L=L, lam=lam,
                               **avaliar_risco(risco, ete)))
    return linhas

def main():
    ap = argparse.ArgumentParser(description="v9: risco de erro da rede com regras fuzzy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("extrair"); a1.add_argument("csvs", nargs="+")
    a1.add_argument("--ruido", nargs="*", type=float, default=[0.0, 0.2, 0.4])
    a1.add_argument("--sementes", nargs="*", type=int, default=[42, 7, 2026, 1, 2]); a1.add_argument("--cache", required=True)
    a2 = sub.add_parser("detectar"); a2.add_argument("cache"); a2.add_argument("--limpos", nargs="*", default=["50", "todos"])
    a2.add_argument("--saida", required=True); a2.add_argument("--filtro", default="")
    a = ap.parse_args()
    if a.cmd == "extrair":
        os.makedirs(a.cache, exist_ok=True)
        for r in a.ruido:
            for c in a.csvs:
                for s in a.sementes:
                    t0 = time.time(); extrair(c, s, r, a.cache)
                    print(f"extraído {os.path.basename(c)} semente {s} ruído {r:.0%} ({time.time() - t0:.0f}s)", flush=True)
    else:
        os.makedirs(a.saida, exist_ok=True)
        limpos = [None if v == "todos" else int(v) for v in a.limpos]
        arqs = sorted(f for f in glob.glob(os.path.join(a.cache, "*.npz")) if a.filtro in os.path.basename(f))
        linhas = []
        for f in arqs:
            t0 = time.time(); linhas += rodar_deteccao(f, limpos)
            pd.DataFrame(linhas).to_csv(os.path.join(a.saida, "resultados.csv"), index=False)
            print(f"detectado {os.path.basename(f)} ({time.time() - t0:.0f}s)", flush=True)

if __name__ == "__main__":
    main()
