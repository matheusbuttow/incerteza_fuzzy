"""v9: detectar quando a rede errou, com um sistema fuzzy de risco ao lado da softmax.

A rede decide a classe; o detector diz o risco de a resposta estar errada (alvo: y_hat != y, aprendido no conjunto
de rótulos limpos). Duas etapas, para poder ajustar os detectores sem retreinar redes:

    # 1) treina a rede (rótulos ruidosos, parada antecipada) e guarda sondas e features
    python deteccao_erro.py extrair dados/*.csv --ruido 0 0.2 0.4 --sementes 42 7 2026 1 2 --cache cache_v9
    # 2) treina os detectores a partir do que foi guardado
    python deteccao_erro.py detectar cache_v9 --saida resultados_v9
    # 3) estatística com o dataset como unidade (por nível de ruído), separando os datasets de ajuste
    python deteccao_erro.py analisar resultados_v9/resultados*.csv --saida analise_v9

Rodada 3: a rede tem dropout 0,1 e o cache guarda também ensemble (4 redes extras), MC dropout (20 passadas) e X,
para os concorrentes ensemble, MC dropout, Trust Score, REL-U e ConfidNet. Para rodar em paralelo, use --parte 1/2 e
--parte 2/2 em dois terminais (extrair e detectar).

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
@torch.no_grad()
def passadas_mc(rede, X, T, seed):
    """MC dropout: T passadas com só as camadas de Dropout ligadas; devolve a média das probabilidades (N, K)."""
    torch.manual_seed(seed)
    for m in rede.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    Xt = torch.tensor(X)
    media = sum(torch.softmax(rede(Xt), 1) for _ in range(T)) / T
    rede.eval()
    return media.numpy()

def extrair(caminho, seed, ruido, pasta, dropout=0.1, n_ens=4, n_mc=20):
    """Rede base (rótulos ruidosos, parada antecipada, dropout) + sondas + features da v9. Para os concorrentes guarda
    também: as probabilidades de n_ens redes extras (mesmos rótulos, outras sementes), a média de n_mc passadas de
    MC dropout da rede base e os atributos X padronizados (Trust Score)."""
    nome = os.path.splitext(os.path.basename(caminho))[0]
    arq = os.path.join(pasta, f"{nome}__s{seed}__r{int(round(ruido * 100))}.npz")
    if os.path.exists(arq):
        return arq
    X, y = af.ler_csv(caminho)
    K = int(y.max()) + 1
    X, i_rede, i_fis, i_te = af.dividir(X, y, seed)
    y_rede = af.com_ruido(y, i_rede, ruido, K, seed)
    rede = af.treinar_rede(X[i_rede], y_rede[i_rede], K, seed, parada=True, dropout=dropout)
    prob, camadas = af.ler_rede(rede, X)
    prob_ens = np.stack([af.ler_rede(af.treinar_rede(X[i_rede], y_rede[i_rede], K, seed + 1000 * (j + 1), parada=True,
                                                     dropout=dropout), X)[0] for j in range(n_ens)]) if n_ens else np.zeros((0,) + prob.shape)
    prob_mc = passadas_mc(rede, X, n_mc, seed) if (dropout > 0 and n_mc) else prob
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
                        i_fis=i_fis, i_te=i_te, K=K, ruido=ruido, seed=seed, X=X.astype(np.float32),
                        prob_ens=prob_ens.astype(np.float32), prob_mc=prob_mc.astype(np.float32), dropout=dropout,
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

# ---------------------------------------------------------------- concorrentes da literatura (rodada 3)
def _matriz_relu(P, e, lam):
    """REL-U (Dadalto et al., ICLR 2024): D_ij = ReLU(lam E_erro[p_i p_j] - (1 - lam) E_acerto[p_i p_j]), diagonal zero,
    escalada para Tr(D D^T) = K. Risco = p D p^T (maior = mais provável que a rede errou)."""
    Pe, Pa = P[e == 1], P[e == 0]
    D = np.maximum(lam * (Pe.T @ Pe) / len(Pe) - (1 - lam) * (Pa.T @ Pa) / len(Pa), 0.0)
    np.fill_diagonal(D, 0.0)
    norma = np.sqrt((D * D).sum())
    return D * np.sqrt(len(D)) / norma if norma > 0 else D

def rel_u(Ptr, etr, Pte, seed, grade=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), dobras=3):
    """lam escolhido pelo AUROC médio numa validação cruzada estratificada no conjunto limpo (sem temperatura nem
    perturbação da entrada: o cenário 'caixa-preta' do artigo)."""
    risco = lambda D, P: np.einsum("ni,ij,nj->n", P, D, P)
    cv = StratifiedKFold(dobras, shuffle=True, random_state=seed)
    melhor = (-1.0, 0.5)
    for lam in grade:
        aucs = []
        for tr, va in cv.split(Ptr, etr):
            if 0 < etr[tr].sum() < len(tr) and 0 < etr[va].sum() < len(va):
                aucs.append(roc_auc_score(etr[va], risco(_matriz_relu(Ptr[tr], etr[tr], lam), Ptr[va])))
        if aucs and np.mean(aucs) > melhor[0]:
            melhor = (np.mean(aucs), lam)
    return risco(_matriz_relu(Ptr, etr, melhor[1]), Pte)

def trust_score(Xc, yc, Xte, yhat_te, K, k=10, alfa=0.1):
    """Trust Score (Jiang et al., NeurIPS 2018) com o conjunto limpo: cada classe vira seu conjunto de alta densidade
    (tira a fração alfa de pontos com maior raio de k vizinhos, se a classe tiver 20 ou mais); risco = distância à
    classe prevista / distância à classe mais próxima entre as outras (o inverso do trust score)."""
    from sklearn.neighbors import NearestNeighbors
    dist = np.full((len(Xte), K), np.inf)
    for c in range(K):
        A = Xc[yc == c]
        if len(A) == 0:
            continue
        if alfa > 0 and len(A) >= 20:
            kk = min(k, len(A) - 1)
            raio = NearestNeighbors(n_neighbors=kk + 1).fit(A).kneighbors(A)[0][:, -1]
            A = A[raio <= np.quantile(raio, 1 - alfa)]
        dist[:, c] = NearestNeighbors(n_neighbors=1).fit(A).kneighbors(Xte)[0][:, 0]
    ar = np.arange(len(Xte))
    d_prev = dist[ar, yhat_te]
    outras = dist.copy(); outras[ar, yhat_te] = np.inf
    d_outra = outras.min(1)
    return np.where(np.isfinite(d_prev), d_prev / (d_outra + EPS), 1e6)

def confidnet(Htr, tcp_tr, Hte, seed, epocas=400):
    """ConfidNet (Corbière et al., NeurIPS 2019) em versão pequena: MLP sobre a penúltima camada prevendo a
    probabilidade que a rede dá à classe verdadeira (TCP), com perda quadrática; aprende no conjunto limpo, com 20%
    dele para guardar a melhor época. Risco = 1 - TCP prevista."""
    torch.manual_seed(seed)
    esc = StandardScaler().fit(Htr)
    Xt, yt = torch.tensor(esc.transform(Htr), dtype=torch.float32), torch.tensor(tcp_tr, dtype=torch.float32)
    rede = nn.Sequential(nn.Linear(Xt.shape[1], 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())
    opt = torch.optim.Adam(rede.parameters(), lr=1e-2, weight_decay=1e-3)
    perm = torch.randperm(len(yt), generator=torch.Generator().manual_seed(seed))
    va, tr = perm[: max(1, len(yt) // 5)], perm[max(1, len(yt) // 5):]
    melhor, estado = np.inf, None
    for ep in range(epocas):
        opt.zero_grad()
        ((rede(Xt[tr])[:, 0] - yt[tr]) ** 2).mean().backward()
        opt.step()
        if ep % 10 == 9:
            with torch.no_grad():
                perda = ((rede(Xt[va])[:, 0] - yt[va]) ** 2).mean().item()
            if perda < melhor:
                melhor, estado = perda, {k: v.clone() for k, v in rede.state_dict().items()}
    rede.load_state_dict(estado)
    with torch.no_grad():
        return 1 - rede(torch.tensor(esc.transform(Hte), dtype=torch.float32))[:, 0].numpy()

# ---------------------------------------------------------------- rodada 4: vizinhos limpos fuzzy, ordem 0, Choquet
def knn_fuzzy(Href, yref, Hq, K, k=10, m=2.0, pos_ref=None):
    """kNN fuzzy de Keller et al. (1985): pertinência de cada consulta a cada classe = média dos rótulos (verdadeiros)
    dos k vizinhos de referência, ponderada por 1 / d^(2/(m-1)). `pos_ref[i]` = posição da consulta i dentro da
    referência (ou -1): nesse caso ela mesma é tirada dos vizinhos (deixa-um-de-fora). Devolve (Nq, K)."""
    from sklearn.neighbors import NearestNeighbors
    kk = min(k + 1, len(Href))
    dist, ind = NearestNeighbors(n_neighbors=kk).fit(Href).kneighbors(Hq)
    if pos_ref is None:
        pos_ref = np.full(len(Hq), -1)
    proprio = ind == pos_ref[:, None]                              # a própria consulta entre os vizinhos
    sem_proprio = ~proprio & (np.cumsum(~proprio, 1) <= kk - 1)    # os k primeiros que não são ela
    w = np.where(sem_proprio, 1.0 / (dist ** (2.0 / (m - 1.0)) + EPS), 0.0)
    u = np.zeros((len(Hq), K))
    for j in range(kk):
        np.add.at(u, (np.arange(len(Hq)), yref[ind[:, j]]), w[:, j])
    return u / (w.sum(1, keepdims=True) + EPS)

class TSK0Risco(nn.Module):
    """v9 de ordem 0 com regras esparsas: 'SE x_j é A_lj (para as entradas que a regra liga) ENTÃO logit(erro) = a_l'.
    Pertinência gaussiana com precisão p_lj >= 0: p = 0 deixa a entrada plana ('qualquer valor'), e a penalização
    beta * média(p) empurra as precisões para zero, de modo que cada regra só liga as entradas que pagam o custo."""
    def __init__(self, centros, a0, p0=1.0):
        super().__init__()
        L, n = centros.shape
        self.c = nn.Parameter(centros.clone())
        self.p_bruto = nn.Parameter(torch.full((L, n), float(np.log(np.expm1(p0)))))   # softplus^-1(p0)
        self.a = nn.Parameter(torch.full((L,), float(a0)))
        self.register_buffer("mascara", torch.ones(L, n))         # 0 = entrada podada (plana) nessa regra

    def precisao(self):
        return nn.functional.softplus(self.p_bruto) * self.mascara

    @torch.no_grad()
    def podar(self, limiar=0.5, pontos=101):
        """Zera as entradas cuja pertinência varia menos que `limiar` em [0, 1]: a regra deixa de usá-las."""
        x = torch.linspace(0, 1, pontos)
        mu = torch.exp(-0.5 * self.precisao()[:, :, None] * (x - self.c[:, :, None]) ** 2)
        self.mascara *= ((mu.max(-1).values - mu.min(-1).values) >= limiar).float()

    def forward(self, X):                                          # X (N, n) -> logit do erro (N,)
        d = self.precisao() * (X[:, None, :] - self.c) ** 2
        w = torch.softmax(-0.5 * d.sum(-1), -1)
        return (w * self.a).sum(-1)

def treinar_tsk0(Xtr, etr, Xte, L, beta, seed, i_val=None, epocas=300):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    Xt, et, Xv = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(etr, dtype=torch.float32), torch.tensor(Xte, dtype=torch.float32)
    N = len(et)
    ie, ia = torch.where(et == 1)[0], torch.where(et == 0)[0]
    pega = lambda idx, k: idx[torch.randint(len(idx), (k,), generator=g)] if len(idx) else torch.randint(N, (k,), generator=g)
    taxa = float(et.mean().clamp(0.01, 0.99))
    fis = TSK0Risco(Xt[torch.cat([pega(ie, L - L // 2), pega(ia, L // 2)])], np.log(taxa / (1 - taxa)))
    opt = torch.optim.Adam(fis.parameters(), lr=0.05)
    perm = torch.randperm(N, generator=g)
    i_tr, i_va = perm[N // 5:], perm[:N // 5]
    if i_val is not None:
        msk = torch.zeros(N, dtype=torch.bool); msk[torch.as_tensor(i_val)] = True
        i_tr, i_va = torch.where(~msk)[0], torch.where(msk)[0]
    bce = nn.functional.binary_cross_entropy_with_logits
    def treina(n_ep, opt, b):
        melhor, estado = np.inf, None
        for ep in range(n_ep):
            opt.zero_grad()
            (bce(fis(Xt[i_tr]), et[i_tr]) + b * fis.precisao().mean()).backward()
            opt.step()
            if ep % 10 == 9:
                with torch.no_grad():
                    nll = bce(fis(Xt[i_va]), et[i_va]).item()
                if nll < melhor:
                    melhor, estado = nll, {k: v.clone() for k, v in fis.state_dict().items()}
        fis.load_state_dict(estado)
        return melhor
    treina(epocas, opt, beta)
    fis.podar()                                                    # poda as entradas fracas
    with torch.no_grad():                                          # regras sem nenhuma entrada: fica só uma ('padrão')
        vazias = torch.where(fis.mascara.sum(1) == 0)[0].tolist()
        manter = [l for l in range(len(fis.a)) if l not in vazias] + vazias[:1]
        if len(manter) < len(fis.a):
            novo = TSK0Risco(fis.c[manter].clone(), 0.0)
            novo.p_bruto.copy_(fis.p_bruto[manter]); novo.mascara.copy_(fis.mascara[manter])
            novo.a.copy_(fis.a[manter] if not vazias else torch.cat([fis.a[[l for l in manter[:-1]]], fis.a[vazias].mean(0, keepdim=True)]))
            fis = novo
    melhor = treina(epocas // 3, torch.optim.Adam(fis.parameters(), lr=0.02), 0.0)   # reajusta o que sobrou, sem penalização
    with torch.no_grad():
        return torch.sigmoid(fis(Xv)).numpy(), melhor, fis

GRADE_TSK0 = [(L, b) for L in (2, 4, 8) for b in (0.0, 0.01, 0.1, 1.0)]

def tsk0_escolhido(Xtr, etr, Xte, seed, dobras=3, grade=None):
    cv = StratifiedKFold(dobras, shuffle=True, random_state=seed)
    partes = [va for _, va in cv.split(np.zeros(len(etr)), etr)]
    melhor = None
    for L, b in (grade or GRADE_TSK0):
        nll = np.mean([treinar_tsk0(Xtr, etr, Xte, L, b, seed, i_val=va)[1] for va in partes])
        if melhor is None or nll < melhor[0]:
            melhor = (nll, L, b)
    _, L, b = melhor
    risco, _, fis = treinar_tsk0(Xtr, etr, Xte, L, b, seed)
    return risco, L, b, fis

def _subconjuntos(n):
    return [frozenset(j for j in range(n) if s >> j & 1) for s in range(1 << n)]

class MedidaChoquet(nn.Module):
    """Medida fuzzy completa sobre n detectores, monótona por construção: mu(A) = max_{i em A} mu(A - {i}) + exp(r_A),
    normalizada por mu(todos). Começa aditiva com pesos iguais (r = log(1/n)): a integral é então a média simples.
    Saída: logit(erro) = alfa * Choquet(x) + b, com alfa > 0."""
    def __init__(self, n):
        super().__init__()
        self.n, self.subs = n, _subconjuntos(n)
        self.ordem = sorted(range(1, len(self.subs)), key=lambda s: len(self.subs[s]))
        self.r = nn.Parameter(torch.full((len(self.subs),), float(np.log(1.0 / n))))
        self.log_alfa, self.b = nn.Parameter(torch.tensor(np.log(4.0), dtype=torch.float32)), nn.Parameter(torch.tensor(-2.0))

    def mu(self):
        idx = {s: i for i, s in enumerate(self.subs)}
        val = [torch.tensor(0.0)] * len(self.subs)
        for i in self.ordem:
            A = self.subs[i]
            val[i] = torch.stack([val[idx[A - {j}]] for j in A]).max() + torch.exp(self.r[i])
        v = torch.stack(val)
        return v / v[-1]

    def choquet(self, X):                                          # X (N, n) em [0, 1]
        mu = self.mu()                                             # índice do subconjunto = sua máscara de bits
        xs, ordem = torch.sort(X, 1)
        ant = torch.cat([torch.zeros(len(X), 1), xs[:, :-1]], 1)
        bits = 2 ** ordem                                          # A_(pos) = detectores com valor >= o pos-ésimo menor
        mascara = torch.flip(torch.cumsum(torch.flip(bits, [1]), 1), [1])
        return ((xs - ant) * mu[mascara]).sum(1)

    def forward(self, X):
        return torch.exp(self.log_alfa) * self.choquet(X) + self.b

def treinar_choquet(Xtr, etr, Xte, seed, epocas=400):
    torch.manual_seed(seed)
    Xt, et = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(etr, dtype=torch.float32)
    m = MedidaChoquet(Xtr.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=0.05)
    perm = torch.randperm(len(et), generator=torch.Generator().manual_seed(seed))
    va, tr = perm[: len(et) // 5], perm[len(et) // 5:]
    bce = nn.functional.binary_cross_entropy_with_logits
    melhor, estado = np.inf, None
    for ep in range(epocas):
        opt.zero_grad(); bce(m(Xt[tr]), et[tr]).backward(); opt.step()
        if ep % 10 == 9:
            with torch.no_grad():
                nll = bce(m(Xt[va]), et[va]).item()
            if nll < melhor:
                melhor, estado = nll, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(estado)
    with torch.no_grad():
        return torch.sigmoid(m(torch.tensor(Xte, dtype=torch.float32))).numpy(), m

def shapley_interacao(m):
    """Índices de Shapley (peso de cada detector) e de interação de pares (>0: se complementam; <0: redundantes)."""
    from math import factorial
    with torch.no_grad():
        mu = m.mu().numpy()
    n, subs = m.n, m.subs
    idx = {s: i for i, s in enumerate(subs)}
    phi = np.zeros(n)
    for i in range(n):
        for A in subs:
            if i not in A:
                phi[i] += factorial(n - len(A) - 1) * factorial(len(A)) / factorial(n) * (mu[idx[A | {i}]] - mu[idx[A]])
    inter = {}
    for i in range(n):
        for j in range(i + 1, n):
            s = 0.0
            for A in subs:
                if i not in A and j not in A:
                    s += factorial(n - len(A) - 2) * factorial(len(A)) / factorial(n - 1) * (
                        mu[idx[A | {i, j}]] - mu[idx[A | {i}]] - mu[idx[A | {j}]] + mu[idx[A]])
            inter[(i, j)] = s
    return phi, inter, mu

def fora_da_dobra(ajusta, Xtr, etr, Xte, seed, dobras=3):
    """Escores fora da dobra no conjunto limpo (cada exemplo pontuado por um modelo que não o viu) + escores do teste
    com o modelo treinado no conjunto limpo inteiro. `ajusta(Xa, ea, Xb)` devolve o risco de Xb."""
    oof = np.zeros(len(etr))
    for tr, va in StratifiedKFold(dobras, shuffle=True, random_state=seed).split(Xtr, etr):
        oof[va] = ajusta(Xtr[tr], etr[tr], Xtr[va])
    return oof, ajusta(Xtr, etr, Xte)

def percentil(ref, Z):
    return np.searchsorted(np.sort(ref), Z, side="right") / len(ref)

# ---------------------------------------------------------------- interpretabilidade da v9 (rodada 3)
def interpretar_tsk(fis, limiar_termo=0.5, limiar_sobrep=0.7, limiar_risco=0.5, pontos=101):
    """Medidas de uma v9 TSK treinada (entradas na escala [0, 1]):
    - termos por regra: entradas cuja pertinência gaussiana varia pelo menos `limiar_termo` dentro de [0, 1]
      (as outras valem quase o mesmo em todo o domínio e não discriminam nada);
    - risco no centro de cada regra: sigmoide do consequente avaliado no próprio centro;
    - regras contraditórias: pares cujos antecedentes se sobrepõem (Jaccard fuzzy médio nas entradas que ao menos uma
      das duas regras usa; rodada 4: antes contava também as entradas planas nas duas) pelo menos
      `limiar_sobrep` e cujos riscos no centro diferem pelo menos `limiar_risco`."""
    if isinstance(fis, TSK0Risco):                                 # ordem 0: precisão direta, risco = sigmoide(a_l)
        c, prec = fis.c.detach().numpy(), fis.precisao().detach().numpy()
        risco = 1 / (1 + np.exp(-fis.a.detach().numpy()))
    else:
        nuc = fis.nucleo
        c, prec = nuc.c.detach().numpy(), np.exp(-2 * nuc.log_s.detach().numpy())
        dth = (nuc.theta[:, 1, :] - nuc.theta[:, 0, :]).detach().numpy()
        db = (nuc.b[:, 1] - nuc.b[:, 0]).detach().numpy()
        risco = 1 / (1 + np.exp(-((dth * c).sum(1) + db)))
    L = len(c)
    x = np.linspace(0, 1, pontos)
    mu = np.exp(-0.5 * prec[:, :, None] * (x[None, None, :] - c[:, :, None]) ** 2)   # (L, n, pontos)
    ativo = (mu.max(-1) - mu.min(-1)) >= limiar_termo             # (L, n): entradas que cada regra de fato usa
    termos = ativo.sum(1)
    pares = contra = 0
    for i in range(L):
        for j in range(i + 1, L):
            pares += 1
            usa = ativo[i] | ativo[j]                              # só as entradas que alguma das duas regras usa
            jac_e = np.minimum(mu[i], mu[j]).sum(-1) / (np.maximum(mu[i], mu[j]).sum(-1) + EPS)
            jac = jac_e[usa].mean() if usa.any() else 1.0
            contra += int(jac >= limiar_sobrep and abs(risco[i] - risco[j]) >= limiar_risco)
    return dict(regras=L, termos_media=float(termos.mean()), termos_min=int(termos.min()), termos_max=int(termos.max()),
                entradas=c.shape[1], pares_de_regras=pares, regras_contraditorias=contra,
                riscos_no_centro=";".join(f"{r:.2f}" for r in risco))

# ---------------------------------------------------------------- 3) métricas do risco
def aurc(risco, erro):
    ordem = np.argsort(risco, kind="stable")                       # aceita primeiro os de menor risco
    e = erro[ordem].astype(float)
    return (np.cumsum(e) / np.arange(1, len(e) + 1)).mean()

def avaliar_risco(risco, erro, probabilidade=True, bins=15):
    r = dict(auroc=roc_auc_score(erro, risco), aupr_erro=average_precision_score(erro, risco), aurc=aurc(risco, erro))
    r["e_aurc"] = r["aurc"] - aurc(erro.astype(float), erro)      # AURC ideal: todos os acertos antes dos erros
    acc = 1 - erro.mean()                                          # AUGRC (Traub et al. 2024), forma fechada p/ erro 0/1
    r["augrc"] = (1 - r["auroc"]) * acc * (1 - acc) + 0.5 * (1 - acc) ** 2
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
def rodar_deteccao(arq, limpos, versoes=("tsk",), r4=False, opcoes_r4=None):
    """Devolve (linhas de métricas, linhas de interpretabilidade das regras, linhas do Choquet). r4=True acrescenta as
    variantes da rodada 4 (vizinhos limpos fuzzy, ordem 0 esparsa e Choquet de detectores)."""
    d = np.load(arq)
    y, yhat, prob, P, Hpen = d["y"], d["yhat"], d["prob"], d["P"], d["Hpen"]
    i_fis, i_te, seed = d["i_fis"], d["i_te"], int(d["seed"])
    nome = os.path.basename(arq).split("__")[0]
    erro = (yhat != y).astype(int)
    K, ar = int(d["K"]), np.arange(len(y))
    tem_novos = "prob_ens" in d.files                              # caches da rodada 3 (com ensemble, MC dropout e X)
    if tem_novos:
        prob_todas = np.concatenate([prob[None], d["prob_ens"]])  # rede base + redes extras
        risco_ens = 1 - prob_todas[:, ar, yhat].mean(0)          # erro detectado continua o da rede base
        risco_mc = 1 - d["prob_mc"][ar, yhat]
        Xpad = d["X"]
    ps_ = np.sort(prob, 1)
    margem_rede, entropia_rede = ps_[:, -1] - ps_[:, -2], -(prob * np.log(prob + EPS)).sum(1)
    F = np.stack([d[f"g_{m}"] for m in V9_GLOBAIS] + [d[f"c_{m}"] for m in V9_CLASSE] + [margem_rede, entropia_rede], 1)
    Fn = ecdf_cols(F[i_fis], F)                                    # normalização com a parte do FIS (sem usar rótulos)
    sondas = P.reshape(len(y), -1)
    ps = np.sort(prob, 1)
    linhas, regras, choq = [], [], []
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
        if tem_novos:
            n_ens = len(prob_todas)
            scores[f"ensemble de {n_ens} redes"] = (risco_ens, True)
            scores["MC dropout"] = (risco_mc, True)
            scores["Trust Score (Jiang 2018)"] = (trust_score(Xpad[i_sub], y[i_sub], Xpad, yhat, K), False)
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
        if tem_novos:
            linhas.append(dict(base, metodo="REL-U (Dadalto 2024)", **avaliar_risco(rel_u(prob[i_sub], etr, prob[i_te], seed), ete,
                                                                                    probabilidade=False)))
            linhas.append(dict(base, metodo="ConfidNet (Corbière 2019)",
                               **avaliar_risco(confidnet(Hpen[i_sub], prob[i_sub, y[i_sub]], Hpen[i_te], seed), ete)))
        L_v9 = lam_v9 = None
        for modelo in versoes:
            risco, L, lam, fis = fis_risco_escolhido(Fn[i_sub], etr, Fn[i_te], modelo, seed)
            linhas.append(dict(base, metodo=f"v9 fuzzy ({'TSK' if modelo == 'tsk' else 'CC-integral'})", regras_L=L, lam=lam,
                               **avaliar_risco(risco, ete)))
            if modelo == "tsk":
                L_v9, lam_v9 = L, lam
                regras.append(dict(base, variante="v9 fuzzy (TSK)", lam=lam, **interpretar_tsk(fis)))
        if tem_novos and r4:
            linhas_r4, regras_r4, choq_r4 = rodada4(base, F, Fn, Hpen, prob, risco_ens, y, yhat, K, i_fis, i_sub, i_te, etr, ete,
                                                    seed, L_v9, lam_v9, **(opcoes_r4 or {}))
            linhas += linhas_r4; regras += regras_r4; choq += choq_r4
    return linhas, regras, choq

def rodada4(base, F, Fn, Hpen, prob, risco_ens, y, yhat, K, i_fis, i_sub, i_te, etr, ete, seed, L_v9, lam_v9,
            k=10, m=2.0, grade_tsk0=None):
    """As variantes da rodada 4, com o mesmo conjunto limpo (i_sub) e o mesmo teste (i_te) dos outros métodos."""
    linhas, regras, choq = [], [], []
    ar = np.arange(len(y))
    def tenta(nome, f):                                            # uma variante que falha não derruba o caso
        try:
            f()
        except Exception as e:
            print(f"  aviso: {nome} falhou em {base['dataset']} s{base['semente']} r{base['ruido']}: {type(e).__name__}: {e}"[:200], flush=True)
    # 1) vizinhos limpos: kNN fuzzy na penúltima camada padronizada, rótulos verdadeiros do conjunto limpo
    Hs = StandardScaler().fit(Hpen[i_sub]).transform(Hpen)
    pos = np.full(len(y), -1); pos[i_sub] = np.arange(len(i_sub))
    viz = knn_fuzzy(Hs[i_sub], y[i_sub], Hs, K, k=k, m=m, pos_ref=pos)[ar, yhat]
    linhas.append(dict(base, metodo="kNN fuzzy (vizinhos limpos)", **avaliar_risco(1 - viz[i_te], ete)))
    F21 = np.column_stack([F, viz]); Fn21 = ecdf_cols(F21[i_fis], F21)
    tenta("LR+viz", lambda: linhas.append(dict(base, metodo="logística nas features da v9 + vizinhos",
                                                **avaliar_risco(lr_binaria(Fn21[i_sub], etr, Fn21[i_te], seed), ete))))
    def v9_viz():
        r, L, lam, fis = fis_risco_escolhido(Fn21[i_sub], etr, Fn21[i_te], "tsk", seed)
        linhas.append(dict(base, metodo="v9 + vizinhos limpos (TSK)", regras_L=L, lam=lam, **avaliar_risco(r, ete)))
        regras.append(dict(base, variante="v9 + vizinhos limpos (TSK)", lam=lam, **interpretar_tsk(fis)))
    tenta("v9+viz", v9_viz)
    # 2) ordem 0 com regras esparsas, sem e com o sinal de vizinhos
    for nome_v, FF in [("v9 ordem 0 esparsa", Fn), ("v9 ordem 0 + vizinhos limpos", Fn21)]:
        def t0(nome_v=nome_v, FF=FF):
            r, L, b, fis = tsk0_escolhido(FF[i_sub], etr, FF[i_te], seed, grade=grade_tsk0)
            linhas.append(dict(base, metodo=nome_v, regras_L=L, lam=b, **avaliar_risco(r, ete)))
            regras.append(dict(base, variante=nome_v, lam=b, **interpretar_tsk(fis)))
        tenta(nome_v, t0)
    # 3) Choquet de 4 detectores (v9, ensemble, logística na penúltima, softmax), aprendido com escores fora da dobra
    def choquet():
        aj_v9 = lambda Xa, ea, Xb: treinar_fis_risco(Xa, ea, Xb, "tsk", L_v9, lam_v9, seed, inicio=logistica_crua(Xa, ea, seed))[0]
        aj_lr = lambda Xa, ea, Xb: lr_binaria(Xa, ea, Xb, seed)
        oof_v9, te_v9 = fora_da_dobra(aj_v9, Fn[i_sub], etr, Fn[i_te], seed)
        oof_lr, te_lr = fora_da_dobra(aj_lr, Hpen[i_sub], etr, Hpen[i_te], seed)
        sm = 1 - prob.max(1)
        tr = [oof_v9, risco_ens[i_sub], oof_lr, sm[i_sub]]
        te = [te_v9, risco_ens[i_te], te_lr, sm[i_te]]
        Ztr = np.column_stack([percentil(a, a) for a in tr])
        Zte = np.column_stack([percentil(a, b) for a, b in zip(tr, te)])
        linhas.append(dict(base, metodo="média dos 4 detectores", **avaliar_risco(Zte.mean(1), ete, probabilidade=False)))
        rc, mch = treinar_choquet(Ztr, etr, Zte, seed)
        linhas.append(dict(base, metodo="Choquet de 4 detectores", **avaliar_risco(rc, ete)))
        phi, inter, _ = shapley_interacao(mch)
        nd = ["v9", "ensemble", "penultima", "softmax"]
        choq.append(dict(base, **{f"shapley_{nd[i]}": phi[i] for i in range(4)},
                         **{f"interacao_{nd[i]}_{nd[j]}": v for (i, j), v in inter.items()}))
    if L_v9 is not None:
        tenta("Choquet", choquet)
    return linhas, regras, choq

# ---------------------------------------------------------------- 5) estatística com o dataset como unidade
def _holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j]); adj[j] = min(1.0, run)
    return adj

def analisar(arquivos, ajuste, saida, focais=("v9 fuzzy (TSK)",), novos=(), metricas=("auroc", "aurc", "augrc", "aupr_erro")):
    """Média das sementes dentro de cada dataset; Wilcoxon pareado de cada método focal contra cada concorrente com Holm,
    por grupo (ajuste / teste / teste novo), métrica e nível de ruído, e também com dataset x ruído juntos.
    Diferença positiva = método focal melhor."""
    from scipy.stats import wilcoxon
    os.makedirs(saida, exist_ok=True)
    r = pd.concat([pd.read_csv(f) for f in arquivos], ignore_index=True)
    r = r[~r.metodo.str.startswith("(pulado")]
    if "limpos_por_classe" in r:
        r = r[r.limpos_por_classe.astype(str) == "todos"]
    r["grupo"] = np.where(r.dataset.isin(ajuste), "ajuste", np.where(r.dataset.isin(novos), "teste novo", "teste"))
    m = r.groupby(["grupo", "ruido", "dataset", "metodo"])[list(metricas)].mean().reset_index()
    m.to_csv(os.path.join(saida, "medias_por_dataset.csv"), index=False)
    for met in metricas:                                           # tabela: média entre datasets
        t = m.groupby(["grupo", "metodo", "ruido"])[met].mean().unstack("ruido")
        t["n_datasets"] = m.groupby(["grupo", "metodo"]).dataset.nunique()
        t.round(4).to_csv(os.path.join(saida, f"tabela_{met}.csv"))
    linhas = []
    for v9 in focais:
        for grupo, g in m.groupby("grupo"):
            for met in metricas:
                sinal = -1 if met in ("aurc", "augrc") else 1
                for nivel in sorted(g.ruido.unique()) + ["todos"]:
                    gg = g if nivel == "todos" else g[g.ruido == nivel]
                    piv = gg.pivot_table(index=["dataset", "ruido"], columns="metodo", values=met)
                    if v9 not in piv:
                        continue
                    bloco = []
                    for c in [c for c in piv.columns if c != v9]:
                        dd = (sinal * (piv[v9] - piv[c])).dropna()
                        if len(dd) < 2:
                            continue
                        p = wilcoxon(dd, zero_method="zsplit").pvalue if (dd != 0).any() else 1.0
                        bloco.append(dict(focal=v9, grupo=grupo, metrica=met, ruido=nivel, contra=c, unidades=len(dd),
                                          dif_media=dd.mean(), v9_ganha=int((dd > 0).sum()), v9_perde=int((dd < 0).sum()), p=p))
                    for b, ph in zip(bloco, _holm([b["p"] for b in bloco])):
                        b["p_holm"] = ph
                    linhas += bloco
    t = pd.DataFrame(linhas)
    t.round(4).to_csv(os.path.join(saida, "testes_v9_por_dataset.csv"), index=False)
    return m, t

def main():
    ap = argparse.ArgumentParser(description="v9: risco de erro da rede com regras fuzzy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("extrair"); a1.add_argument("csvs", nargs="+")
    a1.add_argument("--ruido", nargs="*", type=float, default=[0.0, 0.2, 0.4])
    a1.add_argument("--sementes", nargs="*", type=int, default=[42, 7, 2026, 1, 2]); a1.add_argument("--cache", required=True)
    a1.add_argument("--dropout", type=float, default=0.1, help="dropout da rede (0 desliga; o MC dropout precisa > 0)")
    a1.add_argument("--ens", type=int, default=4, help="redes extras do ensemble (além da rede base)")
    a1.add_argument("--mc", type=int, default=20, help="passadas de MC dropout")
    a1.add_argument("--parte", default="1/1", help="i/n: roda só a i-ésima de n fatias (para rodar n processos em paralelo)")
    a2 = sub.add_parser("detectar"); a2.add_argument("cache"); a2.add_argument("--limpos", nargs="*", default=["todos"])
    a2.add_argument("--saida", required=True); a2.add_argument("--filtro", default="")
    a2.add_argument("--versoes", nargs="*", default=["tsk"], help="tsk e/ou cc")
    a2.add_argument("--parte", default="1/1", help="i/n: só a i-ésima de n fatias dos arquivos do cache")
    a2.add_argument("--r4", action="store_true", help="acrescenta as variantes da rodada 4 (vizinhos limpos, ordem 0, Choquet)")
    a2.add_argument("--k", type=int, default=10, help="vizinhos do kNN fuzzy (rodada 4)")
    a2.add_argument("--m", type=float, default=2.0, help="expoente do kNN fuzzy de Keller (rodada 4)")
    a3 = sub.add_parser("analisar"); a3.add_argument("resultados", nargs="+", help="resultados.csv (um ou vários)")
    a3.add_argument("--ajuste", nargs="*", default=["satimage", "page_blocks", "vehicle", "texture", "waveform_40", "segmentation"],
                    help="datasets usados para ajustar a v9: relatados à parte, fora do teste principal")
    a3.add_argument("--saida", required=True)
    a3.add_argument("--focais", nargs="*", default=["v9 fuzzy (TSK)"], help="métodos comparados contra todos os outros")
    a3.add_argument("--novos", nargs="*", default=[], help="datasets do teste novo (relatados à parte)")
    a = ap.parse_args()
    fatia = lambda lista: lista[int(a.parte.split("/")[0]) - 1::int(a.parte.split("/")[1])]
    if a.cmd == "extrair":
        os.makedirs(a.cache, exist_ok=True)
        tarefas = fatia([(r, c, s) for r in a.ruido for c in a.csvs for s in a.sementes])
        for r, c, s in tarefas:
            t0 = time.time(); extrair(c, s, r, a.cache, dropout=a.dropout, n_ens=a.ens, n_mc=a.mc)
            print(f"extraído {os.path.basename(c)} semente {s} ruído {r:.0%} ({time.time() - t0:.0f}s)", flush=True)
    elif a.cmd == "detectar":
        os.makedirs(a.saida, exist_ok=True)
        limpos = [None if v == "todos" else int(v) for v in a.limpos]
        arqs = fatia(sorted(f for f in glob.glob(os.path.join(a.cache, "*.npz")) if a.filtro in os.path.basename(f)))
        sufixo = "" if a.parte == "1/1" else "_" + a.parte.replace("/", "de")
        f_res, f_int = os.path.join(a.saida, f"resultados{sufixo}.csv"), os.path.join(a.saida, f"interpretabilidade{sufixo}.csv")
        linhas = pd.read_csv(f_res).to_dict("records") if os.path.exists(f_res) else []
        regras = pd.read_csv(f_int).to_dict("records") if os.path.exists(f_int) else []
        f_ch = os.path.join(a.saida, f"choquet{sufixo}.csv")
        choq = pd.read_csv(f_ch).to_dict("records") if os.path.exists(f_ch) else []
        feitos = {os.path.basename(f) for f in pd.read_csv(f_res).get("arquivo", [])} if os.path.exists(f_res) else set()
        for f in arqs:
            if os.path.basename(f) in feitos:                     # retomada: arquivo já detectado
                continue
            t0 = time.time()
            li, re, ch = rodar_deteccao(f, limpos, tuple(a.versoes), r4=a.r4, opcoes_r4=dict(k=a.k, m=a.m))
            if not li:                                             # sem erros suficientes: marca como feito mesmo assim
                li = [dict(dataset=os.path.basename(f).split("__")[0], metodo="(pulado: poucos erros)")]
            linhas += [dict(x, arquivo=os.path.basename(f)) for x in li]; regras += re; choq += ch
            pd.DataFrame(linhas).to_csv(f_res, index=False); pd.DataFrame(regras).to_csv(f_int, index=False)
            if choq:
                pd.DataFrame(choq).to_csv(f_ch, index=False)
            print(f"detectado {os.path.basename(f)} ({time.time() - t0:.0f}s)", flush=True)
    else:
        analisar(a.resultados, a.ajuste, a.saida, focais=a.focais, novos=a.novos)

if __name__ == "__main__":
    main()
