"""Métricas de trajetória no espaço das sondas e fusão por família (representante, média, Choquet).

Uso:
    python analise_features.py dados/*.csv --ruido 0 0.2 0.4 --saida saida/
    python analise_features.py --pmlb satimage vehicle --ruido 0 0.4        (baixa do PMLB)
Cada CSV: uma linha por exemplo; a ÚLTIMA coluna é a classe; as outras são atributos numéricos.

Pipeline (por dataset e semente):
  1. divisão 60/20/20 (rede / FIS / teste), atributos padronizados no treino da rede;
  2. MLP 6x64 (ReLU) e uma sonda logística por camada (entrada + ocultas), alvo = decisão da rede;
  3. métricas no espaço das sondas: estado z_l = clr(probabilidades da sonda), atualização m_l = z_l - z_{l-1};
  4. SCBRF (base de regras compartilhada, gaussianas, t-norma produto, combinação aditiva) que escolhe a classe
     com as features POR CLASSE; as famílias GLOBAIS entram num calibrador TSK que só ajusta a confiança
     (p_k proporcional a Y_k^beta(x)), sem mudar qual classe vence. Fusão das famílias: média ou Choquet 2-aditiva.
"""
import argparse, os, time
from itertools import combinations
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SEMENTES = (42, 7, 2026)
EPS = 1e-6
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))

GLOBAIS = ["p", "curvatura", "cos_consecutivo", "alinhamento", "massa_ortogonal", "coerencia", "direcao_final",
           "esforco_tardio", "arco", "magnitude_rel_max", "suporte_contra", "TV", "D", "H_media", "A", "J", "nu", "delta"]
POR_CLASSE = ["escore_final", "A_k", "suporte_contra_k", "coerencia_k", "reversoes_k", "TV_k", "esforco_tardio_k",
              "inicio_k", "meio_k", "votos_k", "estabiliza_k", "subida_k",
              "margem_escore_k", "margem_A_k", "margem_meio_k"]
# Famílias depois da análise de correlação: saíram as duplicatas (cos_consecutivo = 1 - curvatura;
# escore_final ~ A_k, rho 0,995); TV e D (rho 0,93) ficam juntas; H_media, A e J (rho 0,84-0,94) formam "confiança".
# A oscilação por classe (reversoes_k, TV_k) saiu: era a única família que piorava o FIS.
FAMILIAS_GLOBAIS = {"oscilacao": ["curvatura", "TV", "D"],
                    "confianca": ["H_media", "A", "J"],
                    "conflito": ["suporte_contra", "massa_ortogonal", "alinhamento"],
                    "convergencia": ["coerencia", "direcao_final"],
                    "esforco": ["esforco_tardio", "arco", "magnitude_rel_max"],
                    "familiaridade": ["nu", "delta"]}
FAMILIAS_CLASSE = {"suporte_k": ["A_k"],
                   "conflito_k": ["suporte_contra_k"],
                   "convergencia_k": ["coerencia_k"],
                   "esforco_k": ["esforco_tardio_k"]}
FAMILIAS_OSC = {"oscilacao_k": ["reversoes_k", "TV_k"]}       # só na versão inicial (saiu por piorar o FIS)
FAMILIAS_MEIO = {"inicio_k": ["inicio_k"],                   # classe k nas primeiras camadas
                 "meio_k": ["meio_k"],                       # classe k nas camadas do meio
                 "votos_k": ["votos_k", "estabiliza_k"],
                 "subida_k": ["subida_k"]}
# v6: margem de k contra a melhor OUTRA classe (escore final, A_k e camadas do meio)
FAMILIAS_CONTRASTE = {"contraste_k": ["margem_escore_k", "margem_A_k", "margem_meio_k"]}
GRADE_FIS = [(L, lam) for L in (4, 8, 16) for lam in (0.0, 1.0)]   # v6: tamanho e penalização escolhidos na validação
GRADE_TSK = [(L, lam) for L in (1, 4, 8) for lam in (0.0, 1.0)]    # v8: com L = 1 o TSK vira uma logística por classe

# ---------------------------------------------------------------- 1. dados
def dividir(X, y, seed):
    i = np.arange(len(y))
    i_rede, i_resto = train_test_split(i, test_size=0.4, stratify=y, random_state=seed)
    i_fis, i_teste = train_test_split(i_resto, test_size=0.5, stratify=y[i_resto], random_state=seed)
    esc = StandardScaler().fit(X[i_rede])
    return esc.transform(X).astype(np.float32), i_rede, i_fis, i_teste

# ---------------------------------------------------------------- 2. rede e sondas
class MLP(nn.Module):
    def __init__(self, d, K, largura=64, camadas=6, dropout=0.0):
        """dropout > 0: Dropout depois de cada ReLU (desligado em eval; o MC dropout liga só essas camadas)."""
        super().__init__()
        dims = [d] + [largura] * camadas
        extra = (lambda: [nn.Dropout(dropout)]) if dropout > 0 else (lambda: [])
        self.blocos = nn.ModuleList(nn.Sequential(nn.Linear(a, b), nn.ReLU(), *extra()) for a, b in zip(dims[:-1], dims[1:]))
        self.cabeca = nn.Linear(largura, K)

    def forward(self, x, todas=False):
        hs = []
        for b in self.blocos:
            x = b(x); hs.append(x)
        out = self.cabeca(x)
        return (out, hs) if todas else out

def treinar_rede(X, y, K, seed, epocas=100, parada=False, paciencia=10, minimo=20, dropout=0.0):
    """parada=True: 20% do próprio treino da rede (com os MESMOS rótulos ruidosos, sem usar nenhum rótulo limpo)
    viram validação; guarda a época de menor perda nela e para após `paciencia` épocas sem melhora."""
    torch.manual_seed(seed)
    rede = MLP(X.shape[1], K, dropout=dropout)
    opt = torch.optim.Adam(rede.parameters(), lr=1e-3, weight_decay=1e-4)
    i_tr = np.arange(len(y))
    if parada:
        i_tr, i_va = train_test_split(i_tr, test_size=0.2, random_state=seed)
        Xv, yv = torch.tensor(X[i_va]), torch.tensor(y[i_va])
    Xt, yt = torch.tensor(X[i_tr]), torch.tensor(y[i_tr])
    g = torch.Generator().manual_seed(seed)
    melhor, estado, sem_melhora = np.inf, None, 0
    for _ in range(epocas):
        rede.train()
        for idx in torch.randperm(len(yt), generator=g).split(128):
            opt.zero_grad()
            nn.functional.cross_entropy(rede(Xt[idx]), yt[idx]).backward()
            opt.step()
        if parada:
            with torch.no_grad():
                perda = nn.functional.cross_entropy(rede(Xv), yv).item()
            if perda < melhor:
                melhor, estado, sem_melhora = perda, {k: v.clone() for k, v in rede.state_dict().items()}, 0
            else:
                sem_melhora += 1
                if sem_melhora >= paciencia and _ + 1 >= minimo:   # nunca para antes de `minimo` épocas
                    break
    if parada and estado is not None:
        rede.load_state_dict(estado)
    return rede.eval()

@torch.no_grad()
def ler_rede(rede, X):
    out, hs = rede(torch.tensor(X), todas=True)
    return torch.softmax(out, 1).numpy(), [X] + [h.numpy() for h in hs]      # camada 0 = entrada

class _SondaConstante:
    """Quando a rede responde uma classe só, a sonda não tem o que aprender: devolve sempre essa classe."""
    def __init__(self, c):
        self.classes_ = np.array([c])
    def predict_proba(self, A):
        return np.ones((len(A), 1))

def treinar_sondas(camadas_ref, yhat_ref):
    sondas = []
    for A in camadas_ref:
        m, d = A.mean(0), A.std(0) + EPS
        if len(np.unique(yhat_ref)) < 2:
            sondas.append((m, d, _SondaConstante(yhat_ref[0]))); continue
        lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000).fit((A - m) / d, yhat_ref)
        sondas.append((m, d, lr))
    return sondas

def aplicar_sondas(sondas, camadas, K):
    P = np.full((camadas[0].shape[0], len(sondas), K), EPS)
    for b, ((m, d, lr), A) in enumerate(zip(sondas, camadas)):
        P[:, b, lr.classes_] = lr.predict_proba((A - m) / d)
    P = np.clip(P, EPS, None)                     # probabilidade 0 exata quebraria o log
    return P / P.sum(-1, keepdims=True)

# ---------------------------------------------------------------- 3. métricas
def _cos(a, b):
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + EPS)

def _na_classe(A, k):            # A (N, B, K), k (N,) -> (N, B)
    return A[np.arange(len(k))[:, None], np.arange(A.shape[1])[None, :], k[:, None]]

def familiaridade(H, yhat, Href, yhat_ref, k=15, mesmo=False):
    mu = Href.mean(0)
    E = H - mu; E /= np.linalg.norm(E, axis=1, keepdims=True) + EPS
    R = Href - mu; R /= np.linalg.norm(R, axis=1, keepdims=True) + EPS
    S = E @ R.T
    if mesmo:
        np.fill_diagonal(S, -np.inf)
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    nu = (yhat_ref[idx] != yhat[:, None]).mean(1)
    dist = (1 - np.take_along_axis(S, idx, 1)).mean(1)
    return nu, dist

def metricas(P, p_rede, yhat):
    """P: (N, B+1, K) probabilidades das sondas (camada 0 = entrada). Devolve dict de globais (N,) e por classe (N, K)."""
    N, B1, K = P.shape
    B = B1 - 1
    Z = np.log(P); Z = Z - Z.mean(-1, keepdims=True)            # clr
    M = np.diff(Z, axis=1)                                      # (N, B, K)
    nM = np.linalg.norm(M, axis=-1) + EPS                       # (N, B)
    arco = nM.sum(1)
    tardio = slice(B - max(1, B // 3), B)
    u = np.sqrt(1 - 1 / K)
    Ph = P[:, 1:, :]                                            # camadas ocultas
    top = Ph.argmax(-1)
    s = (top == yhat[:, None]).astype(float)
    c = _na_classe(Ph, yhat)
    cosc = _cos(M[:, :-1], M[:, 1:])
    discord = np.where(s == 0, np.arange(1, B + 1)[None, :], 0)
    g = dict(
        p=p_rede.max(1),
        curvatura=(1 - cosc).mean(1),
        cos_consecutivo=cosc.mean(1),
        alinhamento=_cos(M, Z[:, :-1]).mean(1),
        massa_ortogonal=np.sqrt(np.clip(1 - _cos(M, Z[:, -1:, :]) ** 2, 0, 1)).mean(1),
        coerencia=np.linalg.norm(Z[:, -1] - Z[:, 0], axis=-1) / arco,
        direcao_final=_cos(Z[:, 1:-1], Z[:, -1:, :]).mean(1),
        esforco_tardio=nM[:, tardio].sum(1) / arco,
        arco=arco,
        magnitude_rel_max=nM.max(1) / nM.mean(1),
        suporte_contra=(np.maximum(0, -_na_classe(M, yhat)) / (nM * u)).mean(1),
        TV=np.abs(np.diff(s, axis=1)).sum(1),
        D=discord.max(1) / B,
        H_media=(-(Ph * np.log(Ph)).sum(-1) / np.log(K)).mean(1),
        A=c[:, tardio].mean(1),
        J=np.abs(p_rede[np.arange(N), yhat] - c[:, -1]),
    )
    absM = np.abs(M).sum(1) + EPS
    pc = dict(
        escore_final=P[:, -1, :],
        A_k=Ph[:, tardio, :].mean(1),
        suporte_contra_k=(np.maximum(0, -M) / (nM[..., None] * u)).mean(1),
        coerencia_k=(Z[:, -1] - Z[:, 0]) / absM,
        reversoes_k=(M[:, 1:] * M[:, :-1] < 0).mean(1),
        TV_k=np.abs(np.diff((top[..., None] == np.arange(K)).astype(float), axis=1)).sum(1),
        esforco_tardio_k=np.abs(M[:, tardio]).sum(1) / absM,
    )
    # classe k nas camadas do meio
    meio = slice(B // 3, max(B // 3 + 1, 2 * B // 3))
    e_k = (top[..., None] == np.arange(K))                      # (N, B, K): a sonda da camada b vota em k?
    final_k = np.flip(np.cumprod(np.flip(e_k, 1), 1), 1).sum(1)   # quantas camadas seguidas no fim votam em k
    pc.update(
        inicio_k=Ph[:, :max(1, B // 3), :].mean(1),             # apoio a k nas primeiras camadas
        meio_k=Ph[:, meio, :].mean(1),                          # apoio a k no meio da rede
        votos_k=e_k.mean(1),                                    # fração das camadas que votam em k
        estabiliza_k=(B - final_k) / B,                         # em que fração da rede k passa a vencer até o fim (1 = nunca)
        subida_k=pc["A_k"] - Ph[:, meio, :].mean(1),            # quanto o apoio a k sobe só no fim
    )
    # v6: contraste com as outras classes (o FIS deixa de olhar cada classe sozinha)
    def margem(Mk):                                             # valor de k menos o maior valor entre as OUTRAS classes
        s = np.sort(Mk, 1)
        return Mk - np.where(Mk >= s[:, -1:], s[:, -2:-1], s[:, -1:])
    pc.update(margem_escore_k=margem(pc["escore_final"]), margem_A_k=margem(pc["A_k"]), margem_meio_k=margem(pc["meio_k"]))
    return g, pc

# ---------------------------------------------------------------- 4. análise
def auroc_orientada(x, alvo, estrato=None, n_estratos=5):
    """AUROC com a orientação que separa melhor (máx(U, 1-U)) e a mesma orientação dentro de quintis do estrato."""
    if np.unique(alvo).size < 2 or np.ptp(x) == 0:
        return np.nan, np.nan
    U = roc_auc_score(alvo, x)
    sinal = 1 if U >= 0.5 else -1
    if estrato is None:
        return max(U, 1 - U), np.nan
    q = pd.qcut(pd.Series(estrato).rank(method="first"), n_estratos, labels=False).values
    tot, soma = 0, 0.0
    for e in range(n_estratos):
        m = q == e
        if np.unique(alvo[m]).size == 2 and np.ptp(x[m]) > 0:
            soma += m.sum() * roc_auc_score(alvo[m], sinal * x[m]); tot += m.sum()
    return max(U, 1 - U), (soma / tot if tot else np.nan)

def ecdf(ref, x):
    r = np.sort(ref)
    return np.searchsorted(r, x, side="right") / len(r)

class Choquet2(nn.Module):
    """Integral de Choquet 2-aditiva na forma mín/máx: soma ponderada de x_i, min(x_i,x_j) e max(x_i,x_j), pesos >= 0 somando 1."""
    def __init__(self, n):
        super().__init__()
        self.n, self.pares = n, list(combinations(range(n), 2))
        theta = torch.zeros(n + 2 * len(self.pares)); theta[n:] = -2.0      # começa perto da média
        self.theta = nn.Parameter(theta)

    def forward(self, x):
        termos = [x[..., i] for i in range(self.n)]
        termos += [torch.minimum(x[..., i], x[..., j]) for i, j in self.pares]
        termos += [torch.maximum(x[..., i], x[..., j]) for i, j in self.pares]
        return (torch.stack(termos, -1) * torch.softmax(self.theta, 0)).sum(-1)

    def shapley(self):
        w = torch.softmax(self.theta, 0).detach().numpy()
        n, P = self.n, len(self.pares)
        phi, inter = w[:n].copy(), {}
        for t, (i, j) in enumerate(self.pares):
            wmin, wmax = w[n + t], w[n + P + t]
            phi[i] += (wmin + wmax) / 2; phi[j] += (wmin + wmax) / 2
            inter[(i, j)] = wmin - wmax              # > 0 complementar (mín), < 0 redundante (máx)
        return phi, inter

class SCBRF(nn.Module):
    """Base de L regras compartilhada pelas classes; gaussianas; t-norma produto; passo 3 = combinação aditiva."""
    def __init__(self, centros, sigma=0.3):
        super().__init__()
        self.c = nn.Parameter(centros.clone())
        self.log_s = nn.Parameter(torch.full_like(centros, np.log(sigma)))
        self.rw = nn.Parameter(torch.zeros(centros.shape[0]))
        self.log_beta = nn.Parameter(torch.tensor(0.0))

    def forward(self, V):                                     # V (N, K, n)
        d = ((V[:, :, None, :] - self.c) / self.log_s.exp()) ** 2
        b = torch.exp(-0.5 * d.sum(-1)) * torch.sigmoid(self.rw)     # (N, K, L) grau de associação
        Y = b.sum(-1)                                        # combinação aditiva (a normalização não muda o argmax)
        return self.log_beta.exp() * torch.log(Y + EPS)      # p_k proporcional a Y_k^beta

class SCBRFClasse(nn.Module):
    """v7: mesmas regras gaussianas (antecedentes compartilhados), mas cada regra tem um peso RW por classe:
    'Se v(k) é A_l então classe k com peso RW_lk'. Passo 3 (juntar as regras de cada classe) com a função `agg`:
      soma     -> combinação aditiva
      maximo   -> regra vencedora
      choquet  -> integral de Choquet com medida de potência m(A) = (|A|/L)^q_k, q_k aprendido por classe
                  (q -> 0: máximo; q = 1: média; q grande: mínimo), como em Lucca et al.
      cc       -> integral CC com a cópula mínimo e a mesma medida de potência."""
    def __init__(self, centros, K, agg="soma", sigma=0.3):
        super().__init__()
        L = centros.shape[0]
        self.agg = agg
        self.c = nn.Parameter(centros.clone())
        self.log_s = nn.Parameter(torch.full_like(centros, np.log(sigma)))
        self.rw = nn.Parameter(torch.zeros(K, L))
        self.log_beta = nn.Parameter(torch.tensor(0.0))
        self.log_q = nn.Parameter(torch.zeros(K))                 # q = 1 no início (= média)

    def medida(self, L):
        tam = torch.arange(L, 0, -1, dtype=torch.float32) / L       # |A_(i)|/L para i = 1..L (ordem crescente de x)
        return tam[None, :] ** self.log_q.exp()[:, None]           # (K, L)

    def forward(self, V):                                          # V (N, K, n)
        d = ((V[:, :, None, :] - self.c) / self.log_s.exp()) ** 2
        a = torch.exp(-0.5 * d.sum(-1)) * torch.sigmoid(self.rw)[None]   # (N, K, L)
        if self.agg == "soma":
            Y = a.sum(-1)
        elif self.agg == "maximo":
            Y = a.amax(-1)
        else:
            x, _ = torch.sort(a, -1)                               # crescente
            x0 = torch.cat([torch.zeros_like(x[..., :1]), x[..., :-1]], -1)
            m = self.medida(x.shape[-1])[None]                     # (1, K, L)
            Y = ((x - x0) * m).sum(-1) if self.agg == "choquet" else (torch.minimum(x, m) - torch.minimum(x0, m)).sum(-1)
        return self.log_beta.exp() * torch.log(Y + EPS)

class TSKClasse(nn.Module):
    """v8: TSK de primeira ordem com consequente por classe.
    'Se v(k) é A_l então logit_k = theta_lk . v(k) + b_lk'; saída = média das conclusões ponderada pelo disparo
    normalizado das regras. Com L = 1 regra, é uma logística com pesos próprios para cada classe."""
    def __init__(self, centros, K, sigma=0.3):
        super().__init__()
        L, n = centros.shape
        self.c = nn.Parameter(centros.clone())
        self.log_s = nn.Parameter(torch.full_like(centros, np.log(sigma)))
        self.theta = nn.Parameter(torch.zeros(L, K, n))
        self.b = nn.Parameter(torch.zeros(L, K))

    def forward(self, V):                                          # V (N, K, n) -> logits (N, K)
        d = ((V[:, :, None, :] - self.c) / self.log_s.exp()) ** 2
        w = torch.softmax(-0.5 * d.sum(-1), -1)                    # disparo normalizado (N, K, L)
        y = torch.einsum("nkd,lkd->nkl", V, self.theta) + self.b.T[None]
        return (w * y).sum(-1)

def ece(prob, y, bins=15):
    conf, pred = prob.max(1), prob.argmax(1)
    e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e

def montar_entradas(gl, pc, idx_ref, idx, modo, escolha, familias):
    """Normaliza (ECDF na parte do FIS), orienta (maior = mais da família) e devolve um tensor por família."""
    fams = {}
    for fam, membros in familias.items():
        classe = fam not in FAMILIAS_GLOBAIS
        cols = []
        for mtr in membros:
            ref = (pc[mtr][idx_ref].ravel() if classe else gl[mtr][idx_ref])
            v = ecdf(ref, pc[mtr][idx] if classe else gl[mtr][idx])
            cols.append(v if escolha["sinal"][mtr] > 0 else 1 - v)
        X = np.stack(cols, -1).astype(np.float32)             # (N, K, m) ou (N, m)
        if modo == "representante":
            X = X[..., [membros.index(escolha["repr"][fam])]]
        fams[fam] = torch.tensor(X)
    return fams

def orientar_e_escolher(gl, pc, idx_ref, y, yhat, familias):
    """No split do FIS: sinal de cada métrica (correlação com a 1a da família) e representante (maior AUROC)."""
    sinal, repr_ = {}, {}
    erro = (yhat[idx_ref] != y[idx_ref]).astype(int)
    K = pc["A_k"].shape[1]
    alvo_k = (np.arange(K)[None, :] == y[idx_ref][:, None]).astype(int).ravel()
    for fam, membros in familias.items():
        classe = fam not in FAMILIAS_GLOBAIS
        get = (lambda m: pc[m][idx_ref].ravel()) if classe else (lambda m: gl[m][idx_ref])
        anc = get(membros[0])
        melhor, melhor_au = membros[0], -1
        for mtr in membros:
            r = spearmanr(anc, get(mtr)).statistic if mtr != membros[0] else 1.0
            sinal[mtr] = -1 if (np.isfinite(r) and r < 0) else 1
            au, _ = auroc_orientada(get(mtr), alvo_k if classe else erro)
            if np.isfinite(au) and au > melhor_au:
                melhor, melhor_au = mtr, au
        repr_[fam] = melhor
    return {"sinal": sinal, "repr": repr_}

class Calibrador(nn.Module):
    """TSK aditivo de ordem zero sobre as famílias globais: 'Se <família> é baixa/média/alta então a confiança muda em w'.
    Devolve log beta(x) > 0 multiplicativo: muda o quanto o FIS confia, nunca qual classe vence."""
    def __init__(self, n):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n, 3))

    def pertinencias(self, G):                                 # triangulares com picos em 0, 0,5 e 1 (partição forte)
        return torch.stack([torch.clamp(1 - 2 * G, min=0), 1 - (2 * G - 1).abs(), torch.clamp(2 * G - 1, min=0)], -1)

    def forward(self, G):                                      # G (N, n) em [0, 1]
        return (self.pertinencias(G) * self.w).sum((-1, -2))

def treinar_fis(fams_fis, y_fis, fams_te, modo, seed, papel_global="regras", L=16, epocas=300, lam=0.0, com_nll=False, i_val=None, agg=None):
    """agg (v7): None = SCBRF de antes; "soma"/"maximo"/"choquet"/"cc" = regras com peso por classe (SCBRFClasse)."""
    """papel_global: 'regras' (globais entram nos antecedentes) ou 'calibracao' (só no Calibrador).
    modo 'misto' (v6): Choquet só nas famílias com 3 ou mais membros, média nas outras.
    lam > 0 (v6): puxa centros e larguras das regras para o ponto de partida e os pesos do calibrador para zero
    (regras largas e poucas = menos decoreba quando a parte do FIS é pequena)."""
    torch.manual_seed(seed)
    if modo == "choquet":
        fus = nn.ModuleDict({f: Choquet2(x.shape[-1]) for f, x in fams_fis.items()})
    elif modo == "misto":
        fus = nn.ModuleDict({f: Choquet2(x.shape[-1]) for f, x in fams_fis.items() if x.shape[-1] >= 3}) or None
    else:
        fus = None
    nomes_g = [f for f in fams_fis if f in FAMILIAS_GLOBAIS]
    nomes_c = [f for f in fams_fis if f not in FAMILIAS_GLOBAIS]

    def fundir(fams):
        val = {f: (fus[f](x) if fus is not None and f in fus else x.mean(-1)) for f, x in fams.items()}
        K = val[nomes_c[0]].shape[1]
        cls = [val[f] for f in nomes_c]
        glb = [val[f] for f in nomes_g]
        if papel_global == "regras":
            V = torch.stack(cls + [g[:, None].expand(-1, K) for g in glb], -1)
            return V, None
        return torch.stack(cls, -1), (torch.stack(glb, -1) if glb else None)

    with torch.no_grad():
        V0, _ = fundir(fams_fis)
    N, K, n = V0.shape
    g = torch.Generator().manual_seed(seed)
    verd = V0[torch.arange(N), torch.tensor(y_fis)]
    outro = V0.reshape(-1, n)[torch.randint(N * K, (L // 2,), generator=g)]
    centros = torch.cat([verd[torch.randint(N, (L - L // 2,), generator=g)], outro])
    fis = SCBRF(centros) if agg is None else (TSKClasse(centros, K) if agg == "tsk" else SCBRFClasse(centros, K, agg))
    c0, s0 = fis.c.detach().clone(), fis.log_s.detach().clone()
    cal = Calibrador(len(nomes_g)) if (papel_global == "calibracao" and nomes_g) else None
    mods = [m for m in (fis, fus, cal) if m is not None]
    opt = torch.optim.Adam([p for m in mods for p in m.parameters()], lr=0.05)

    def logits(fams):
        V, G = fundir(fams)
        z = fis(V)
        return z * torch.exp(cal(G))[:, None] if cal is not None else z

    perm = torch.randperm(N, generator=g)                     # 20% do split do FIS escolhem a melhor época
    i_tr, i_va = perm[N // 5:], perm[:N // 5]
    if i_val is not None:                                      # validação dada de fora (validação cruzada da v6)
        mask = torch.zeros(N, dtype=torch.bool); mask[torch.as_tensor(i_val)] = True
        i_tr, i_va = torch.where(~mask)[0], torch.where(mask)[0]
    sub = lambda fams, i: {f: x[i] for f, x in fams.items()}
    f_tr, f_va = sub(fams_fis, i_tr), sub(fams_fis, i_va)
    yt = torch.tensor(y_fis)
    melhor, estado = np.inf, None
    def penalidade():
        if lam <= 0:
            return 0.0
        p = ((fis.c - c0) ** 2).mean() + ((fis.log_s - s0) ** 2).mean()
        if hasattr(fis, "theta"):                            # TSK: também encolhe os consequentes
            p = p + (fis.theta ** 2).mean() + (fis.b ** 2).mean()
        return lam * (p + ((cal.w ** 2).mean() if cal is not None else 0.0))

    for ep in range(epocas):
        opt.zero_grad()
        (nn.functional.cross_entropy(logits(f_tr), yt[i_tr]) + penalidade()).backward()
        opt.step()
        if ep % 10 == 9:
            with torch.no_grad():
                nll = nn.functional.cross_entropy(logits(f_va), yt[i_va]).item()
            if nll < melhor:
                melhor, estado = nll, [{k: v.clone() for k, v in m.state_dict().items()} for m in mods]
    for m, st in zip(mods, estado):
        m.load_state_dict(st)
    with torch.no_grad():
        prob = torch.softmax(logits(fams_te), 1).numpy()
    return (prob, fus, cal, melhor) if com_nll else (prob, fus, cal)

def treinar_fis_escolhido(fams_fis, y_fis, fams_te, modo, seed, papel_global, dobras=3, agg=None):
    grade = GRADE_TSK if agg == "tsk" else GRADE_FIS
    """v6: escolhe (L, lam) de GRADE_FIS pela NLL média numa validação cruzada de `dobras` partes DENTRO da parte do FIS
    (com poucos exemplos, uma única validação de 20% escolhe por sorte); depois treina de novo com o escolhido."""
    from sklearn.model_selection import StratifiedKFold, KFold
    cont = np.bincount(y_fis)
    cv = (StratifiedKFold(dobras, shuffle=True, random_state=seed) if cont[cont > 0].min() >= dobras
          else KFold(dobras, shuffle=True, random_state=seed))
    partes = [va for _, va in cv.split(np.zeros(len(y_fis)), y_fis)]
    melhor = None
    for L, lam in grade:
        nll = np.mean([treinar_fis(fams_fis, y_fis, fams_te, modo, seed, papel_global, L=L, lam=lam,
                                   com_nll=True, i_val=va, agg=agg)[3] for va in partes])
        if melhor is None or nll < melhor[0]:
            melhor = (nll, L, lam)
    _, L, lam = melhor
    return treinar_fis(fams_fis, y_fis, fams_te, modo, seed, papel_global, L=L, lam=lam, agg=agg), L, lam

def aplicar_temperatura(prob, T):
    z = np.log(prob + 1e-12) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)

def temperatura(prob, y):
    """Temperature scaling (Guo et al., 2017): um único T > 0 que minimiza a NLL na parte do FIS."""
    from scipy.optimize import minimize_scalar
    nll = lambda lt: -np.log(aplicar_temperatura(prob, np.exp(lt))[np.arange(len(y)), y] + EPS).mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))

def treinar_logistica_condicional(fams_fis, y_fis, fams_te, seed, epocas=300):
    """Concorrente linear com a MESMA estrutura do FIS: logit_k = beta(x) * (w . v_k + b), um w compartilhado pelas classes;
    as famílias globais entram só em beta(x) = exp(u0 + u . g), como no calibrador. Sem regras fuzzy."""
    torch.manual_seed(seed)
    nomes_g = [f for f in fams_fis if f in FAMILIAS_GLOBAIS]
    nomes_c = [f for f in fams_fis if f not in FAMILIAS_GLOBAIS]
    def fundir(fams):
        V = torch.stack([fams[f].mean(-1) for f in nomes_c], -1)                     # (N, K, nc)
        G = torch.stack([fams[f].mean(-1) for f in nomes_g], -1) if nomes_g else None
        return V, G
    V0, G0 = fundir(fams_fis)
    w = nn.Parameter(torch.zeros(V0.shape[-1])); b = nn.Parameter(torch.zeros(()))
    u = nn.Parameter(torch.zeros(G0.shape[-1] if G0 is not None else 0)); u0 = nn.Parameter(torch.zeros(()))
    opt = torch.optim.Adam([w, b, u, u0], lr=0.05)
    def logits(fams):
        V, G = fundir(fams)
        beta = torch.exp(u0 + (G @ u if G is not None else 0.0))
        return beta[:, None] * (V @ w + b) if G is not None else torch.exp(u0) * (V @ w + b)
    N = V0.shape[0]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N, generator=g)
    i_tr, i_va = perm[N // 5:], perm[:N // 5]
    sub = lambda fams, i: {f: x[i] for f, x in fams.items()}
    f_tr, f_va = sub(fams_fis, i_tr), sub(fams_fis, i_va)
    yt = torch.tensor(y_fis)
    melhor, estado = np.inf, None
    for ep in range(epocas):
        opt.zero_grad()
        nn.functional.cross_entropy(logits(f_tr), yt[i_tr]).backward()
        opt.step()
        if ep % 10 == 9:
            with torch.no_grad():
                nll = nn.functional.cross_entropy(logits(f_va), yt[i_va]).item()
            if nll < melhor:
                melhor, estado = nll, [t.detach().clone() for t in (w, b, u, u0)]
    with torch.no_grad():
        for t, e in zip((w, b, u, u0), estado):
            t.copy_(e)
        return torch.softmax(logits(fams_te), 1).numpy()

def lr_cv(X_fis, y_fis, X_te, K, seed, dobras=3):
    """Regressão logística multinomial com C escolhido por validação cruzada (NLL) na parte do FIS, atributos padronizados."""
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold, KFold
    cont = np.bincount(y_fis)
    cv = (StratifiedKFold(dobras, shuffle=True, random_state=seed) if cont[cont > 0].min() >= dobras
          else KFold(dobras, shuffle=True, random_state=seed))
    esc = StandardScaler().fit(X_fis)
    lr = LogisticRegressionCV(Cs=[0.001, 0.01, 0.1, 1, 10, 100], cv=cv, scoring="neg_log_loss", max_iter=5000)
    lr.fit(esc.transform(X_fis), y_fis)
    prob = np.zeros((len(X_te), K))
    prob[:, lr.classes_] = lr.predict_proba(esc.transform(X_te))
    return prob

def mlp_limpos(X_fis, y_fis, X_te, K, seed):
    """MLP pequena treinada do zero SÓ com os rótulos limpos da parte do FIS (sem a rede ruidosa)."""
    from sklearn.neural_network import MLPClassifier
    esc = StandardScaler().fit(X_fis)
    m = MLPClassifier(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=1000, early_stopping=len(y_fis) >= 50,
                      validation_fraction=0.2, n_iter_no_change=20, random_state=seed).fit(esc.transform(X_fis), y_fis)
    prob = np.zeros((len(X_te), K))
    prob[:, m.classes_] = m.predict_proba(esc.transform(X_te))
    return prob

def matriz_features(fams):
    cols = [x.mean(-1) for f, x in fams.items() if f not in FAMILIAS_GLOBAIS]
    glob = [x.mean(-1)[:, None] for f, x in fams.items() if f in FAMILIAS_GLOBAIS]
    return torch.cat([c.reshape(c.shape[0], -1) for c in cols] + glob, 1).numpy()

def treinar_logistica_multinomial(fams_fis, y_fis, fams_te, K):
    """Concorrente comum: regressão logística multinomial (scikit-learn) com todas as features lado a lado."""
    def matriz(fams):
        cols = [(x.mean(-1) if x.dim() == 3 else x.mean(-1)[:, None].expand(-1, 1)) for f, x in fams.items() if f not in FAMILIAS_GLOBAIS]
        glob = [x.mean(-1)[:, None] for f, x in fams.items() if f in FAMILIAS_GLOBAIS]
        return torch.cat([c.reshape(c.shape[0], -1) for c in cols] + glob, 1).numpy()
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(matriz(fams_fis), y_fis)
    prob = np.zeros((next(iter(fams_te.values())).shape[0], K))
    prob[:, lr.classes_] = lr.predict_proba(matriz(fams_te))
    return prob

def aurc(prob, y):
    """Área sob a curva risco-cobertura: taxa de erro média quando se aceitam só as k respostas mais confiantes, k = 1..N."""
    ordem = np.argsort(-prob.max(1), kind="stable")
    erros = (prob.argmax(1)[ordem] != y[ordem]).astype(float)
    return (np.cumsum(erros) / np.arange(1, len(y) + 1)).mean()

def avaliar(prob, y):
    from sklearn.metrics import f1_score
    pred = prob.argmax(1)
    erro = (pred != y).astype(int)
    um = np.eye(prob.shape[1])[y]
    return dict(acuracia=(pred == y).mean(), f1_macro=f1_score(y, pred, average="macro"),
                nll=-np.log(prob[np.arange(len(y)), y] + EPS).mean(), brier=((prob - um) ** 2).sum(1).mean(),
                ece=ece(prob, y), auroc_erro=roc_auc_score(erro, 1 - prob.max(1)) if 0 < erro.sum() < len(erro) else np.nan,
                aurc=aurc(prob, y))

# configurações comparadas: (nome, famílias por classe, famílias globais, papel das globais, fusão, escolher L e lam?)
_C = list(FAMILIAS_CLASSE); _O = list(FAMILIAS_OSC); _M = list(FAMILIAS_MEIO); _G = list(FAMILIAS_GLOBAIS)
_X = list(FAMILIAS_CONTRASTE)
CONFIGS = [
    ("v1 inicial (média)",         _C + _O, _G, "regras", "media", False),
    ("v1 inicial (representante)", _C + _O, _G, "regras", "representante", False),
    ("v1 inicial (Choquet)",       _C + _O, _G, "regras", "choquet", False),
    ("v2 sem oscilação_k",         _C,      _G, "regras", "media", False),
    ("v3 só A_k",                  ["suporte_k"], [], "regras", "media", False),
    ("v4 globais na calibração",   _C,      _G, "calibracao", "media", False),
    ("v5 + camadas do meio (média)",   _C + _M, _G, "calibracao", "media", False),
    ("v5 + camadas do meio (Choquet)", _C + _M, _G, "calibracao", "choquet", False),
    ("v6a v5 + contraste (média)",          _C + _M + _X, _G, "calibracao", "media", False),
    ("v6b + regras escolhidas (média)",     _C + _M + _X, _G, "calibracao", "media", True),
    ("v6c + Choquet nas famílias 3+",       _C + _M + _X, _G, "calibracao", "misto", True),
    # v7: entradas e escolha de tamanho da v6b, regras com peso por classe e 4 funções no passo 3
    ("v7 regras por classe (soma)",         _C + _M + _X, _G, "calibracao", "media", True, "soma"),
    ("v7 regras por classe (máximo)",       _C + _M + _X, _G, "calibracao", "media", True, "maximo"),
    ("v7 regras por classe (Choquet)",      _C + _M + _X, _G, "calibracao", "media", True, "choquet"),
    ("v7 regras por classe (CC mín.)",      _C + _M + _X, _G, "calibracao", "media", True, "cc"),
    ("v8 TSK 1a ordem (consequente por classe)", _C + _M + _X, _G, "calibracao", "media", True, "tsk"),
]
PARADA = False          # rede com parada antecipada (--parada_antecipada)
COMBINAR = False        # ideia 1: v7 CC junto com a rede (--combinar)
VERSOES = None          # prefixos das versões a rodar (None = todas); ex.: ["v1", "v5", "v6"]

def rodar_fis(gl, pc, y, yhat, prob_rede, i_fis, i_te, seed, nome="", X=None, Hpen=None):
    todas = FAMILIAS_CLASSE | FAMILIAS_OSC | FAMILIAS_MEIO | FAMILIAS_CONTRASTE | FAMILIAS_GLOBAIS
    linhas, shap, regras = [], [], []
    linhas.append(dict(config="softmax da rede", **avaliar(prob_rede[i_te], y[i_te])))
    T = temperatura(prob_rede[i_fis], y[i_fis])
    linhas.append(dict(config="softmax + temperatura", **avaliar(aplicar_temperatura(prob_rede[i_te], T), y[i_te])))
    for cfg, fc, fg, papel, modo, escolher, *resto in CONFIGS:
        agg = resto[0] if resto else None
        if VERSOES and not any(cfg.startswith(v) for v in VERSOES):
            continue
        fam = {f: todas[f] for f in fc + fg}
        esc = orientar_e_escolher(gl, pc, i_fis, y, yhat, fam)
        f_fis = montar_entradas(gl, pc, i_fis, i_fis, modo, esc, fam)
        f_te = montar_entradas(gl, pc, i_fis, i_te, modo, esc, fam)
        if escolher:
            (prob, fus, cal), L, lam = treinar_fis_escolhido(f_fis, y[i_fis], f_te, modo, seed, papel, agg=agg)
        else:
            (prob, fus, cal), L, lam = treinar_fis(f_fis, y[i_fis], f_te, modo, seed, papel, agg=agg), 16, 0.0
        linhas.append(dict(config=cfg, regras_L=L, lam=lam, **avaliar(prob, y[i_te])))
        if fus is not None:
            for f, ch in fus.items():
                phi, inter = ch.shapley()
                for i, mtr in enumerate(todas[f]):
                    shap.append(dict(config=cfg, familia=f, termo=mtr, tipo="shapley", valor=phi[i]))
                for (i, j), v in inter.items():
                    shap.append(dict(config=cfg, familia=f, termo=f"{todas[f][i]} x {todas[f][j]}", tipo="interacao", valor=v))
        if cal is not None and cfg == "v5 + camadas do meio (média)":
            w = cal.w.detach().numpy()
            for i, f in enumerate([f for f in fam if f in FAMILIAS_GLOBAIS]):
                for t, termo in enumerate(("baixa", "média", "alta")):
                    regras.append(dict(familia=f, termo=termo, peso=w[i, t]))
    # concorrentes não fuzzy: mesmas famílias e mesmos dados limpos da v5 e, à parte, da v6 (com o contraste)
    for sufixo, fc in (("mesmas features", _C + _M), ("features da v6", _C + _M + _X)):
        fam = {f: todas[f] for f in fc + _G}
        esc = orientar_e_escolher(gl, pc, i_fis, y, yhat, fam)
        f_fis = montar_entradas(gl, pc, i_fis, i_fis, "media", esc, fam)
        f_te = montar_entradas(gl, pc, i_fis, i_te, "media", esc, fam)
        linhas.append(dict(config=f"logística condicional ({sufixo})",
                           **avaliar(treinar_logistica_condicional(f_fis, y[i_fis], f_te, seed), y[i_te])))
        linhas.append(dict(config=f"logística multinomial ({sufixo})",
                           **avaliar(treinar_logistica_multinomial(f_fis, y[i_fis], f_te, prob_rede.shape[1]), y[i_te])))
        if sufixo == "features da v6":                         # mesma logística, mas com C escolhido por validação (ajuste justo)
            linhas.append(dict(config="logística multinomial (features da v6, C por validação)",
                               **avaliar(lr_cv(matriz_features(f_fis), y[i_fis], matriz_features(f_te), prob_rede.shape[1], seed), y[i_te])))
    if COMBINAR and Hpen is not None:
        linhas += combinar_v7_com_rede(gl, pc, y, yhat, prob_rede, i_fis, i_te, seed, Hpen, todas)
    # concorrentes que usam os rótulos limpos da parte do FIS SEM ler o interior da rede
    K = prob_rede.shape[1]
    if X is not None:
        linhas.append(dict(config="LR nos atributos originais (só limpos)", **avaliar(lr_cv(X[i_fis], y[i_fis], X[i_te], K, seed), y[i_te])))
        linhas.append(dict(config="MLP só nos limpos", **avaliar(mlp_limpos(X[i_fis], y[i_fis], X[i_te], K, seed), y[i_te])))
    if Hpen is not None:
        linhas.append(dict(config="última camada retreinada (só limpos)", **avaliar(lr_cv(Hpen[i_fis], y[i_fis], Hpen[i_te], K, seed), y[i_te])))
    out = [pd.DataFrame(x).assign(dataset=nome, semente=seed) for x in (linhas, shap, regras)]
    return out

def subamostrar(y, idx, n, seed):
    """Conjunto limpo menor: até n exemplos por classe, sorteados de idx (n=None: todos)."""
    if n is None:
        return idx
    rng = np.random.default_rng(seed + 777)
    partes = [rng.choice(idx[y[idx] == c], min(n, int((y[idx] == c).sum())), replace=False) for c in np.unique(y[idx])]
    return np.sort(np.concatenate(partes))

def combinar_v7_com_rede(gl, pc, y, yhat, prob_rede, i_fis, i_te, seed, Hpen, todas, dobras=3):
    """Ideia 1: a v7 CC entra JUNTO com a rede na softmax.
    As notas da v7 usadas para treinar a junção vêm de validação cruzada (cada exemplo limpo recebe a nota de uma v7
    que não o viu); no teste usa-se a v7 treinada com todos os limpos."""
    from sklearn.model_selection import StratifiedKFold, KFold
    from scipy.optimize import minimize
    K = prob_rede.shape[1]
    fam = {f: todas[f] for f in _C + _M + _X + _G}
    esc = orientar_e_escolher(gl, pc, i_fis, y, yhat, fam)
    f_fis = montar_entradas(gl, pc, i_fis, i_fis, "media", esc, fam)
    f_te = montar_entradas(gl, pc, i_fis, i_te, "media", esc, fam)
    yf = y[i_fis]
    (p_te, _, _), L, lam = treinar_fis_escolhido(f_fis, yf, f_te, "media", seed, "calibracao", agg="cc")
    cont = np.bincount(yf)
    cv = (StratifiedKFold(dobras, shuffle=True, random_state=seed + 1) if cont[cont > 0].min() >= dobras
          else KFold(dobras, shuffle=True, random_state=seed + 1))
    p_oof = np.zeros((len(yf), K))
    sub = lambda fams, i: {f: x[i] for f, x in fams.items()}
    for tr, va in cv.split(np.zeros(len(yf)), yf):
        p_oof[va] = treinar_fis(sub(f_fis, tr), yf[tr], sub(f_fis, va), "media", seed, "calibracao", L=L, lam=lam, agg="cc")[0]
    lv_oof, lv_te = np.log(p_oof + EPS), np.log(p_te + EPS)
    lr_fis, lr_te = np.log(prob_rede[i_fis] + EPS), np.log(prob_rede[i_te] + EPS)
    linhas = [dict(config="v7 regras por classe (CC mín.)", regras_L=L, lam=lam, **avaliar(p_te, y[i_te]))]
    # 1b: logit final = alfa * logit da rede + beta * logit da v7 (só dois números aprendidos, ambos >= 0)
    def nll(t):
        z = np.exp(t[0]) * lr_fis + np.exp(t[1]) * lv_oof
        z -= z.max(1, keepdims=True)
        return -(z[np.arange(len(yf)), yf] - np.log(np.exp(z).sum(1))).mean()
    t = minimize(nll, np.zeros(2), method="L-BFGS-B", bounds=[(-6, 4), (-6, 4)]).x
    z = np.exp(t[0]) * lr_te + np.exp(t[1]) * lv_te
    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    linhas.append(dict(config="rede + v7 CC (alfa, beta)", alfa=float(np.exp(t[0])), beta=float(np.exp(t[1])), **avaliar(p, y[i_te])))
    # 1a: última camada retreinada com a penúltima camada E as notas da v7 como entradas
    linhas.append(dict(config="última camada + v7 CC (só limpos)",
                       **avaliar(lr_cv(np.hstack([Hpen[i_fis], lv_oof]), yf, np.hstack([Hpen[i_te], lv_te]), K, seed), y[i_te])))
    return linhas

def com_ruido(y, idx, taxa, K, seed):
    """Troca a classe de uma fração `taxa` dos rótulos em idx por outra classe sorteada (ruído simétrico)."""
    yr = y.copy()
    if taxa <= 0:
        return yr
    rng = np.random.default_rng(seed + 1000)
    trocar = rng.choice(idx, size=int(round(taxa * len(idx))), replace=False)
    yr[trocar] = (y[trocar] + rng.integers(1, K, size=len(trocar))) % K
    return yr

def rodar_uma(X, y, seed, nome="", ruido=0.0, limpos=None):
    """ruido: fração de rótulos trocados SÓ no treino da rede; as partes do FIS e de teste ficam limpas."""
    K = int(y.max()) + 1
    X, i_rede, i_fis, i_te = dividir(X, y, seed)
    y_rede = com_ruido(y, i_rede, ruido, K, seed)
    rede = treinar_rede(X[i_rede], y_rede[i_rede], K, seed, parada=PARADA)
    prob_rede, camadas = ler_rede(rede, X)
    yhat = prob_rede.argmax(1)
    i_ref = i_rede[:5000]
    sondas = treinar_sondas([A[i_ref] for A in camadas], yhat[i_ref])
    P = aplicar_sondas(sondas, camadas, K)
    gl, pc = metricas(P, prob_rede, yhat)
    Hpen = camadas[-1]
    _, dref = familiaridade(Hpen[i_ref], yhat[i_ref], Hpen[i_ref], yhat[i_ref], mesmo=True)
    nu, dist = familiaridade(Hpen, yhat, Hpen[i_ref], yhat[i_ref])
    gl["nu"], gl["delta"] = nu, dist / (np.median(dref) + EPS)

    linhas = []
    for parte, idx in (("fis", i_fis), ("teste", i_te)):
        d = pd.DataFrame({"exemplo": np.repeat(idx, K), "classe_k": np.tile(np.arange(K), len(idx))})
        d["parte"], d["semente"], d["y"], d["yhat"] = parte, seed, np.repeat(y[idx], K), np.repeat(yhat[idx], K)
        for m in GLOBAIS:
            d[m] = np.repeat(gl[m][idx], K)
        for m in POR_CLASSE:
            d[m] = pc[m][idx].ravel()
        linhas.append(d)
    tab = pd.concat(linhas, ignore_index=True)

    Pk = pd.DataFrame({m: pc[m][i_te].ravel() for m in POR_CLASSE})
    corr_k = Pk.sample(min(len(Pk), 20000), random_state=seed).corr(method="spearman")
    alvo_k = (np.arange(K)[None, :] == y[i_te][:, None]).astype(int).ravel()
    info = []
    for m in POR_CLASSE:
        au, au_alem = auroc_orientada(pc[m][i_te].ravel(), alvo_k, estrato=pc["escore_final"][i_te].ravel())
        info.append(dict(metrica=m, auroc=au, auroc_alem=au_alem))
    info = pd.DataFrame(info).assign(dataset=nome, semente=seed)

    if limpos is None:
        res, shap, regras = rodar_fis(gl, pc, y, yhat, prob_rede, i_fis, i_te, seed, nome, X=X, Hpen=Hpen)
    else:                                                      # curva do tamanho do conjunto limpo: a MESMA rede para todos
        res, shap, regras = [], [], []
        for n in limpos:
            i_sub = subamostrar(y, i_fis, n, seed)
            r_, s_, g_ = rodar_fis(gl, pc, y, yhat, prob_rede, i_sub, i_te, seed, nome, X=X, Hpen=Hpen)
            rot = "todos" if n is None else str(n)
            res.append(r_.assign(limpos_por_classe=rot, n_limpos=len(i_sub)))
            shap.append(s_.assign(limpos_por_classe=rot)); regras.append(g_.assign(limpos_por_classe=rot))
        res, shap, regras = pd.concat(res), pd.concat(shap), pd.concat(regras)
    conf = dict(acuracia_rede=(yhat[i_te] == y[i_te]).mean(), concordancia_sonda_final=(P[i_te, -1].argmax(1) == yhat[i_te]).mean(),
                ruido_real=(y_rede[i_rede] != y[i_rede]).mean())
    return dict(tab=tab, corr_k=corr_k, info=info, res=res, shap=shap, regras=regras, conf=conf)

def ler_csv(caminho):
    df = pd.read_csv(caminho).dropna()
    X = df.iloc[:, :-1].to_numpy(np.float32)
    y = LabelEncoder().fit_transform(df.iloc[:, -1])
    return X, y

def baixar_pmlb(nome, pasta):
    """Baixa um dataset do PMLB (repositório EpistasisLab/pmlb) e salva como CSV com a classe na última coluna."""
    import urllib.request, io
    os.makedirs(pasta, exist_ok=True)
    destino = os.path.join(pasta, f"{nome}.csv")
    if not os.path.exists(destino):
        url = f"https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{nome}/{nome}.tsv.gz"
        df = pd.read_csv(io.BytesIO(urllib.request.urlopen(url, timeout=60).read()), sep="\t", compression="gzip")
        df.to_csv(destino, index=False)                       # a coluna 'target' já é a última
    return destino

def main():
    ap = argparse.ArgumentParser(description="Métricas de trajetória nas sondas + cabeça fuzzy no lugar da softmax.")
    ap.add_argument("csvs", nargs="*", help="CSVs com a classe na última coluna")
    ap.add_argument("--pmlb", nargs="*", default=[], help="nomes de datasets do PMLB para baixar e rodar (ex.: satimage vehicle)")
    ap.add_argument("--ruido", nargs="*", type=float, default=[0.0], help="frações de rótulos trocados no treino da rede (ex.: 0 0.2 0.4)")
    ap.add_argument("--sementes", nargs="*", type=int, default=list(SEMENTES))
    ap.add_argument("--saida", default="saida_cabeca_fuzzy")
    ap.add_argument("--versoes", nargs="*", default=None, help="só as versões com estes prefixos (ex.: v1 v5 v6); padrão: todas")
    ap.add_argument("--parada_antecipada", action="store_true", help="rede com parada antecipada numa validação de rótulos ruidosos")
    ap.add_argument("--combinar", action="store_true", help="ideia 1: v7 CC junto com a rede na softmax (alfa, beta) e na última camada")
    ap.add_argument("--limpos", nargs="*", default=None,
                    help="curva do conjunto limpo: exemplos limpos por classe na parte do FIS (ex.: 5 10 25 50 todos)")
    a = ap.parse_args()
    global VERSOES, PARADA, COMBINAR
    VERSOES, PARADA, COMBINAR = a.versoes, a.parada_antecipada, a.combinar
    os.makedirs(a.saida, exist_ok=True)
    csvs = list(a.csvs) + [baixar_pmlb(n, os.path.join(a.saida, "dados_pmlb")) for n in a.pmlb]
    limpos = None if a.limpos is None else [None if v == "todos" else int(v) for v in a.limpos]
    res, shaps, regras, infos, confs = [], [], [], [], []
    arq = os.path.join(a.saida, "resultados.csv")
    feitas = set()
    if os.path.exists(arq):                                    # retoma uma rodada interrompida
        ant = pd.read_csv(arq); res.append(ant)
        feitas = set(zip(ant.ruido.round(4), ant.dataset, ant.semente))
        print(f"retomando: {len(feitas)} rodadas já feitas", flush=True)
    for taxa in a.ruido:
        for c in csvs:
            nome = os.path.splitext(os.path.basename(c))[0]
            X, y = ler_csv(c)
            for s in a.sementes:
                if (round(taxa, 4), nome, s) in feitas:
                    continue
                t0 = time.time(); r = rodar_uma(X, y, s, nome, ruido=taxa, limpos=limpos)
                res.append(r["res"].assign(ruido=taxa)); shaps.append(r["shap"].assign(ruido=taxa))
                regras.append(r["regras"].assign(ruido=taxa)); infos.append(r["info"].assign(ruido=taxa))
                confs.append(dict(dataset=nome, semente=s, ruido=taxa, **r["conf"]))
                pd.concat(res).to_csv(os.path.join(a.saida, "resultados.csv"), index=False)
                print(f"ruído {taxa:.0%}", nome, s, f"{time.time()-t0:.0f}s",
                      r["res"].set_index("config")["acuracia"].round(3).to_dict(), flush=True)
    if shaps:                                                  # só as rodadas desta execução
        pd.concat(shaps).to_csv(os.path.join(a.saida, "shapley.csv"), index=False)
        pd.concat(regras).to_csv(os.path.join(a.saida, "regras_calibracao.csv"), index=False)
        pd.concat(infos).to_csv(os.path.join(a.saida, "informacao_por_classe.csv"), index=False)
        pd.DataFrame(confs).to_csv(os.path.join(a.saida, "conferencia.csv"), index=False)
    print(pd.concat(res).groupby(["ruido", "config"])[["acuracia", "f1_macro", "nll", "brier", "ece", "auroc_erro", "aurc"]].mean().round(3).to_string())

if __name__ == "__main__":
    main()
