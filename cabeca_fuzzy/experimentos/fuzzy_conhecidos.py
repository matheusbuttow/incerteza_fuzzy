"""Classificadores fuzzy conhecidos (e um teto não fuzzy) como detectores do erro da rede, nas mesmas 21 entradas da
v9-z (sl.entradas_v9z). Tudo é treinado e escolhido só no conjunto limpo; o teste só é usado para medir.

Métodos:
  gbm        HistGradientBoosting (profundidade e taxa por validação cruzada 3x no conjunto limpo)  -- teto não fuzzy
  rf         Random forest, 300 árvores (min_samples_leaf por validação cruzada)                     -- teto não fuzzy
  ftree      Árvore de decisão fuzzy (pacote fuzzytree; profundidade por validação cruzada)
  fbag       50 árvores fuzzy por bagging (profundidade da melhor ftree)
  exfz       Sistema fuzzy genético (pacote ex-fuzzy): 6 regras, até 3 antecedentes, 3 termos por entrada, 30 gerações
  l1b3       Logística L1 sobre os graus baixa/média/alta de cada entrada (3 conjuntos suaves; 63 atributos)
  l1t5       Logística L1 sobre 5 conjuntos triangulares por entrada (105 atributos)
O FURIA não entrou: o Weka e o pacote do FURIA vêm do Maven Central, que a rede desta sessão recusou.

    python fuzzy_conhecidos.py CACHE --saida DIR [--ruido 40] [--parte 1/2] [--metodos gbm,rf,...]
"""
import argparse
import glob
import os
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # flr.py e fuzzy_lr.py (o Python daqui roda em modo seguro)
import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.metrics import log_loss  # noqa: E402
import seletiva as sl  # noqa: E402

METODOS = ["gbm", "rf", "ftree", "fbag", "exfz", "l1b3", "l1t5", "lrb3", "fr2"]


def _remendar_fuzzytree():
    """fuzzytree 0.2.0 chama _check_sample_weight(sw, X, dtype) com dtype posicional; no scikit-learn 1.9 ele é só por nome."""
    import fuzzytree._classes as fc
    if getattr(fc, "_remendado", False):
        return
    orig = fc._check_sample_weight
    fc._check_sample_weight = lambda sw, X, dtype=None, **k: orig(sw, X, dtype=dtype, **k)
    fc._remendado = True


def _cv_escolhe(fazer, grade, X, e, seed, dobras=3):
    """Escolhe o parâmetro de menor log-loss média em validação cruzada estratificada no conjunto limpo."""
    cv = StratifiedKFold(dobras, shuffle=True, random_state=seed)
    melhor = None
    for g in grade:
        ll = []
        for tr, va in cv.split(X, e):
            if len(np.unique(e[tr])) < 2:
                continue
            p = np.clip(fazer(g).fit(X[tr], e[tr]).predict_proba(X[va])[:, 1], 1e-6, 1 - 1e-6)
            ll.append(log_loss(e[va], p, labels=[0, 1]))
        m = np.mean(ll) if ll else np.inf
        if melhor is None or m < melhor[0]:
            melhor = (m, g)
    return melhor[1]


def graus(X, tipo):
    X = np.clip(X, 0, 1)
    if tipo == "b3":
        G = [(1 - X) ** 2, 4 * X * (1 - X), X ** 2]
    else:                                                       # 5 triangulares com picos em 0, .25, .5, .75, 1
        G = [np.maximum(0, 1 - np.abs(X - c) / 0.25) for c in (0, 0.25, 0.5, 0.75, 1)]
    return np.concatenate(G, 1)


def ajustar(metodo, Xtr, etr, Xte, seed):
    """Devolve (risco no teste, número de regras, número de termos)."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, BaggingClassifier
    from sklearn.linear_model import LogisticRegressionCV
    if metodo == "gbm":
        f = lambda g: HistGradientBoostingClassifier(max_depth=g[0], learning_rate=g[1], max_iter=200, l2_regularization=1.0,
                                                     random_state=seed)
        g = _cv_escolhe(f, [(2, 0.05), (2, 0.1), (3, 0.05), (3, 0.1)], Xtr, etr, seed)
        m = f(g).fit(Xtr, etr)
        return m.predict_proba(Xte)[:, 1], np.nan, np.nan
    if metodo == "rf":
        f = lambda g: RandomForestClassifier(n_estimators=300, min_samples_leaf=g, random_state=seed, n_jobs=1)
        m = f(_cv_escolhe(f, [5, 20], Xtr, etr, seed)).fit(Xtr, etr)
        return m.predict_proba(Xte)[:, 1], np.nan, np.nan
    if metodo in ("ftree", "fbag"):
        _remendar_fuzzytree()
        from fuzzytree import FuzzyDecisionTreeClassifier
        f = lambda g: FuzzyDecisionTreeClassifier(max_depth=g, min_membership_leaf=5.0)
        # a profundidade é escolhida numa subamostra estratificada de até 600 exemplos (a fuzzytree é Python puro:
        # a validação no conjunto inteiro levava 80 s por caso nos datasets grandes)
        if len(etr) > 600:
            from sklearn.model_selection import train_test_split
            iv, _ = train_test_split(np.arange(len(etr)), train_size=600, stratify=etr, random_state=seed)
        else:
            iv = np.arange(len(etr))
        d = _cv_escolhe(f, [2, 3, 4], Xtr[iv], etr[iv], seed)
        if metodo == "ftree":
            m = f(d).fit(Xtr, etr)
            return m.predict_proba(Xte)[:, 1], m.get_n_leaves(), m.get_n_leaves() * m.get_depth()
        # 25 árvores, cada uma numa amostra de até 300 exemplos: a fuzzytree é Python puro e 50 árvores no conjunto
        # inteiro levavam vários minutos por caso nos datasets grandes.
        m = BaggingClassifier(estimator=f(d), n_estimators=25, max_samples=min(1.0, 300 / len(etr)), random_state=seed,
                              n_jobs=1).fit(Xtr, etr)
        folhas = sum(t.get_n_leaves() for t in m.estimators_)
        return m.predict_proba(Xte)[:, 1], folhas, np.nan
    if metodo == "exfz":
        import ex_fuzzy.evolutionary_fit as EF
        # 'mixture' dá um escore contínuo; a inferência padrão (regra vencedora) deixa 77-98% de empates no teste.
        kw = dict(nRules=10, nAnts=3, n_gen=100, pop_size=50, patience=100, random_state=seed, verbose=False,
                  inference="mixture")
        try:
            m = EF.BaseFuzzyRulesClassifier(n_linguistic_variables=3, **kw); m.fit(Xtr, etr)
        except IndexError:
            # ex-fuzzy 3.5.0 quebra ao otimizar as pertinências em conjuntos limpos pequenos (IndexError na decodificação);
            # nesses casos usa partições fixas de 3 termos no intervalo [0, 1].
            import ex_fuzzy.utils as EU, ex_fuzzy.fuzzy_sets as FS
            lv = EU.construct_partitions(np.vstack([Xtr, np.zeros((1, Xtr.shape[1])), np.ones((1, Xtr.shape[1]))]),
                                         FS.FUZZY_SETS.t1, n_partitions=3)
            m = EF.BaseFuzzyRulesClassifier(linguistic_variables=lv, **kw); m.fit(Xtr, etr)
        p = m.predict_proba(Xte)[:, 1]
        rbs = m.rule_base.get_rulebases()
        n_regras = sum(len(r) for r in rbs)
        n_termos = sum(int((np.asarray(r.get_rulebase_matrix()) >= 0).sum()) for r in rbs if len(r))
        return p, n_regras, n_termos
    if metodo in ("l1b3", "l1t5", "lrb3", "fr2"):
        if metodo == "l1b3":
            G = lambda X: graus(X, "b3")
        elif metodo == "l1t5":
            G = lambda X: graus(X, "t5")
        elif metodo == "lrb3":                                  # entradas cruas + graus: a logística é um caso particular
            G = lambda X: np.concatenate([X, graus(X, "b3")], 1)
        else:                                                   # regras de 1 e 2 antecedentes (t-norma produto), escolhidas por L1
            def G(X):
                g = graus(X, "b3"); d = X.shape[1]
                gi = [g[:, [j, j + d, j + 2 * d]] for j in range(d)]
                pares = [(gi[a][:, s] * gi[b][:, t])[:, None] for a in range(d) for b in range(a + 1, d)
                         for s in range(3) for t in range(3)]
                return np.concatenate([g] + pares, 1)
        m = LogisticRegressionCV(Cs=10, cv=StratifiedKFold(3, shuffle=True, random_state=seed), penalty="l1",
                                 solver="liblinear", scoring="neg_log_loss", max_iter=2000).fit(G(Xtr), etr)
        nz = int((np.abs(m.coef_[0]) > 1e-8).sum())
        return m.predict_proba(G(Xte))[:, 1], nz, nz
    if metodo.startswith("cvx_"):                               # base de regras ajustada como logística convexa (fuzzy_lr.py)
        import fuzzy_lr
        tipo = metodo[4:]
        if tipo.endswith("_ke"):                                # 22ª entrada: kNN fuzzy de erro no espaço das 21 entradas
            utr, ute = fuzzy_lr.erro_vizinhos(Xtr, etr, Xte)
            Xtr, Xte, tipo = np.column_stack([Xtr, utr]), np.column_stack([Xte, ute]), tipo[:-3]
        r, g, C, m = fuzzy_lr.ajustar(tipo, Xtr, etr, Xte, seed, reps=1)
        d = Xtr.shape[1]
        if g["s"] == 0:
            nr = 1                                              # caiu na logística: uma regra só
        elif g["tipo"] == "gamfz":
            nr = 1 + 3 * d                                      # parte linear + uma regra por termo de cada entrada
        else:
            nr = 2 if g["tipo"] == "tsk2" else 3
        ESCOLHAS[metodo] = dict(s=g["s"], v=g.get("v", ""), C=C)
        return r, nr, int((np.abs(m.coef_[0]) > 1e-9).sum())
    if metodo.startswith("flr"):                                # regressão logística fuzzy (flr.py)
        import flr
        return flr.risco(metodo, Xtr, etr, Xte, seed)
    raise ValueError(metodo)


ESCOLHAS = {}


def entradas_ensemble(arq):
    """Risco do ensemble profundo (rede base + 4 redes extras, já treinadas no cache) e do MC dropout:
    1 - média das probabilidades da classe prevista pela rede base. Devolve os riscos crus no teste e a coluna do
    ensemble normalizada pela ECDF do conjunto limpo (para usar como 22ª entrada), no limpo e no teste."""
    import analise_features as af
    import deteccao_erro as de
    d = np.load(arq)
    y, yhat, i_fis, i_te, seed = d["y"], d["yhat"], d["i_fis"], d["i_te"], int(d["seed"])
    ar = np.arange(len(y))
    pt = np.concatenate([d["prob"][None], d["prob_ens"]])
    r_ens = 1 - pt[:, ar, yhat].mean(0)
    r_mc = 1 - d["prob_mc"][ar, yhat]
    i_sub = af.subamostrar(y, i_fis, None, seed)
    col = de.ecdf_cols(r_ens[i_fis, None], r_ens[:, None])[:, 0]
    return r_ens[i_te], r_mc[i_te], col[i_sub], col[i_te], r_ens[i_sub]


def caso(arq, metodos):
    warnings.filterwarnings("ignore")
    ESCOLHAS.clear()
    Xtr, etr, Xte, ete, seed, ruido = sl.entradas_v9z(arq)
    if not (2 <= etr.sum() <= len(etr) - 2 and 0 < ete.sum() < len(ete)):
        return None
    out = dict(erro=ete, dataset=os.path.basename(arq).split("__")[0], semente=seed, ruido=ruido)
    ens = entradas_ensemble(arq) if any(("ens" in m) or m == "mc" or m.startswith("off_") for m in metodos) else None
    for mt in metodos:
        t0 = time.time()
        try:
            if mt in ("ens", "mc"):                             # concorrentes tradicionais: ensemble profundo e MC dropout
                r, nr, nt = (ens[0] if mt == "ens" else ens[1]), np.nan, np.nan
            elif mt.startswith("off_"):                         # correção fuzzy sobre o risco do ensemble (offset)
                import fuzzy_lr
                r, g, C, t = fuzzy_lr.ajustar_offset(mt[4:], Xtr, etr, Xte, ens[4], ens[0], seed)
                nr = 1 if g["s"] == 0 else {"tsk2": 2, "gamfz": 1 + 3 * Xtr.shape[1]}.get(g["tipo"], 1)
                nt = int((np.abs(t[1:]) > 1e-6).sum()); ESCOLHAS[mt] = dict(s=g["s"], v=g.get("v", ""), C=C)
            elif mt.endswith("_ens"):                           # mesmo método com o risco do ensemble como 22ª entrada
                r, nr, nt = ajustar(mt[:-4], np.column_stack([Xtr, ens[2]]), etr, np.column_stack([Xte, ens[3]]), seed)
                if mt[:-4] in ESCOLHAS:                         # aqui a variável 21 do TSK é o risco do ensemble
                    ESCOLHAS[mt] = ESCOLHAS.pop(mt[:-4])
            else:
                r, nr, nt = ajustar(mt, Xtr, etr, Xte, seed)
            out[f"r_v9z0_fz_{mt}"] = np.asarray(r, float)
        except Exception as exc:                                # registra a falha e segue com os outros métodos
            out[f"falha_{mt}"] = repr(exc)[:300]; nr = nt = np.nan
        out[f"regras_{mt}"], out[f"termos_{mt}"], out[f"seg_{mt}"] = nr, nt, time.time() - t0
        if mt in ESCOLHAS:
            out[f"escolha_{mt}"] = repr(ESCOLHAS[mt])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("caches", nargs="+"); ap.add_argument("--saida", required=True)
    ap.add_argument("--ruido", default="40"); ap.add_argument("--parte", default="1/1")
    ap.add_argument("--metodos", default=",".join(METODOS))
    ap.add_argument("--apenas", default="", help="só estes datasets, separados por vírgula")
    ap.add_argument("--pular-se-tem", default="", help="PASTA:CHAVE: pula o caso se o arquivo dele nessa pasta já tem a chave")
    a = ap.parse_args()
    os.makedirs(a.saida, exist_ok=True)
    i, n = map(int, a.parte.split("/"))
    padrao = "*.npz" if a.ruido == "todos" else f"*__r{a.ruido}.npz"
    arqs = sorted(q for c in a.caches for q in glob.glob(os.path.join(c, padrao)))
    if a.apenas:
        arqs = [q for q in arqs if os.path.basename(q).split("__")[0] in a.apenas.split(",")]
    arqs = arqs[i - 1::n]
    ms = a.metodos.split(",")
    for f in arqs:
        dest = os.path.join(a.saida, os.path.basename(f))
        if os.path.exists(dest):
            continue
        if a.pular_se_tem:
            pasta, chave = a.pular_se_tem.split(":")
            q = os.path.join(pasta, os.path.basename(f))
            if os.path.exists(q) and chave in np.load(q, allow_pickle=True).files:
                continue
        t0 = time.time(); z = caso(f, ms)
        np.savez_compressed(dest, **(z if z is not None else dict(pulado=True)))
        print(f"fz {os.path.basename(f)} ({time.time() - t0:.0f}s)", flush=True)
