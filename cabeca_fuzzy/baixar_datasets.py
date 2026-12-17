"""Baixa os datasets do artigo pelo OpenML e salva um CSV por dataset, com a classe na ÚLTIMA coluna.

Uso:
    python cabeca_fuzzy/baixar_datasets.py --saida dados_tabulares

Colunas de texto viram números (códigos), valores faltando são preenchidos (mediana ou moda)
e colunas que são só identificadores (ex.: o nome do animal no zoo) são removidas.
"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.datasets import fetch_openml

# nome no arquivo -> nome no OpenML (versão 1)
DATASETS = {
    "dermatology": "dermatology",
    "iris": "iris",
    "glass": "glass",
    "breast_cancer_wisconsin": "wdbc",
    "heart_statlog": "heart-statlog",
    "wine": "wine",
    "zoo": "zoo",
    "australian_credit": "Australian",
    "hepatitis": "hepatitis",
    "ionosphere": "ionosphere",
}

def limpar(X, y):
    X = X.copy()
    for c in list(X.columns):
        col = X[c]
        if not pd.api.types.is_numeric_dtype(col) or isinstance(col.dtype, pd.CategoricalDtype):
            if col.nunique() > 0.9 * len(col):            # identificador (um valor por linha): sai
                X = X.drop(columns=c)
                continue
            moda = col.mode(dropna=True)
            col = col.astype(object).fillna(moda.iloc[0] if len(moda) else "faltando")
            X[c] = pd.Categorical(col).codes
        else:
            X[c] = pd.to_numeric(col, errors="coerce")
            X[c] = X[c].fillna(X[c].median())
    ok = ~pd.isna(y)
    return X[ok], y[ok]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="dados_tabulares")
    a = ap.parse_args()
    os.makedirs(a.saida, exist_ok=True)
    for arquivo, nome in DATASETS.items():
        try:
            d = fetch_openml(name=nome, version=1, as_frame=True, parser="auto")
            X, y = limpar(d.data, d.target)
            df = X.assign(classe=y.astype(str).values)
            df.to_csv(os.path.join(a.saida, f"{arquivo}.csv"), index=False)
            print(f"{arquivo:25s} {len(df):5d} exemplos, {X.shape[1]:3d} atributos, {df.classe.nunique()} classes")
        except Exception as e:
            print(f"{arquivo:25s} FALHOU: {type(e).__name__}: {str(e)[:120]}")

if __name__ == "__main__":
    main()
