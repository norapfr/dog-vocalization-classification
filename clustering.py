"""
clustering.py
=============
Clustering no supervisado, evaluación y construcción del vocabulario.

Funciones públicas
------------------
cluster(X, n_clusters, method)  → (labels, model, scaler)
evaluate(X, pred, true, scaler) → dict de métricas
disambiguate(pred, true, names) → dict vocabulario
results_table(m_mfcc, m_hubert) → pd.DataFrame comparativa
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

try:
    from config import N_CLUSTERS, CLUSTERING_METHOD, RANDOM_STATE
except ImportError:
    from src.config import N_CLUSTERS, CLUSTERING_METHOD, RANDOM_STATE


# ─────────────────────────────────────────────────────────────
# CLUSTERING
# ─────────────────────────────────────────────────────────────

def cluster(
    X: np.ndarray,
    n_clusters: int = N_CLUSTERS,
    method: str = CLUSTERING_METHOD,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, object, StandardScaler]:
    """
    Escala X y aplica clustering.

    Métodos soportados
    ------------------
    "kmeans"  → K-Means (rápido, bueno para clusters convexos)
    "gmm"     → Gaussian Mixture Model (más flexible, más lento)

    Devuelve
    --------
    labels  : array de enteros (N,)
    model   : modelo ajustado
    scaler  : StandardScaler ajustado (para transformar nuevos datos)
    """
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    if method == "kmeans":
        model = KMeans(
            n_clusters=n_clusters,
            n_init=20,
            max_iter=500,
            random_state=random_state,
        )
        labels = model.fit_predict(X_sc)

    elif method == "gmm":
        model = GaussianMixture(
            n_components=n_clusters,
            covariance_type="full",
            max_iter=300,
            n_init=5,
            random_state=random_state,
        )
        labels = model.fit_predict(X_sc)

    else:
        raise ValueError(f"Método no soportado: '{method}'. Usa 'kmeans' o 'gmm'.")

    return labels, model, scaler


# ─────────────────────────────────────────────────────────────
# EVALUACIÓN
# ─────────────────────────────────────────────────────────────

def _purity(true: np.ndarray, pred: np.ndarray) -> float:
    total = 0
    for c in np.unique(pred):
        mask = pred == c
        if mask.sum() == 0:
            continue
        total += np.bincount(true[mask]).max()
    return total / len(pred)


def evaluate(
    X: np.ndarray,
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    scaler: StandardScaler,
) -> dict:
    """
    Métricas internas y externas del clustering.

    Internas (no requieren etiquetas reales)
    ----------------------------------------
    silhouette  : [-1, 1]. Mide separación entre clusters y cohesión interna.

    Externas (comparan con etiquetas verdaderas)
    --------------------------------------------
    nmi     : Normalized Mutual Information [0, 1].
    ari     : Adjusted Rand Index [-1, 1].
    purity  : fracción de elementos de la clase mayoritaria en cada cluster.
    """
    X_sc = scaler.transform(X)
    return {
        "silhouette": float(silhouette_score(X_sc, pred_labels)),
        "nmi":        float(normalized_mutual_info_score(true_labels, pred_labels)),
        "ari":        float(adjusted_rand_score(true_labels, pred_labels)),
        "purity":     float(_purity(true_labels, pred_labels)),
    }


# ─────────────────────────────────────────────────────────────
# VOCABULARIO
# ─────────────────────────────────────────────────────────────

def disambiguate(
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    label_names: list[str],
) -> dict:
    """
    Asigna a cada cluster la etiqueta real dominante.

    Devuelve
    --------
    {
      cluster_id: {
        "dominant_label": str,
        "purity": float,
        "size": int,
        "distribution": {label: count, ...}
      }
    }
    """
    vocab = {}
    for c in sorted(np.unique(pred_labels)):
        mask  = pred_labels == c
        cnts  = np.bincount(true_labels[mask], minlength=len(label_names))
        dom   = int(cnts.argmax())
        vocab[int(c)] = {
            "dominant_label": label_names[dom],
            "purity":         float(cnts[dom] / mask.sum()),
            "size":           int(mask.sum()),
            "distribution":   {
                label_names[i]: int(cnts[i])
                for i in range(len(label_names)) if cnts[i] > 0
            },
        }
    return vocab


# ─────────────────────────────────────────────────────────────
# TABLA COMPARATIVA
# ─────────────────────────────────────────────────────────────

def results_table(
    metrics_mfcc: dict,
    metrics_hubert: dict,
) -> pd.DataFrame:
    """
    Devuelve un DataFrame listo para exportar a LaTeX o CSV.

    Columnas: Métrica | MFCC | HuBERT | Mejor
    """
    rows = []
    for key, label in [
        ("silhouette", "Silhouette"),
        ("nmi",        "NMI"),
        ("ari",        "ARI"),
        ("purity",     "Pureza"),
    ]:
        m = metrics_mfcc[key]
        h = metrics_hubert[key]
        mejor = "MFCC" if m >= h else "HuBERT"
        rows.append({"Métrica": label, "MFCC": round(m, 4),
                     "HuBERT": round(h, 4), "Mejor": mejor})

    return pd.DataFrame(rows)


def print_results(
    metrics_mfcc: dict,
    metrics_hubert: dict,
    vocab_mfcc: dict,
    vocab_hubert: dict,
) -> None:
    """Imprime resumen en consola (estilo tabla de paper)."""
    sep = "─" * 60

    print(f"\n{sep}")
    print("  RESULTADOS CLUSTERING")
    print(sep)
    print(f"  {'Métrica':<14} {'MFCC':>10} {'HuBERT':>10}  {'Mejor'}")
    print(f"  {'-'*14} {'-'*10} {'-'*10}  {'-'*8}")
    for key, label in [
        ("silhouette","Silhouette"),("nmi","NMI"),
        ("ari","ARI"),("purity","Pureza"),
    ]:
        m = metrics_mfcc[key]
        h = metrics_hubert[key]
        mejor = "← MFCC" if m >= h else "← HuBERT"
        print(f"  {label:<14} {m:>10.4f} {h:>10.4f}  {mejor}")

    for tag, vocab in [("MFCC", vocab_mfcc), ("HuBERT", vocab_hubert)]:
        print(f"\n  Vocabulario {tag}:")
        print(f"  {'C':<4} {'Etiqueta dominante':<26} {'Pureza':>8} {'N':>6}")
        print(f"  {'-'*4} {'-'*26} {'-'*8} {'-'*6}")
        for cid, info in sorted(vocab.items()):
            print(f"  C{cid:<3} {info['dominant_label']:<26} "
                  f"{info['purity']:>8.2f} {info['size']:>6,}")
    print()
