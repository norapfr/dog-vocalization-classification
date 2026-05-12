"""
02_prueba_mfcc.py — Prueba 1: MFCC + Clustering
================================================
1. Carga el inventario (o lo recibe como argumento).
2. Extrae vectores MFCC (124 dims por segmento).
3. Busca K óptimo (curva del codo + Silhouette).
4. Aplica K-Means con el K elegido.
5. Evalúa con métricas internas y externas.
6. Desambigua el vocabulario con las etiquetas reales.
7. Guarda matrices, métricas y figuras.

Uso:
    python 02_prueba_mfcc.py --data_dir /ruta/vocab_animales [--n_clusters 7]

Salidas
-------
  data/processed/X_mfcc.npy        ← matriz de características (caché)
  data/processed/true_labels.npy   ← etiquetas reales
  results/figures/elbow_mfcc.png
  results/figures/silhouette_mfcc.png
  results/figures/tsne_prueba_1_mfcc.png
  results/figures/confusion_prueba_1_mfcc.png
  results/figures/vocab_prueba_1_mfcc.png
  results/tables/metrics_mfcc.csv
  results/tables/vocab_mfcc.csv
  data/processed/metrics_mfcc.npy  ← dict guardado con np.save
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import (
    DATA_DIR, PROC_DATA_DIR, TABLES_DIR, N_CLUSTERS, LABEL_MAP, EXCLUDE_LABELS
)
from dataset import build_inventory
from features_mfcc import extract_matrix, search_k
from clustering import cluster, evaluate, disambiguate
from visualization import (
    fig_elbow, fig_silhouette_bars,
    fig_tsne, fig_confusion_heatmap, fig_vocabulary_table,
)


def main(data_dir: Path, n_clusters: int = N_CLUSTERS) -> dict:

    print("\n" + "═" * 60)
    print("  PRUEBA 1 — MFCCs")
    print("═" * 60)

    # ── Inventario ────────────────────────────────────────────
    df = build_inventory(data_dir)

    # Excluir etiquetas de fondo si está configurado
    df = df[~df["label"].isin(EXCLUDE_LABELS)].reset_index(drop=True)
    label_names = [k for k, v in sorted(LABEL_MAP.items(), key=lambda x: x[1])
                   if k not in EXCLUDE_LABELS]

    true_labels = df["label_int"].values
    np.save(PROC_DATA_DIR / "true_labels.npy", true_labels)

    # ── Extracción MFCC ───────────────────────────────────────
    print("\n[1/5] Extrayendo características MFCC…")
    X = extract_matrix(df, cache_path=PROC_DATA_DIR / "X_mfcc.npy")
    print(f"  Matriz MFCC: {X.shape}")

    # ── Selección de K ────────────────────────────────────────
    print("\n[2/5] Buscando K óptimo…")
    k_range = list(range(2, 16))
    k_list, inertias, silhouettes = search_k(X, k_range)

    fig_elbow(k_list, inertias, "Prueba 1 MFCC")
    fig_silhouette_bars(k_list, silhouettes, "Prueba 1 MFCC")

    best_k = k_list[int(np.argmax(silhouettes))]
    print(f"  K óptimo por Silhouette: {best_k}  (configurado: {n_clusters})")

    # ── Clustering ────────────────────────────────────────────
    print(f"\n[3/5] Clustering K-Means K={n_clusters}…")
    pred_labels, model, scaler = cluster(X, n_clusters=n_clusters)
    np.save(PROC_DATA_DIR / "pred_mfcc.npy", pred_labels)

    # ── Evaluación ────────────────────────────────────────────
    print("\n[4/5] Evaluando…")
    metrics = evaluate(X, pred_labels, true_labels, scaler)

    print(f"\n  Silhouette : {metrics['silhouette']:.4f}")
    print(f"  NMI        : {metrics['nmi']:.4f}")
    print(f"  ARI        : {metrics['ari']:.4f}")
    print(f"  Pureza     : {metrics['purity']:.4f}")

    pd.DataFrame([metrics]).to_csv(TABLES_DIR / "metrics_mfcc.csv", index=False)

    # ── Vocabulario ───────────────────────────────────────────
    vocab = disambiguate(pred_labels, true_labels, label_names)
    print("\n  Vocabulario desambiguado (MFCC):")
    for cid, info in sorted(vocab.items()):
        print(f"    C{cid} → '{info['dominant_label']}'  "
              f"pureza={info['purity']:.2f}  N={info['size']}")

    vocab_rows = [{"cluster": cid, **info} for cid, info in vocab.items()]
    pd.DataFrame(vocab_rows).to_csv(TABLES_DIR / "vocab_mfcc.csv", index=False)

    # ── Figuras ───────────────────────────────────────────────
    print("\n[5/5] Generando figuras…")
    fig_tsne(X, pred_labels, true_labels, label_names, "Prueba 1 MFCC")
    fig_confusion_heatmap(pred_labels, true_labels, label_names, "Prueba 1 MFCC")
    fig_vocabulary_table(vocab, "Prueba 1 MFCC")

    # Guardar métricas para comparación final
    np.save(PROC_DATA_DIR / "metrics_mfcc.npy",
            np.array([metrics], dtype=object), allow_pickle=True)

    print("\n✓ Prueba 1 completada.\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prueba 1 — MFCC")
    parser.add_argument("--data_dir",   type=Path, default=DATA_DIR)
    parser.add_argument("--n_clusters", type=int,  default=N_CLUSTERS)
    args = parser.parse_args()
    main(args.data_dir, args.n_clusters)
