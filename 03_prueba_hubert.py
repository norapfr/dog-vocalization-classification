"""
03_prueba_hubert.py — Prueba 2: HuBERT + Clustering
====================================================
Igual que la Prueba 1 pero usando embeddings HuBERT (768 dims).

Uso:
    python 03_prueba_hubert.py --data_dir /ruta/vocab_animales [--n_clusters 7]
                               [--layer -1]

Salidas
-------
  data/processed/X_hubert.npy
  data/processed/pred_hubert.npy
  results/figures/elbow_prueba_2_hubert.png
  results/figures/silhouette_prueba_2_hubert.png
  results/figures/tsne_prueba_2_hubert.png
  results/figures/confusion_prueba_2_hubert.png
  results/figures/vocab_prueba_2_hubert.png
  results/tables/metrics_hubert.csv
  results/tables/vocab_hubert.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import (
    DATA_DIR, PROC_DATA_DIR, TABLES_DIR, N_CLUSTERS, LABEL_MAP,
    EXCLUDE_LABELS, HUBERT_LAYER,
)
from dataset import build_inventory
from features_hubert import load_model, extract_matrix, search_k
from clustering import cluster, evaluate, disambiguate
from visualization import (
    fig_elbow, fig_silhouette_bars,
    fig_tsne, fig_confusion_heatmap, fig_vocabulary_table,
)


def main(data_dir: Path, n_clusters: int = N_CLUSTERS, layer: int = HUBERT_LAYER) -> dict:

    print("\n" + "═" * 60)
    print("  PRUEBA 2 — HuBERT")
    print("═" * 60)

    # ── Inventario ────────────────────────────────────────────
    df = build_inventory(data_dir)
    df = df[~df["label"].isin(EXCLUDE_LABELS)].reset_index(drop=True)
    label_names = [k for k, v in sorted(LABEL_MAP.items(), key=lambda x: x[1])
                   if k not in EXCLUDE_LABELS]

    # Cargar etiquetas reales (puede venir del paso anterior)
    true_labels_path = PROC_DATA_DIR / "true_labels.npy"
    if true_labels_path.exists():
        true_labels = np.load(true_labels_path)
    else:
        true_labels = df["label_int"].values
        np.save(true_labels_path, true_labels)

    # ── Cargar modelo HuBERT ──────────────────────────────────
    print("\n[1/5] Cargando modelo HuBERT…")
    model, fe, device = load_model()

    # ── Extracción HuBERT ─────────────────────────────────────
    print("\n[2/5] Extrayendo embeddings HuBERT…")
    X = extract_matrix(
        df, model=model, fe=fe, device=device,
        cache_path=PROC_DATA_DIR / "X_hubert.npy",
        layer=layer,
    )
    print(f"  Matriz HuBERT: {X.shape}")

    # ── Selección de K ────────────────────────────────────────
    print("\n[3/5] Buscando K óptimo…")
    k_range = list(range(2, 16))
    k_list, inertias, silhouettes = search_k(X, k_range)

    fig_elbow(k_list, inertias, "Prueba 2 HuBERT")
    fig_silhouette_bars(k_list, silhouettes, "Prueba 2 HuBERT")

    best_k = k_list[int(np.argmax(silhouettes))]
    print(f"  K óptimo por Silhouette: {best_k}  (configurado: {n_clusters})")

    # ── Clustering ────────────────────────────────────────────
    print(f"\n[4/5] Clustering K-Means K={n_clusters}…")
    pred_labels, model_km, scaler = cluster(X, n_clusters=n_clusters)
    np.save(PROC_DATA_DIR / "pred_hubert.npy", pred_labels)

    # ── Evaluación ────────────────────────────────────────────
    metrics = evaluate(X, pred_labels, true_labels, scaler)

    print(f"\n  Silhouette : {metrics['silhouette']:.4f}")
    print(f"  NMI        : {metrics['nmi']:.4f}")
    print(f"  ARI        : {metrics['ari']:.4f}")
    print(f"  Pureza     : {metrics['purity']:.4f}")

    pd.DataFrame([metrics]).to_csv(TABLES_DIR / "metrics_hubert.csv", index=False)

    # ── Vocabulario ───────────────────────────────────────────
    vocab = disambiguate(pred_labels, true_labels, label_names)
    print("\n  Vocabulario desambiguado (HuBERT):")
    for cid, info in sorted(vocab.items()):
        print(f"    C{cid} → '{info['dominant_label']}'  "
              f"pureza={info['purity']:.2f}  N={info['size']}")

    vocab_rows = [{"cluster": cid, **info} for cid, info in vocab.items()]
    pd.DataFrame(vocab_rows).to_csv(TABLES_DIR / "vocab_hubert.csv", index=False)

    # ── Figuras ───────────────────────────────────────────────
    print("\n[5/5] Generando figuras…")
    fig_tsne(X, pred_labels, true_labels, label_names, "Prueba 2 HuBERT")
    fig_confusion_heatmap(pred_labels, true_labels, label_names, "Prueba 2 HuBERT")
    fig_vocabulary_table(vocab, "Prueba 2 HuBERT")

    np.save(PROC_DATA_DIR / "metrics_hubert.npy",
            np.array([metrics], dtype=object), allow_pickle=True)

    print("\n✓ Prueba 2 completada.\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prueba 2 — HuBERT")
    parser.add_argument("--data_dir",   type=Path, default=DATA_DIR)
    parser.add_argument("--n_clusters", type=int,  default=N_CLUSTERS)
    parser.add_argument("--layer",      type=int,  default=HUBERT_LAYER,
                        help="Capa HuBERT a extraer (-1=última, 0=primera)")
    args = parser.parse_args()
    main(args.data_dir, args.n_clusters, args.layer)
