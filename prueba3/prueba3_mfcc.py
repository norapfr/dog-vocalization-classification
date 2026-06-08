"""
prueba3_mfcc.py  -  Prueba 3A: MFCC + 3 estrategias de mejora
==============================================================

ESTRATEGIAS APLICADAS (respecto a Prueba 1)
--------------------------------------------
  A) Exclusion de 'S' y clases con N < 30 (L-H, L-O)
  B) Submuestreo: max 363 muestras por clase (mediana del corpus)
  C) Clustering jerarquico por familia:
       - Ladridos  (7 etiquetas activas) -> K=7
       - Chillidos (2 etiquetas activas) -> K=2
       - Grunidos  (2 etiquetas activas) -> K=2

HIPOTESIS QUE SE PRUEBA
------------------------
Si el bajo NMI/ARI de la Prueba 1 se debe al desbalance y a que ladridos
dominan toda la geometria del espacio, entonces al balancear y separar
por familia deberemos ver mejoras claras en NMI, ARI y Pureza.

SALIDAS (en prueba3/results/)
------------------------------
  figures/p3_mfcc_{familia}_elbow.png
  figures/p3_mfcc_{familia}_silhouette.png
  figures/p3_mfcc_{familia}_tsne.png
  figures/p3_mfcc_{familia}_confusion.png
  figures/p3_mfcc_{familia}_vocab.png
  tables/p3_mfcc_{familia}_metrics.csv
  tables/p3_mfcc_{familia}_vocab.csv
  tables/p3_mfcc_resumen.csv
  data/processed/X_mfcc_p3_{familia}.npy
  reports/p3_mfcc_report.txt
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Asegurar que Python encuentra los modulos del proyecto base (src/)
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))                # prueba3/
sys.path.insert(0, str(_HERE.parent / "src")) # src/
sys.path.insert(0, str(_HERE.parent))         # raiz del proyecto

from config_p3 import (
    DATA_DIR, PROC_P3, TABLES_P3, REPORTS_P3, FIGURES_P3,
    FAMILIAS_K, RANDOM_STATE, CLUSTERING_METHOD,
)
from utils_p3 import load_balanced_df, split_by_family, remap_labels
from dataset       import build_inventory
from features_mfcc import extract_matrix, search_k
from clustering    import cluster, evaluate, disambiguate

# Reutilizamos las funciones de visualizacion del proyecto base
# pero guardamos en FIGURES_P3 (carpeta de la prueba 3)
import visualization as viz
_orig_figures = viz.FIGURES_DIR
viz.FIGURES_DIR = FIGURES_P3   # redirigir salida de figuras a prueba3/results/figures


def run_family(
    familia:     str,
    df_family:   pd.DataFrame,
    label_names: list[str],
    n_clusters:  int,
    prefix:      str,
) -> dict:
    """
    Ejecuta el flujo completo de MFCC + clustering para UNA familia.

    Parametros
    ----------
    familia     : nombre de la familia ("Ladridos", "Chillidos", "Grunidos")
    df_family   : DataFrame filtrado para esta familia (ya balanceado)
    label_names : lista de etiquetas activas en esta familia
    n_clusters  : K para K-Means (= num etiquetas activas)
    prefix      : prefijo para nombres de archivos ("p3_mfcc_ladridos")

    Devuelve: dict de metricas {silhouette, nmi, ari, purity}
    """
    print(f"\n  --- Familia: {familia} | K={n_clusters} | "
          f"N={len(df_family)} | etiquetas={label_names} ---")

    true_labels = df_family["label_int_local"].values

    # ---- Extraccion MFCC ---------------------------------------------------
    # Reutilizamos extract_matrix del proyecto base.
    # cache_path unico por familia para no mezclar matrices.
    cache = PROC_P3 / f"X_mfcc_{prefix}.npy"
    X = extract_matrix(df_family, cache_path=cache)
    print(f"    Matriz MFCC: {X.shape}")

    # ---- Seleccion de K ----------------------------------------------------
    # Buscamos en rango 2..min(n_clusters+3, len(df_family)-1)
    # para confirmar que el K semantico es razonable.
    k_max   = min(n_clusters + 4, len(df_family) - 1, 12)
    k_range = list(range(2, k_max + 1))
    k_list, inertias, silhouettes = search_k(X, k_range)
    viz.fig_elbow(k_list, inertias, f"P3 MFCC {familia}")
    viz.fig_silhouette_bars(k_list, silhouettes, f"P3 MFCC {familia}")

    best_k = k_list[int(np.argmax(silhouettes))]
    print(f"    K optimo por Silhouette: {best_k}  (semantico: {n_clusters})")

    # ---- Clustering --------------------------------------------------------
    pred_labels, model_km, scaler = cluster(
        X, n_clusters=n_clusters, method=CLUSTERING_METHOD,
        random_state=RANDOM_STATE,
    )
    np.save(PROC_P3 / f"pred_mfcc_{prefix}.npy", pred_labels)

    # ---- Evaluacion --------------------------------------------------------
    metrics = evaluate(X, pred_labels, true_labels, scaler)
    print(f"    Silhouette={metrics['silhouette']:.4f}  "
          f"NMI={metrics['nmi']:.4f}  "
          f"ARI={metrics['ari']:.4f}  "
          f"Pureza={metrics['purity']:.4f}")

    pd.DataFrame([metrics]).to_csv(
        TABLES_P3 / f"p3_mfcc_{prefix}_metrics.csv", index=False
    )

    # ---- Vocabulario -------------------------------------------------------
    vocab = disambiguate(pred_labels, true_labels, label_names)
    print(f"\n    Vocabulario ({familia}):")
    for cid, info in sorted(vocab.items()):
        print(f"      C{cid} -> '{info['dominant_label']}'  "
              f"pureza={info['purity']:.2f}  N={info['size']}")

    vocab_rows = [{"cluster": cid, **info} for cid, info in vocab.items()]
    pd.DataFrame(vocab_rows).to_csv(
        TABLES_P3 / f"p3_mfcc_{prefix}_vocab.csv", index=False
    )

    # ---- Figuras -----------------------------------------------------------
    viz.fig_tsne(X, pred_labels, true_labels, label_names, f"P3 MFCC {familia}")
    viz.fig_confusion_heatmap(
        pred_labels, true_labels, label_names, f"P3 MFCC {familia}"
    )
    viz.fig_vocabulary_table(vocab, f"P3 MFCC {familia}")

    return metrics


def main():
    print("\n" + "=" * 60)
    print("  PRUEBA 3A - MFCC + BALANCEO + CLUSTERING POR FAMILIA")
    print("=" * 60)

    # ---- Inventario completo -----------------------------------------------
    print("\n[1/4] Cargando inventario y aplicando balanceo...")
    df_full     = build_inventory(DATA_DIR)
    df_balanced = load_balanced_df(df_full)

    print(f"\n  Distribucion tras balanceo y exclusion:")
    dist = df_balanced.groupby("label").size().sort_values(ascending=False)
    for lbl, n in dist.items():
        print(f"    {lbl:<8} {n:>4}")
    print(f"  Total: {len(df_balanced)} muestras  "
          f"({df_balanced['label'].nunique()} etiquetas activas)")

    # ---- Split por familia -------------------------------------------------
    print("\n[2/4] Dividiendo por familia...")
    family_dfs = split_by_family(df_balanced)

    # ---- Clustering por familia --------------------------------------------
    print("\n[3/4] Clustering por familia...")
    all_metrics = {}

    for familia, df_fam in family_dfs.items():
        df_fam, label_names = remap_labels(df_fam)
        n_clusters = FAMILIAS_K[familia]
        prefix     = familia.lower()
        metrics    = run_family(
            familia, df_fam, label_names, n_clusters, prefix
        )
        all_metrics[familia] = metrics

    # ---- Resumen global ----------------------------------------------------
    print("\n[4/4] Resumen global Prueba 3A (MFCC)...")
    rows = []
    for familia, m in all_metrics.items():
        rows.append({
            "Familia":    familia,
            "K":          FAMILIAS_K[familia],
            "N":          len(family_dfs[familia]),
            "Silhouette": round(m["silhouette"], 4),
            "NMI":        round(m["nmi"],        4),
            "ARI":        round(m["ari"],         4),
            "Pureza":     round(m["purity"],      4),
        })
    resumen = pd.DataFrame(rows)
    print(resumen.to_string(index=False))
    resumen.to_csv(TABLES_P3 / "p3_mfcc_resumen.csv", index=False)

    # ---- Reporte de texto --------------------------------------------------
    rpt = REPORTS_P3 / "p3_mfcc_report.txt"
    with open(rpt, "w", encoding="utf-8") as f:
        f.write("PRUEBA 3A - MFCC + BALANCEO + CLUSTERING POR FAMILIA\n")
        f.write("=" * 55 + "\n\n")
        f.write("Estrategias aplicadas:\n")
        f.write("  A) Exclusion de S, L-H, L-O\n")
        f.write("  B) Submuestreo: max 363 muestras por clase\n")
        f.write("  C) Clustering jerarquico por familia\n\n")
        f.write(resumen.to_string(index=False))
        f.write("\n\nComparacion con Prueba 1 (MFCC global):\n")
        f.write("  P1 NMI=0.0864  ARI=0.0599  Pureza=0.4584\n")
        f.write("  P3 resultados por familia (ver tabla arriba)\n")
    print(f"\n  Reporte: {rpt}")
    print("\n  Prueba 3A completada.\n")

    # Restaurar FIGURES_DIR original por si se encadena con otros scripts
    viz.FIGURES_DIR = _orig_figures


if __name__ == "__main__":
    main()
