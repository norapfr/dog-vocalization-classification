"""
prueba3_hubert.py  -  Prueba 3B: HuBERT + 3 estrategias de mejora
==================================================================

Identica logica que prueba3_mfcc.py pero usando embeddings HuBERT (768 dims).

HIPOTESIS ADICIONAL
--------------------
En las pruebas 1 y 2 HuBERT mejoro el Silhouette pero empeoro NMI/ARI.
La hipotesis era que HuBERT estaba separando propiedades del sujeto o del
microfono en lugar de la etiqueta semantica. Al separar por familia y
balancear, reducimos esa presion: dentro de "Ladridos" todos los segmentos
son ladridos, y la unica variacion que puede explicar los clusters es el
tipo de ladrido (no "ladrido vs. chillido" ni "vocalizacion vs. fondo").

Si esta hipotesis es correcta, HuBERT deberia mejorar mas que MFCC
en las metricas externas cuando se trabaja por familia.

SALIDAS (en prueba3/results/)
------------------------------
  figures/p3_hubert_{familia}_*.png
  tables/p3_hubert_{familia}_metrics.csv
  tables/p3_hubert_{familia}_vocab.csv
  tables/p3_hubert_resumen.csv
  data/processed/X_hubert_p3_{familia}.npy
  reports/p3_hubert_report.txt
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "src"))
sys.path.insert(0, str(_HERE.parent))

from config_p3 import (
    DATA_DIR, PROC_P3, TABLES_P3, REPORTS_P3, FIGURES_P3,
    FAMILIAS_K, RANDOM_STATE, CLUSTERING_METHOD,
    HUBERT_MODEL, HUBERT_LAYER,
)
from utils_p3 import load_balanced_df, split_by_family, remap_labels
from dataset          import build_inventory
from features_hubert  import load_model, extract_matrix, search_k
from clustering       import cluster, evaluate, disambiguate

import visualization as viz
_orig_figures = viz.FIGURES_DIR
viz.FIGURES_DIR = FIGURES_P3


def run_family(
    familia:     str,
    df_family:   pd.DataFrame,
    label_names: list[str],
    n_clusters:  int,
    prefix:      str,
    model,
    fe,
    device:      str,
) -> dict:
    """
    Ejecuta el flujo completo HuBERT + clustering para UNA familia.

    Reutiliza el modelo HuBERT cargado una sola vez fuera del bucle
    para no tener que descargarlo y cargarlo de nuevo en cada familia.
    El modelo pesa ~360 MB; cargarlo una vez es mucho mas eficiente.
    """
    print(f"\n  --- Familia: {familia} | K={n_clusters} | "
          f"N={len(df_family)} | etiquetas={label_names} ---")

    true_labels = df_family["label_int_local"].values

    # ---- Extraccion HuBERT -------------------------------------------------
    # cache_path unico por familia para no mezclar embeddings
    cache = PROC_P3 / f"X_hubert_{prefix}.npy"
    X = extract_matrix(
        df_family,
        model=model, fe=fe, device=device,
        cache_path=cache,
        layer=HUBERT_LAYER,
    )
    print(f"    Matriz HuBERT: {X.shape}")

    # ---- Seleccion de K ----------------------------------------------------
    k_max   = min(n_clusters + 4, len(df_family) - 1, 12)
    k_range = list(range(2, k_max + 1))
    k_list, inertias, silhouettes = search_k(X, k_range)
    viz.fig_elbow(k_list, inertias, f"P3 HuBERT {familia}")
    viz.fig_silhouette_bars(k_list, silhouettes, f"P3 HuBERT {familia}")

    best_k = k_list[int(np.argmax(silhouettes))]
    print(f"    K optimo por Silhouette: {best_k}  (semantico: {n_clusters})")

    # ---- Clustering --------------------------------------------------------
    pred_labels, model_km, scaler = cluster(
        X, n_clusters=n_clusters, method=CLUSTERING_METHOD,
        random_state=RANDOM_STATE,
    )
    np.save(PROC_P3 / f"pred_hubert_{prefix}.npy", pred_labels)

    # ---- Evaluacion --------------------------------------------------------
    metrics = evaluate(X, pred_labels, true_labels, scaler)
    print(f"    Silhouette={metrics['silhouette']:.4f}  "
          f"NMI={metrics['nmi']:.4f}  "
          f"ARI={metrics['ari']:.4f}  "
          f"Pureza={metrics['purity']:.4f}")

    pd.DataFrame([metrics]).to_csv(
        TABLES_P3 / f"p3_hubert_{prefix}_metrics.csv", index=False
    )

    # ---- Vocabulario -------------------------------------------------------
    vocab = disambiguate(pred_labels, true_labels, label_names)
    print(f"\n    Vocabulario ({familia}):")
    for cid, info in sorted(vocab.items()):
        print(f"      C{cid} -> '{info['dominant_label']}'  "
              f"pureza={info['purity']:.2f}  N={info['size']}")

    vocab_rows = [{"cluster": cid, **info} for cid, info in vocab.items()]
    pd.DataFrame(vocab_rows).to_csv(
        TABLES_P3 / f"p3_hubert_{prefix}_vocab.csv", index=False
    )

    # ---- Figuras -----------------------------------------------------------
    viz.fig_tsne(X, pred_labels, true_labels, label_names, f"P3 HuBERT {familia}")
    viz.fig_confusion_heatmap(
        pred_labels, true_labels, label_names, f"P3 HuBERT {familia}"
    )
    viz.fig_vocabulary_table(vocab, f"P3 HuBERT {familia}")

    return metrics


def main():
    print("\n" + "=" * 60)
    print("  PRUEBA 3B - HuBERT + BALANCEO + CLUSTERING POR FAMILIA")
    print("=" * 60)

    # ---- Inventario y balanceo ---------------------------------------------
    print("\n[1/5] Cargando inventario y aplicando balanceo...")
    df_full     = build_inventory(DATA_DIR)
    df_balanced = load_balanced_df(df_full)
    print(f"  Total tras balanceo: {len(df_balanced)} muestras")

    # ---- Split por familia -------------------------------------------------
    print("\n[2/5] Dividiendo por familia...")
    family_dfs = split_by_family(df_balanced)

    # ---- Cargar HuBERT UNA SOLA VEZ ----------------------------------------
    # Por que fuera del bucle?
    # load_model() descarga/carga ~360 MB del modelo. Hacerlo dentro del
    # bucle de familias triplicaria el tiempo de carga sin ningun beneficio.
    # El modelo es stateless durante inferencia (eval mode + no_grad),
    # por lo que es seguro reutilizarlo para todas las familias.
    print("\n[3/5] Cargando HuBERT (una sola vez para todas las familias)...")
    model, fe, device = load_model()

    # ---- Clustering por familia --------------------------------------------
    print("\n[4/5] Clustering por familia...")
    all_metrics = {}

    for familia, df_fam in family_dfs.items():
        df_fam, label_names = remap_labels(df_fam)
        n_clusters = FAMILIAS_K[familia]
        prefix     = familia.lower()
        metrics    = run_family(
            familia, df_fam, label_names, n_clusters, prefix,
            model, fe, device,
        )
        all_metrics[familia] = metrics

    # ---- Resumen global ----------------------------------------------------
    print("\n[5/5] Resumen global Prueba 3B (HuBERT)...")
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
    resumen.to_csv(TABLES_P3 / "p3_hubert_resumen.csv", index=False)

    # ---- Reporte de texto --------------------------------------------------
    rpt = REPORTS_P3 / "p3_hubert_report.txt"
    with open(rpt, "w", encoding="utf-8") as f:
        f.write("PRUEBA 3B - HuBERT + BALANCEO + CLUSTERING POR FAMILIA\n")
        f.write("=" * 55 + "\n\n")
        f.write("Estrategias aplicadas:\n")
        f.write("  A) Exclusion de S, L-H, L-O\n")
        f.write("  B) Submuestreo: max 363 muestras por clase\n")
        f.write("  C) Clustering jerarquico por familia\n\n")
        f.write(resumen.to_string(index=False))
        f.write("\n\nComparacion con Prueba 2 (HuBERT global):\n")
        f.write("  P2 NMI=0.0312  ARI=0.0255  Pureza=0.4415\n")
        f.write("  P3 resultados por familia (ver tabla arriba)\n")
    print(f"\n  Reporte: {rpt}")
    print("\n  Prueba 3B completada.\n")

    viz.FIGURES_DIR = _orig_figures


if __name__ == "__main__":
    main()
