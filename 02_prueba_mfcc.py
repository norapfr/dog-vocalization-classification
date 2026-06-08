"""
02_prueba_mfcc.py  —  Prueba 1: MFCC + Clustering
==================================================

OBJETIVO DE ESTA PRUEBA
-------------------------
Responder la pregunta: ¿Puede una representación clásica basada en MFCCs
(124 dimensiones, diseñada a mano) agrupar automáticamente vocalizaciones
caninas en clusters semánticamente coherentes?

FLUJO COMPLETO
--------------
  Corpus (WAV) → Extracción MFCC (124 dims)
              → Búsqueda de K óptimo (curva del codo + Silhouette)
              → K-Means con K=7 (clases activas del corpus)
              → Evaluación (Silhouette, NMI, ARI, Pureza)
              → Desambiguación (¿qué etiqueta captura cada cluster?)
              → Figuras + CSVs + métricas guardadas para comparación final

USO
----
    python 02_prueba_mfcc.py
    python 02_prueba_mfcc.py --data_dir /ruta/vocab_animales --n_clusters 7

SALIDAS
-------
  data/processed/X_mfcc.npy          ← matriz de features (caché)
  data/processed/true_labels.npy     ← etiquetas reales codificadas como int
  data/processed/pred_mfcc.npy       ← etiquetas predichas por K-Means
  data/processed/metrics_mfcc.npy    ← dict de métricas para comparación
  results/figures/elbow_mfcc.png
  results/figures/silhouette_mfcc.png
  results/figures/tsne_prueba_1_mfcc.png
  results/figures/confusion_prueba_1_mfcc.png
  results/figures/vocab_prueba_1_mfcc.png
  results/tables/metrics_mfcc.csv
  results/tables/vocab_mfcc.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import (
    DATA_DIR, PROC_DATA_DIR, TABLES_DIR, N_CLUSTERS, LABEL_MAP, EXCLUDE_LABELS
)
from dataset       import build_inventory
from features_mfcc import extract_matrix, search_k
from clustering    import cluster, evaluate, disambiguate
from visualization import (
    fig_elbow, fig_silhouette_bars,
    fig_tsne, fig_confusion_heatmap, fig_vocabulary_table,
)


def main(data_dir: Path, n_clusters: int = N_CLUSTERS) -> dict:

    print("\n" + "-" * 60)
    print("  PRUEBA 1 — MFCCs")
    print("-" * 60)

    # ── [0] Inventario ────────────────────────────────────────────────────────
    # build_inventory escanea toda la carpeta del corpus y devuelve un DataFrame
    # con una fila por archivo de audio (path, dog_name, label, label_int, etc.)
    df = build_inventory(data_dir)

    # Excluir "S" (sonidos de fondo): no son vocalizaciones caninas y
    # dominarían el corpus (48% de muestras). Ver config.py para justificación.
    df = df[~df["label"].isin(EXCLUDE_LABELS)].reset_index(drop=True)

    # Construimos la lista de nombres de etiquetas en orden de su entero,
    # excluyendo también las etiquetas excluidas.
    # Esto asegura que label_names[i] corresponda exactamente al entero i.
    label_names = [
        k for k, v in sorted(LABEL_MAP.items(), key=lambda x: x[1])
        if k not in EXCLUDE_LABELS
    ]

    # Guardar etiquetas reales como array numpy (se reutilizan en prueba 2)
    true_labels = df["label_int"].values
    np.save(PROC_DATA_DIR / "true_labels.npy", true_labels)

    # ── [1] Extracción MFCC ───────────────────────────────────────────────────
    # extract_matrix procesa todos los archivos WAV y devuelve X de shape (N, 124).
    # Si ya existe el caché (X_mfcc.npy), lo carga directamente → ahorra ~5 min.
    print("\n[1/5] Extrayendo características MFCC…")
    X = extract_matrix(df, cache_path=PROC_DATA_DIR / "X_mfcc.npy")
    print(f"  Matriz MFCC: {X.shape}")   # debería ser (N_archivos, 124)

    # ── [2] Selección de K óptimo ────────────────────────────────────────────
    # Aunque sabemos que hay 7 clases activas, es buena práctica explorar
    # la estructura intrínseca de los datos calculando Silhouette para K=2..15.
    # Esto permite detectar si los datos tienen subclusters naturales distintos
    # a las categorías semánticas del protocolo.
    print("\n[2/5] Buscando K óptimo…")
    k_range = list(range(2, 16))
    k_list, inertias, silhouettes = search_k(X, k_range)

    # Generar las figuras de selección de K
    fig_elbow(k_list, inertias, "Prueba 1 MFCC")            # curva del codo
    fig_silhouette_bars(k_list, silhouettes, "Prueba 1 MFCC")  # barras Silhouette

    # K óptimo según Silhouette (puede diferir de n_clusters=7)
    best_k = k_list[int(np.argmax(silhouettes))]
    print(f"  K óptimo por Silhouette: {best_k}  (configurado: {n_clusters})")
    # Si best_k ≠ n_clusters, es un hallazgo interesante: los datos tienen
    # una estructura que difiere de las categorías del protocolo.

    # ── [3] Clustering K-Means ────────────────────────────────────────────────
    # Usamos n_clusters (por defecto 7) para comparabilidad directa entre
    # las dos pruebas y para que la tabla de vocabulario tenga sentido semántico.
    print(f"\n[3/5] Clustering K-Means K={n_clusters}…")
    pred_labels, model, scaler = cluster(X, n_clusters=n_clusters)
    np.save(PROC_DATA_DIR / "pred_mfcc.npy", pred_labels)
    # Guardamos pred_labels para poder reconstruir el vocabulario más tarde
    # o hacer análisis adicionales sin tener que re-ejecutar el clustering.

    # ── [4] Evaluación ────────────────────────────────────────────────────────
    print("\n[4/5] Evaluando…")
    metrics = evaluate(X, pred_labels, true_labels, scaler)

    print(f"\n  Silhouette : {metrics['silhouette']:.4f}")
    print(f"  NMI        : {metrics['nmi']:.4f}")
    print(f"  ARI        : {metrics['ari']:.4f}")
    print(f"  Pureza     : {metrics['purity']:.4f}")

    pd.DataFrame([metrics]).to_csv(TABLES_DIR / "metrics_mfcc.csv", index=False)

    # ── Construcción del vocabulario ──────────────────────────────────────────
    # Para cada cluster, determinamos qué etiqueta semántica real es dominante.
    # Este es el paso de "desambiguación" del paper de referencia:
    # el clustering descubre agrupaciones sin saber qué son;
    # después miramos las etiquetas reales para darles nombre.
    vocab = disambiguate(pred_labels, true_labels, label_names)
    print("\n  Vocabulario desambiguado (MFCC):")
    for cid, info in sorted(vocab.items()):
        print(f"    C{cid} - '{info['dominant_label']}'  "
              f"pureza={info['purity']:.2f}  N={info['size']}")

    vocab_rows = [{"cluster": cid, **info} for cid, info in vocab.items()]
    pd.DataFrame(vocab_rows).to_csv(TABLES_DIR / "vocab_mfcc.csv", index=False)

    # ── [5] Figuras ───────────────────────────────────────────────────────────
    print("\n[5/5] Generando figuras…")

    # t-SNE: proyección 2D de los embeddings para visualización
    # t-SNE (t-distributed Stochastic Neighbor Embedding) reduce dimensionalidad
    # preservando relaciones de vecindad local.
    # Coloreamos por pred_labels Y por true_labels para ver cuánto coinciden.
    fig_tsne(X, pred_labels, true_labels, label_names, "Prueba 1 MFCC")

    # Heatmap de confusión cluster vs etiqueta real:
    # filas = clusters predichos, columnas = etiquetas reales,
    # celdas = número de muestras. Si los clusters son puros, la matriz
    # debería tener solo un valor alto por fila.
    fig_confusion_heatmap(pred_labels, true_labels, label_names, "Prueba 1 MFCC")

    # Tabla de vocabulario: resumen visual de dominant_label + pureza + tamaño
    fig_vocabulary_table(vocab, "Prueba 1 MFCC")

    # Guardar métricas en formato numpy para que 04_comparacion.py las lea
    # np.save con allow_pickle=True permite guardar diccionarios Python
    np.save(PROC_DATA_DIR / "metrics_mfcc.npy",
            np.array([metrics], dtype=object), allow_pickle=True)

    print("\n  Prueba 1 completada.\n")
    return metrics   # retornamos el dict para que main() pueda encadenarse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prueba 1 — MFCC + Clustering")
    parser.add_argument(
        "--data_dir",   type=Path, default=DATA_DIR,
        help="Ruta al corpus vocab_animales",
    )
    parser.add_argument(
        "--n_clusters", type=int, default=N_CLUSTERS,
        help="Número de clusters K-Means (default: 7)",
    )
    args = parser.parse_args()
    main(args.data_dir, args.n_clusters)