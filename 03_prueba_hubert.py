"""
03_prueba_hubert.py  —  Prueba 2: HuBERT + Clustering
======================================================

OBJETIVO DE ESTA PRUEBA
-------------------------
Responder la misma pregunta que la Prueba 1, pero con una representación
aprendida automáticamente (auto-supervisada) en lugar de diseñada a mano:
¿Pueden los embeddings HuBERT (768 dims) agrupar vocalizaciones caninas
en clusters semánticamente más coherentes que los MFCCs?

DIFERENCIA CLAVE CON LA PRUEBA 1
----------------------------------
  Prueba 1 — MFCCs:
    - Features diseñadas a mano (ingeniería clásica de señal)
    - 124 dimensiones
    - Captura: envolvente espectral + dinámica temporal
    - Limitación: no captura contexto ni patrones a largo plazo

  Prueba 2 — HuBERT:
    - Features aprendidas por un transformer con 95M parámetros
    - 768 dimensiones
    - Captura: patrones acústicos profundos + dependencias contextuales
    - Preentrenado en voz humana (LibriSpeech 960h), pero transfiere
      bien a vocalizaciones animales (Hagiwara 2023, Li et al. 2024)

FLUJO (idéntico al de la Prueba 1 salvo el paso de extracción)
--------------
  Corpus (WAV) → Carga HuBERT (Hugging Face Hub)
              → Extracción embeddings (768 dims/segmento)
              → Búsqueda K óptimo
              → K-Means K=7
              → Evaluación (Silhouette, NMI, ARI, Pureza)
              → Desambiguación + Vocabulario
              → Figuras + CSVs + métricas para comparación final

USO
----
    python 03_prueba_hubert.py
    python 03_prueba_hubert.py --data_dir /ruta/vocab_animales
    python 03_prueba_hubert.py --layer 6   (capa intermedia, más acústica)

SALIDAS
-------
  data/processed/X_hubert.npy
  data/processed/pred_hubert.npy
  data/processed/metrics_hubert.npy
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
from dataset          import build_inventory
from features_hubert  import load_model, extract_matrix, search_k
from clustering       import cluster, evaluate, disambiguate
from visualization    import (
    fig_elbow, fig_silhouette_bars,
    fig_tsne, fig_confusion_heatmap, fig_vocabulary_table,
)


def main(
    data_dir:   Path,
    n_clusters: int = N_CLUSTERS,
    layer:      int = HUBERT_LAYER,
) -> dict:

    print("\n" + "═" * 60)
    print("  PRUEBA 2 — HuBERT")
    print("═" * 60)

    # ── [0] Inventario ────────────────────────────────────────────────────────
    # Mismo inventario que la Prueba 1: mismos archivos, mismo orden.
    # Es fundamental que el orden sea idéntico porque true_labels se
    # guarda en disco y se reutiliza aquí; si el orden cambiara, las
    # etiquetas no correspondería a los embeddings.
    df = build_inventory(data_dir)
    df = df[~df["label"].isin(EXCLUDE_LABELS)].reset_index(drop=True)

    label_names = [
        k for k, v in sorted(LABEL_MAP.items(), key=lambda x: x[1])
        if k not in EXCLUDE_LABELS
    ]

    # Cargar etiquetas reales desde disco si ya las generó la Prueba 1.
    # Si no existen (se ejecuta esta prueba en solitario), se recalculan.
    true_labels_path = PROC_DATA_DIR / "true_labels.npy"
    if true_labels_path.exists():
        true_labels = np.load(true_labels_path)
        # np.load carga un array numpy desde un archivo .npy en microsegundos
    else:
        true_labels = df["label_int"].values
        np.save(true_labels_path, true_labels)

    # ── [1] Carga del modelo HuBERT ───────────────────────────────────────────
    # load_model() descarga el modelo de Hugging Face Hub la primera vez
    # (~360 MB para hubert-base-ls960) y lo almacena en caché local.
    # Después, la carga es instantánea desde disco.
    # El modelo se pone en modo .eval() para desactivar Dropout.
    print("\n[1/5] Cargando modelo HuBERT…")
    model, fe, device = load_model()
    # model  : HubertModel (los pesos del transformer, 95M parámetros)
    # fe     : Wav2Vec2FeatureExtractor (preprocesador de audio)
    # device : "cuda" o "cpu"

    # ── [2] Extracción de embeddings HuBERT ───────────────────────────────────
    # Para cada archivo: carga audio → preprocesa → pasada forward por HuBERT
    # → seleccionar capa → mean pooling temporal → vector (768,)
    #
    # Sin GPU esto puede tardar 1-3 horas para 10000 archivos.
    # Con caché (X_hubert.npy), la segunda ejecución es instantánea.
    print("\n[2/5] Extrayendo embeddings HuBERT…")
    X = extract_matrix(
        df,
        model=model,
        fe=fe,
        device=device,
        cache_path=PROC_DATA_DIR / "X_hubert.npy",
        layer=layer,
        # layer=-1 (default): última capa → representación más semántica/abstracta
        # layer=0: primera capa → representación más acústica/espectral
        # Usar layer=-1 es consistente con Li et al. (2024)
    )
    print(f"  Matriz HuBERT: {X.shape}")   # debería ser (N_archivos, 768)

    # ── [3] Selección de K óptimo ────────────────────────────────────────────
    # Mismo proceso que Prueba 1. Comparar el K óptimo de HuBERT con el de
    # MFCC puede revelar si los embeddings profundos capturan una estructura
    # más alineada con las 7 categorías semánticas.
    #
    # Nota técnica: en espacios de alta dimensión (768 dims) el Silhouette
    # score tiende a ser más bajo que en baja dimensión (124 dims de MFCC),
    # debido a la "maldición de la dimensionalidad" (las distancias euclidianas
    # se homogenizan en alta dimensión). Esto no significa que HuBERT sea peor:
    # las métricas externas (NMI, ARI) son más reveladoras en este caso.
    print("\n[3/5] Buscando K óptimo…")
    k_range = list(range(2, 16))
    k_list, inertias, silhouettes = search_k(X, k_range)

    fig_elbow(k_list, inertias, "Prueba 2 HuBERT")
    fig_silhouette_bars(k_list, silhouettes, "Prueba 2 HuBERT")

    best_k = k_list[int(np.argmax(silhouettes))]
    print(f"  K óptimo por Silhouette: {best_k}  (configurado: {n_clusters})")

    # ── [4] Clustering K-Means ────────────────────────────────────────────────
    # Mismo algoritmo que Prueba 1 para que la comparación sea justa:
    # la única variable que cambia entre pruebas es la representación de entrada.
    # Esto es diseño experimental controlado: una variable a la vez.
    print(f"\n[4/5] Clustering K-Means K={n_clusters}…")
    pred_labels, model_km, scaler = cluster(X, n_clusters=n_clusters)
    # Nota: renombramos a model_km para no pisar la variable model (HuBERT)
    np.save(PROC_DATA_DIR / "pred_hubert.npy", pred_labels)

    # ── Evaluación ────────────────────────────────────────────────────────────
    # evaluate() calcula las 4 métricas comparando pred_labels con true_labels.
    # scaler es el StandardScaler ajustado dentro de cluster(); lo pasamos
    # para transformar X con los mismos parámetros (misma μ y σ) que usó
    # K-Means, evitando data leakage.
    metrics = evaluate(X, pred_labels, true_labels, scaler)

    print(f"\n  Silhouette : {metrics['silhouette']:.4f}")
    print(f"  NMI        : {metrics['nmi']:.4f}")
    print(f"  ARI        : {metrics['ari']:.4f}")
    print(f"  Pureza     : {metrics['purity']:.4f}")

    pd.DataFrame([metrics]).to_csv(TABLES_DIR / "metrics_hubert.csv", index=False)

    # ── Vocabulario ───────────────────────────────────────────────────────────
    # Desambiguación: etiqueta cada cluster con la clase real dominante.
    # Permite construir el "vocabulario" descubierto por HuBERT:
    # ¿consigue HuBERT separar ladridos de gruñidos de chillidos?
    vocab = disambiguate(pred_labels, true_labels, label_names)
    print("\n  Vocabulario desambiguado (HuBERT):")
    for cid, info in sorted(vocab.items()):
        print(f"    C{cid} → '{info['dominant_label']}'  "
              f"pureza={info['purity']:.2f}  N={info['size']}")

    vocab_rows = [{"cluster": cid, **info} for cid, info in vocab.items()]
    pd.DataFrame(vocab_rows).to_csv(TABLES_DIR / "vocab_hubert.csv", index=False)

    # ── [5] Figuras ───────────────────────────────────────────────────────────
    # Mismas figuras que Prueba 1 para comparación visual directa:
    # - t-SNE: ¿están los embeddings HuBERT más separados por clase?
    # - Heatmap: ¿son los clusters más puros (diagonal más marcada)?
    # - Tabla vocabulario: ¿captura HuBERT más tipos distintos de vocalización?
    print("\n[5/5] Generando figuras…")
    fig_tsne(X, pred_labels, true_labels, label_names, "Prueba 2 HuBERT")
    fig_confusion_heatmap(pred_labels, true_labels, label_names, "Prueba 2 HuBERT")
    fig_vocabulary_table(vocab, "Prueba 2 HuBERT")

    # Guardar métricas para que 04_comparacion.py las combine con las de MFCC
    np.save(PROC_DATA_DIR / "metrics_hubert.npy",
            np.array([metrics], dtype=object), allow_pickle=True)

    print("\n✓ Prueba 2 completada.\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prueba 2 — HuBERT + Clustering")
    parser.add_argument(
        "--data_dir",   type=Path, default=DATA_DIR,
        help="Ruta al corpus vocab_animales",
    )
    parser.add_argument(
        "--n_clusters", type=int, default=N_CLUSTERS,
        help="Número de clusters K-Means (default: 7)",
    )
    parser.add_argument(
        "--layer", type=int, default=HUBERT_LAYER,
        help=(
            "Capa HuBERT a extraer. "
            "-1 = última capa (semántica, recomendado). "
            " 0 = primera capa (acústica). "
            "Rango válido: [0, 12] o -1."
        ),
    )
    args = parser.parse_args()
    main(args.data_dir, args.n_clusters, args.layer)