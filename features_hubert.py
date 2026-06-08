"""
features_hubert.py  —  Extracción de embeddings HuBERT  (Prueba 2)
====================================================================

¿QUÉ ES HUBERT Y POR QUÉ SE USA?
----------------------------------
HuBERT (Hidden-Unit BERT) es un modelo de aprendizaje auto-supervisado para
audio desarrollado por Facebook AI Research (Hsu et al., 2021).

Idea central:
  - Inspirado en BERT (lenguaje): aprende a predecir tokens enmascarados.
  - HuBERT enmasca fragmentos de la señal de audio y aprende a predecir
    pseudo-etiquetas discretas (unidades acústicas ocultas) para esos frames.
  - Estas pseudo-etiquetas se obtienen con K-Means sobre features acústicas
    en iteraciones sucesivas de preentrenamiento.

¿Por qué es útil aquí?
  - Los MFCCs son features diseñadas a mano (ingeniería de features clásica).
  - HuBERT aprende features directamente de los datos sin etiquetas humanas
    (auto-supervisado), capturando patrones acústicos y contextuales más ricos.
  - El paper de Li et al. (2024) que inspira este trabajo demuestra que HuBERT
    puede identificar unidades fonéticas en vocalizaciones caninas con ~72%
    de acuerdo inter-evaluador, usando exactamente el mismo modelo.
  - Hagiwara (2023) demuestra que HuBERT transfiere bien a animales (AVES model).

DIMENSIÓN DEL EMBEDDING: 768 (modelo base)
  Cada archivo de audio produce un único vector de 768 floats que captura
  una representación semántica profunda de la vocalización.

  ¿Cómo se obtienen 768 dims a partir de una señal temporal?
  1. El FeatureExtractor preprocesa el audio (normaliza, convierte a tensor).
  2. Las primeras capas CNN del modelo extraen features de bajo nivel frame a frame.
  3. 12 capas Transformer codifican contexto: cada frame "ve" todos los demás.
  4. La capa seleccionada (layer=-1, última) produce una matriz (T, 768)
     donde T es el número de frames del audio.
  5. Promediamos en la dimensión temporal → vector (768,).
     Este promedio es el "embedding del segmento".
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import HubertModel, Wav2Vec2FeatureExtractor
# transformers: biblioteca de Hugging Face para modelos preentrenados.
# HubertModel: el modelo transformer propiamente dicho.
# Wav2Vec2FeatureExtractor: preprocesador de audio compatible con HuBERT.
# (HuBERT reutiliza el mismo preprocesador que Wav2Vec2)

try:
    from config import (SAMPLE_RATE, MAX_DURATION, HUBERT_MODEL,
                        HUBERT_LAYER, PROC_DATA_DIR)
    from features_mfcc import load_and_pad
except ImportError:
    from src.config import (SAMPLE_RATE, MAX_DURATION, HUBERT_MODEL,
                            HUBERT_LAYER, PROC_DATA_DIR)
    from src.features_mfcc import load_and_pad
# Reutilizamos load_and_pad de features_mfcc.py: mismo preprocesado
# (mono, 16kHz, 5s, normalización de pico). Consistencia entre experimentos.


# ─────────────────────────────────────────────────────────────────────────────
# CARGA DEL MODELO PREENTRENADO
# ─────────────────────────────────────────────────────────────────────────────

def load_model(
    model_name: str = HUBERT_MODEL,
) -> tuple[HubertModel, Wav2Vec2FeatureExtractor, str]:
    """
    Descarga (primera vez) o carga desde caché local el modelo HuBERT.

    Hugging Face descarga automáticamente el modelo de su hub la primera vez
    y lo almacena en ~/.cache/huggingface. Las ejecuciones siguientes usan
    la caché local → no requiere conexión a internet.

    GPU vs. CPU:
        torch.cuda.is_available() detecta si hay una GPU NVIDIA disponible.
        - GPU: la extracción es ~10-50x más rápida (depende del modelo/hardware).
        - CPU: funciona igualmente, solo más lento.
        .to(device) mueve el modelo a GPU o CPU según corresponda.

    model.eval():
        Activa el modo evaluación del modelo:
        - Desactiva Dropout (que aleatoriamente apaga neuronas durante entrenamiento)
        - Desactiva BatchNorm en modo training
        Esto garantiza que el mismo audio siempre produzca el mismo embedding.

    Devuelve:
        model: el modelo HuBERT
        fe:    el FeatureExtractor (preprocesador de audio)
        device: "cuda" o "cpu" (string que se pasa a las funciones de extracción)
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Cargando {model_name} en {device}…")

    # from_pretrained descarga pesos del modelo + configuración desde HuggingFace Hub
    fe    = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    model = HubertModel.from_pretrained(model_name)
    model.eval().to(device)   # modo evaluación + mover a dispositivo

    return model, fe, device


# ─────────────────────────────────────────────────────────────────────────────
# EXTRACCIÓN DEL EMBEDDING DE UN SEGMENTO
# ─────────────────────────────────────────────────────────────────────────────

def extract_one(
    y: np.ndarray,
    model: HubertModel,
    fe: Wav2Vec2FeatureExtractor,
    device: str,
    layer: int = HUBERT_LAYER,
) -> np.ndarray:
    """
    Extrae el embedding de un único segmento de audio.

    Pasos:
    1. fe(y, ...): el FeatureExtractor convierte el array numpy en un tensor
       PyTorch normalizado que el modelo puede consumir. return_tensors="pt"
       indica que queremos tensores PyTorch (no TensorFlow).

    2. inputs = {k: v.to(device)}: mover los tensores al mismo dispositivo
       que el modelo (GPU o CPU). Los tensores de CPU y GPU no pueden operar juntos.

    3. with torch.no_grad(): desactiva el cálculo del grafo de gradientes.
       ¿Por qué? Durante inferencia (no entrenamiento) no necesitamos gradientes.
       Esto ahorra ~2x memoria y acelera la ejecución.

    4. model(**inputs, output_hidden_states=True): pasada hacia adelante.
       output_hidden_states=True hace que el modelo devuelva las activaciones
       de TODAS las capas (12 + capa de embedding inicial = 13 estados ocultos).

    5. out.hidden_states[layer]: selecciona la capa deseada.
       - hidden_states es una tupla de 13 tensores, shape cada uno: (1, T, 768)
         donde 1=batch size, T=frames temporales, 768=dimensión del embedding.
       - layer=-1 selecciona la última capa (índice 12 = más semántica).
       - layer=0 seleccionaría la primera capa (más acústica).

    6. .squeeze(0): elimina la dimensión de batch → (T, 768).
       .mean(dim=0): promedia sobre T frames temporales → (768,).
       Este promedio temporal (mean pooling) colapsa la secuencia en un
       único vector representativo del segmento completo.

    7. .cpu().numpy(): mover resultado a CPU (si estaba en GPU) y convertir
       a numpy para compatibilidad con sklearn.

    Devuelve: array numpy de shape (768,)
    """
    # Preprocesar: array numpy → tensor PyTorch normalizado
    inputs = fe(
        y,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",   # PyTorch tensors
        padding=True,          # por si hay batches de distinta longitud
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}  # mover a GPU/CPU

    with torch.no_grad():  # sin cálculo de gradientes (solo inferencia)
        out = model(**inputs, output_hidden_states=True)

    # Seleccionar capa y promediar sobre dimensión temporal
    hidden = out.hidden_states[layer]      # (1, T, 768)
    emb    = hidden.squeeze(0).mean(dim=0) # (768,)

    return emb.cpu().numpy()  # devolver como numpy en CPU


# ─────────────────────────────────────────────────────────────────────────────
# CONSTRUCCIÓN DE LA MATRIZ DE EMBEDDINGS COMPLETA
# ─────────────────────────────────────────────────────────────────────────────

def extract_matrix(
    df: pd.DataFrame,
    model:  HubertModel | None = None,
    fe:     Wav2Vec2FeatureExtractor | None = None,
    device: str | None = None,
    cache_path: Path | None = None,
    layer: int = HUBERT_LAYER,
    batch_size: int = 16,   # parámetro reservado para futuras optimizaciones
) -> np.ndarray:
    """
    Extrae embeddings HuBERT para todos los archivos del inventario.

    Idéntica lógica que extract_matrix en features_mfcc.py, pero:
    - Carga el modelo HuBERT si no se pasa como argumento.
    - Usa placeholders de 768 ceros (en vez de 124) para archivos fallidos.
    - La extracción es más lenta (~1-3s/archivo en CPU vs ~0.1s para MFCC),
      de ahí que la caché .npy sea especialmente importante aquí.

    Nota sobre el placeholder de ceros:
        Un vector de ceros es el punto de origen del espacio de embeddings.
        K-Means lo asignará al centroide más cercano al origen, que puede
        ser cualquiera de los clusters. Estadísticamente, si hay pocos
        errores (<1% del corpus), el impacto en las métricas es negligible.

    Devuelve:
        X : np.ndarray de shape (N_archivos, 768)
    """
    if cache_path and Path(cache_path).exists():
        print(f"  Cargando caché HuBERT: {cache_path}")
        return np.load(cache_path)

    if model is None:
        model, fe, device = load_model()

    rows   = []
    errors = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="HuBERT"):
        try:
            y   = load_and_pad(row["file_path"])          # mismo preprocesado que MFCC
            emb = extract_one(y, model, fe, device, layer)
            rows.append(emb)
        except Exception:
            # Dimensión del placeholder: 768 para base, 1024 para large
            dim = 768 if "base" in HUBERT_MODEL else 1024
            rows.append(np.zeros(dim))
            errors += 1

    X = np.vstack(rows)  # (N, 768)

    if errors:
        print(f"  ⚠ {errors} archivos fallaron (reemplazados por ceros)")

    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, X)
        print(f"  Caché guardada: {cache_path}")

    return X


# ─────────────────────────────────────────────────────────────────────────────
# BÚSQUEDA DE K ÓPTIMO  (idéntica lógica que en features_mfcc.py)
# ─────────────────────────────────────────────────────────────────────────────

def search_k(
    X: np.ndarray,
    k_range: range | list[int] = range(2, 16),
) -> tuple[list[int], list[float], list[float]]:
    """
    Inercia y Silhouette para distintos K sobre embeddings HuBERT.

    Nota sobre el espacio de embeddings HuBERT (768 dims) vs MFCC (124 dims):
    - El espacio de alta dimensión puede sufrir la "maldición de la dimensionalidad":
      las distancias euclidianas se homogenizan en alta dimensión.
    - StandardScaler ayuda pero no elimina completamente el problema.
    - Por eso los Silhouette scores en HuBERT pueden ser más bajos que en MFCC
      a pesar de que la representación sea semánticamente más rica.
    - En la comparación final miramos NMI y ARI (métricas externas) que
      reflejan mejor la alineación con las etiquetas reales.
    """
    from sklearn.cluster       import KMeans
    from sklearn.metrics       import silhouette_score
    from sklearn.preprocessing import StandardScaler

    X_sc = StandardScaler().fit_transform(X)
    k_list, inertias, silhouettes = [], [], []

    for k in tqdm(k_range, desc="Buscando K óptimo (HuBERT)"):
        km     = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_sc)
        k_list.append(k)
        inertias.append(float(km.inertia_))
        sil = silhouette_score(X_sc, labels) if k > 1 else 0.0
        silhouettes.append(float(sil))
        print(f"  K={k:2d}  inercia={km.inertia_:,.0f}  sil={sil:.4f}")

    return k_list, inertias, silhouettes