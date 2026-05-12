"""
features_hubert.py
==================
Extracción de embeddings mediante HuBERT (Prueba 2).

Dimensión del vector: 768 (base) o 1024 (large),
promediado sobre la dimensión temporal de la capa seleccionada.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import HubertModel, Wav2Vec2FeatureExtractor

try:
    from config import (SAMPLE_RATE, MAX_DURATION, HUBERT_MODEL,
                        HUBERT_LAYER, PROC_DATA_DIR)
    from features_mfcc import load_and_pad
except ImportError:
    from src.config import (SAMPLE_RATE, MAX_DURATION, HUBERT_MODEL,
                            HUBERT_LAYER, PROC_DATA_DIR)
    from src.features_mfcc import load_and_pad


def load_model(
    model_name: str = HUBERT_MODEL,
) -> tuple[HubertModel, Wav2Vec2FeatureExtractor, str]:
    """
    Carga HuBERT preentrenado desde Hugging Face.
    Usa GPU si está disponible.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Cargando {model_name} en {device}…")
    fe    = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    model = HubertModel.from_pretrained(model_name)
    model.eval().to(device)
    return model, fe, device


def extract_one(
    y: np.ndarray,
    model: HubertModel,
    fe: Wav2Vec2FeatureExtractor,
    device: str,
    layer: int = HUBERT_LAYER,
) -> np.ndarray:
    """
    Extrae el embedding de una señal.

    layer=-1  → última capa oculta (más semántica)
    layer=0   → primera capa (más acústica)
    """
    inputs = fe(y, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)

    hidden = out.hidden_states[layer]          # (1, T, D)
    emb = hidden.squeeze(0).mean(dim=0)        # (D,)
    return emb.cpu().numpy()


def extract_matrix(
    df: pd.DataFrame,
    model: HubertModel | None = None,
    fe: Wav2Vec2FeatureExtractor | None = None,
    device: str | None = None,
    cache_path: Path | None = None,
    layer: int = HUBERT_LAYER,
    batch_size: int = 16,
) -> np.ndarray:
    """
    Extrae embeddings HuBERT para todos los archivos del inventario.

    Si model/fe/device son None, los carga automáticamente.
    Soporta caché en .npy para evitar re-computar.

    Devuelve
    --------
    X : np.ndarray de forma (N, 768)
    """
    if cache_path and Path(cache_path).exists():
        print(f"  Cargando caché HuBERT: {cache_path}")
        return np.load(cache_path)

    if model is None:
        model, fe, device = load_model()

    rows = []
    errors = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="HuBERT"):
        try:
            y = load_and_pad(row["file_path"])
            emb = extract_one(y, model, fe, device, layer)
            rows.append(emb)
        except Exception as e:
            # Placeholder de ceros con la dimensión correcta
            dim = 768 if "base" in HUBERT_MODEL else 1024
            rows.append(np.zeros(dim))
            errors += 1

    X = np.vstack(rows)
    if errors:
        print(f"  ⚠ {errors} archivos fallaron (reemplazados por ceros)")

    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, X)
        print(f"  Caché guardada: {cache_path}")

    return X


def search_k(
    X: np.ndarray,
    k_range: range | list[int] = range(2, 16),
) -> tuple[list[int], list[float], list[float]]:
    """Inercia y Silhouette para distintos K (igual que en features_mfcc)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    X_sc = StandardScaler().fit_transform(X)
    k_list, inertias, silhouettes = [], [], []

    for k in tqdm(k_range, desc="Buscando K óptimo (HuBERT)"):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_sc)
        k_list.append(k)
        inertias.append(float(km.inertia_))
        sil = silhouette_score(X_sc, labels) if k > 1 else 0.0
        silhouettes.append(float(sil))
        print(f"  K={k:2d}  inercia={km.inertia_:,.0f}  sil={sil:.4f}")

    return k_list, inertias, silhouettes
