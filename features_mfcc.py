"""
features_mfcc.py
================
Extracción de características MFCC para la Prueba 1.

Vector final por segmento: 124 dimensiones
  - 40 MFCCs (media temporal)
  - 40 Δ-MFCCs
  - 40 ΔΔ-MFCCs
  - RMS, ZCR, centroide espectral (media y σ) → 4 dims
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from config import SAMPLE_RATE, MAX_DURATION, N_MFCC, N_FFT, HOP_LENGTH, PROC_DATA_DIR
except ImportError:
    from src.config import SAMPLE_RATE, MAX_DURATION, N_MFCC, N_FFT, HOP_LENGTH, PROC_DATA_DIR

FEATURE_DIM = N_MFCC * 3 + 4   # 124


def load_and_pad(path: Path, sr: int = SAMPLE_RATE,
                 max_dur: float = MAX_DURATION) -> np.ndarray:
    """Carga, convierte a mono, resamplea, trunca/rellena y normaliza."""
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    target = int(sr * max_dur)
    if len(y) > target:
        y = y[:target]
    else:
        y = np.pad(y, (0, target - len(y)))
    peak = np.abs(y).max()
    return y / peak if peak > 0 else y


def extract_one(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extrae el vector de 124 características de una señal."""
    mfcc   = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC,
                                   n_fft=N_FFT, hop_length=HOP_LENGTH)
    d_mfcc = librosa.feature.delta(mfcc, order=1)
    dd_mfcc= librosa.feature.delta(mfcc, order=2)
    rms    = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)
    zcr    = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)
    cent   = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=HOP_LENGTH)

    return np.concatenate([
        mfcc.mean(axis=1),
        d_mfcc.mean(axis=1),
        dd_mfcc.mean(axis=1),
        [rms.mean(), zcr.mean(), cent.mean(), cent.std()],
    ])


def extract_matrix(df: pd.DataFrame, cache_path: Path | None = None) -> np.ndarray:
    """
    Extrae características MFCC de todos los archivos del inventario.

    Parámetros
    ----------
    df          : DataFrame devuelto por dataset.build_inventory()
    cache_path  : si se indica, guarda/carga la matriz en .npy

    Devuelve
    --------
    X : np.ndarray de forma (N, 124)
    """
    if cache_path and Path(cache_path).exists():
        print(f"  Cargando caché MFCC: {cache_path}")
        return np.load(cache_path)

    rows = []
    errors = 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc="MFCC"):
        try:
            y = load_and_pad(row["file_path"])
            rows.append(extract_one(y))
        except Exception as e:
            rows.append(np.zeros(FEATURE_DIM))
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
    """
    Calcula inercia y Silhouette para distintos K.
    Útil para elegir n_clusters antes del clustering principal.

    Devuelve (k_list, inertias, silhouettes)
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    X_sc = StandardScaler().fit_transform(X)
    k_list, inertias, silhouettes = [], [], []

    for k in tqdm(k_range, desc="Buscando K óptimo (MFCC)"):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_sc)
        k_list.append(k)
        inertias.append(float(km.inertia_))
        sil = silhouette_score(X_sc, labels) if k > 1 else 0.0
        silhouettes.append(float(sil))
        print(f"  K={k:2d}  inercia={km.inertia_:,.0f}  sil={sil:.4f}")

    return k_list, inertias, silhouettes
