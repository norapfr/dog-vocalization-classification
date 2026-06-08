"""
features_mfcc.py  —  Extracción de características MFCC  (Prueba 1)
=====================================================================

¿QUÉ SON LOS MFCCs Y POR QUÉ SE USAN?
---------------------------------------
Los Mel-Frequency Cepstral Coefficients (MFCCs) son la representación
clásica de audio para tareas de reconocimiento de voz y sonido.

Pipeline interno de cálculo:
  1. STFT (Short-Time Fourier Transform): divide la señal en ventanas
     solapadas y calcula el espectro de frecuencias de cada una.
  2. Banco de filtros Mel: agrupa las frecuencias según la escala Mel
     (perceptualmente lineal para el oído humano: diferencias pequeñas
     en frecuencias bajas se perciben más que en frecuencias altas).
  3. Logaritmo: modela la percepción de intensidad (escala logarítmica).
  4. DCT (Discrete Cosine Transform): desorrela los coeficientes del
     espectro log-Mel y compacta la información en los primeros coeficientes.

El resultado es un vector compacto que representa el "timbre" o color
espectral del sonido, invariante a cambios de pitch (tono).

VECTOR FINAL: 124 dimensiones por segmento
  - 40 MFCCs estáticos   → envolvente espectral (forma del sonido)
  - 40 Δ-MFCCs           → velocidad de cambio (dinámica temporal)
  - 40 ΔΔ-MFCCs          → aceleración de cambio (curvatura temporal)
  - RMS, ZCR, centroide espectral (media y σ) → 4 dims de energía/timbre
"""

from __future__ import annotations
from pathlib import Path

import librosa          # biblioteca estándar para análisis de audio en Python
import numpy as np
import pandas as pd
from tqdm import tqdm   # barra de progreso en consola

try:
    from config import SAMPLE_RATE, MAX_DURATION, N_MFCC, N_FFT, HOP_LENGTH, PROC_DATA_DIR
except ImportError:
    from src.config import SAMPLE_RATE, MAX_DURATION, N_MFCC, N_FFT, HOP_LENGTH, PROC_DATA_DIR

FEATURE_DIM = N_MFCC * 3 + 4   # 40*3 + 4 = 124


# ─────────────────────────────────────────────────────────────────────────────
# CARGA Y PREPROCESADO DE AUDIO
# ─────────────────────────────────────────────────────────────────────────────

def load_and_pad(
    path: Path,
    sr: int = SAMPLE_RATE,
    max_dur: float = MAX_DURATION,
) -> np.ndarray:
    """
    Carga un archivo de audio y lo prepara para la extracción de features.

    Pasos:
    1. Carga y conversión a mono: si el audio es estéreo, promedia los canales.
       ¿Por qué mono? Los MFCCs y HuBERT trabajan con señales 1D. El ladrido
       no aporta información espacial relevante.

    2. Resampleo a sr=16000 Hz: normaliza la frecuencia de muestreo.
       ¿Por qué? Archivos del corpus vienen de distintas fuentes (cámara Sony
       MTS a 48 kHz, grabaciones Bluetooth). Necesitamos consistencia.

    3. Truncado/relleno a longitud fija (max_dur segundos):
       ¿Por qué longitud fija? K-Means necesita vectores de igual dimensión.
       - Si len(y) > target: se trunca (se toman los primeros max_dur segundos)
       - Si len(y) < target: se rellena con ceros al final (zero-padding)
         El silencio tiene MFCC ≈ 0, no afecta significativamente al vector.

    4. Normalización de pico a ±1: divide entre el valor máximo absoluto.
       ¿Por qué? Elimina variabilidad de ganancia entre grabaciones.
       Un ladrido grabado cerca vs. lejos del micrófono debe producir
       el mismo vector de features.

    Devuelve: señal de audio como array numpy float32 de longitud sr*max_dur.
    """
    # librosa.load devuelve (señal, sample_rate_real)
    y, _ = librosa.load(str(path), sr=sr, mono=True)

    target = int(sr * max_dur)   # número de muestras objetivo = 16000 * 5 = 80000

    if len(y) > target:
        y = y[:target]           # truncar: descartar muestras finales
    else:
        y = np.pad(y, (0, target - len(y)))  # rellenar con ceros al final

    peak = np.abs(y).max()
    return y / peak if peak > 0 else y   # normalizar; si es silencio puro, no dividir


# ─────────────────────────────────────────────────────────────────────────────
# EXTRACCIÓN DE UN VECTOR DE 124 FEATURES
# ─────────────────────────────────────────────────────────────────────────────

def extract_one(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Extrae el vector de 124 características de una señal de audio.

    MFCC estáticos (40 dims)
    ─────────────────────────
    librosa.feature.mfcc devuelve una matriz (N_MFCC, T) donde T es el número
    de frames temporales. Calculamos la MEDIA temporal de cada coeficiente
    para colapsar la dimensión temporal y obtener un vector fijo de 40 valores.
    Esto es el "bag of frames" approach: ignoramos el orden temporal.
    ¿Limitación? Se pierde la secuencia temporal. ¿Por qué lo hacemos igualmente?
    Porque K-Means no puede manejar secuencias; necesita un vector plano.
    Es el trade-off clásico de los métodos de clustering estándar.

    Deltas (40 dims) y Delta-Deltas (40 dims)
    ───────────────────────────────────────────
    librosa.feature.delta calcula la derivada temporal de los MFCCs usando
    regresión local (por defecto ventana de 9 frames).
    - Δ-MFCC: velocidad de cambio del espectro → captura dinámica (¿sube o baja?)
    - ΔΔ-MFCC: aceleración → captura transiciones bruscas (onset de ladrido)
    Estos son fundamentales en reconocimiento de voz; también en vocalizaciones
    caninas donde el onset es clave para distinguir tipos de ladrido.

    Características de energía y timbre (4 dims)
    ─────────────────────────────────────────────
    - RMS (Root Mean Square): energía media de la señal → intensidad del ladrido
    - ZCR (Zero Crossing Rate): tasa de cruces por cero → correlaciona con
      la "sonoridad" (fricativas tienen ZCR alto; vocales/ladridos, bajo)
    - Centroide espectral (media y σ): frecuencia "media" ponderada por energía
      → ladridos agudos tienen centroide alto; gruñidos, bajo

    Todo esto se concatena en un único vector numpy de 124 valores.
    """
    # ── MFCCs y deltas ────────────────────────────────────────
    mfcc    = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC,
                                   n_fft=N_FFT, hop_length=HOP_LENGTH)
    # shape: (40, T)  →  .mean(axis=1)  →  (40,)
    d_mfcc  = librosa.feature.delta(mfcc, order=1)   # primera derivada
    dd_mfcc = librosa.feature.delta(mfcc, order=2)   # segunda derivada

    # ── Características de energía/timbre ─────────────────────
    rms  = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)           # (1, T)
    zcr  = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)  # (1, T)
    cent = librosa.feature.spectral_centroid(y=y, sr=sr,
                                             hop_length=HOP_LENGTH)   # (1, T)

    # ── Concatenar en un único vector ─────────────────────────
    # np.concatenate une arrays 1D en secuencia: [mfcc_mean, delta_mean, ...]
    return np.concatenate([
        mfcc.mean(axis=1),    # 40 valores: perfil espectral estático
        d_mfcc.mean(axis=1),  # 40 valores: dinámica temporal
        dd_mfcc.mean(axis=1), # 40 valores: aceleración temporal
        [rms.mean(),          #  1 valor:  energía media
         zcr.mean(),          #  1 valor:  tasa cruces por cero
         cent.mean(),         #  1 valor:  centroide espectral medio
         cent.std()],         #  1 valor:  variabilidad del centroide
    ])                        # Total: 124 valores


# ─────────────────────────────────────────────────────────────────────────────
# CONSTRUCCIÓN DE LA MATRIZ DE FEATURES COMPLETA
# ─────────────────────────────────────────────────────────────────────────────

def extract_matrix(
    df: pd.DataFrame,
    cache_path: Path | None = None,
) -> np.ndarray:
    """
    Extrae características MFCC de TODOS los archivos del inventario.

    Parámetro cache_path:
        Si se indica y el archivo .npy ya existe, se carga directamente.
        Extraer MFCCs de 10 000 archivos tarda ~5 min. Con caché, es inmediato.
        ¿Por qué .npy? Es el formato nativo de numpy: carga/guarda en microsegundos
        y preserva el dtype y shape exactos sin necesidad de CSV.

    Manejo de errores:
        Si un archivo está corrupto o tiene formato inesperado, se captura la
        excepción y se sustituye por un vector de ceros. Esto es importante
        para que el experimento no falle por unos pocos archivos problemáticos.
        Los ceros no aportan información pero tampoco distorsionan la matriz.

    Devuelve:
        X : np.ndarray de shape (N_archivos, 124)
        Cada fila es el vector de features de un archivo de audio.
        El orden de filas coincide exactamente con el orden de filas en df.
    """
    if cache_path and Path(cache_path).exists():
        print(f"  Cargando caché MFCC: {cache_path}")
        return np.load(cache_path)

    rows   = []
    errors = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="MFCC"):
        try:
            y = load_and_pad(row["file_path"])   # cargar y preprocesar
            rows.append(extract_one(y))           # extraer 124 features
        except Exception:
            rows.append(np.zeros(FEATURE_DIM))   # archivo problemático → ceros
            errors += 1

    X = np.vstack(rows)   # apila las filas: lista de (124,) → array (N, 124)

    if errors:
        print(f"  ⚠ {errors} archivos fallaron (reemplazados por ceros)")

    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, X)   # guardar caché para futuras ejecuciones
        print(f"  Caché guardada: {cache_path}")

    return X


# ─────────────────────────────────────────────────────────────────────────────
# BÚSQUEDA DE K ÓPTIMO
# ─────────────────────────────────────────────────────────────────────────────

def search_k(
    X: np.ndarray,
    k_range: range | list[int] = range(2, 16),
) -> tuple[list[int], list[float], list[float]]:
    """
    Calcula inercia y Silhouette score para distintos valores de K.

    ¿Por qué buscar K en lugar de usar K=7 directamente?
        El número de categorías semánticas (7) es la verdad del
        experimentador, pero el clustering podría descubrir una
        estructura diferente. Comparar el K óptimo matemático con
        el K semántico es una contribución metodológica interesante.

    Curva del codo (Elbow method):
        La inercia (suma de distancias al cuadrado de cada punto a su
        centroide) decrece monótonamente con K. El "codo" es el punto
        donde añadir más clusters deja de reducir significativamente
        la inercia. Indica el K a partir del cual los clusters dejan
        de ser informativos.

    Silhouette score:
        Para cada muestra i: s(i) = (b(i) - a(i)) / max(a(i), b(i))
        donde a(i) = distancia media a puntos del propio cluster (cohesión)
              b(i) = distancia media al cluster más cercano (separación)
        s(i) ∈ [-1, 1]:
          +1 → i está bien asignado y lejos del siguiente cluster
           0 → i está en el borde entre dos clusters
          -1 → i debería estar en el cluster vecino
        El Silhouette score medio sobre todas las muestras es la métrica
        interna más usada para seleccionar K.

    Escalado previo (StandardScaler):
        ¿Por qué escalar antes de K-Means?
        K-Means usa distancia Euclidea. Si los 40 MFCCs tienen rango [-50, 50]
        y el RMS tiene rango [0, 0.1], el RMS apenas contribuye a la distancia.
        StandardScaler centra cada feature en 0 y la escala a varianza 1,
        dando igual peso a todas las dimensiones.

    Devuelve:
        (k_list, inertias, silhouettes) — listas paralelas para las figuras.
    """
    from sklearn.cluster      import KMeans
    from sklearn.metrics      import silhouette_score
    from sklearn.preprocessing import StandardScaler

    X_sc = StandardScaler().fit_transform(X)   # escalar: media=0, std=1
    k_list, inertias, silhouettes = [], [], []

    for k in tqdm(k_range, desc="Buscando K óptimo (MFCC)"):
        km = KMeans(
            n_clusters=k,
            n_init=10,       # 10 inicializaciones aleatorias → tomar la mejor
            random_state=42,
        )
        labels = km.fit_predict(X_sc)

        k_list.append(k)
        inertias.append(float(km.inertia_))

        # Silhouette no está definido para K=1 (un solo cluster no tiene
        # "cluster vecino"). Para K≥2 siempre se calcula.
        sil = silhouette_score(X_sc, labels) if k > 1 else 0.0
        silhouettes.append(float(sil))

        print(f"  K={k:2d}  inercia={km.inertia_:,.0f}  sil={sil:.4f}")

    return k_list, inertias, silhouettes