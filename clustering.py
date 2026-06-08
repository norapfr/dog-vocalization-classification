"""
clustering.py  —  Clustering, evaluación y construcción del vocabulario
========================================================================

Este módulo es el núcleo del experimento: toma los vectores de features
(MFCCs o HuBERT) y aplica clustering no supervisado para intentar descubrir
agrupaciones naturales que correspondan a tipos de vocalización.

FILOSOFÍA DEL ENFOQUE NO SUPERVISADO
--------------------------------------
En el paper de referencia (Li et al., 2024) y en este trabajo, el objetivo
es descubrir un "vocabulario" sin usar las etiquetas semánticas durante el
clustering. Las etiquetas solo se usan DESPUÉS para evaluar si los clusters
descubiertos coinciden con categorías semánticas reales (desambiguación).

Esto simula el escenario real: un sistema que escucha ladridos sin saber de
antemano qué tipos existen, y los agrupa por similitud acústica/semántica.

FUNCIONES PÚBLICAS
------------------
cluster(X, n_clusters, method)   → (labels, model, scaler)
evaluate(X, pred, true, scaler)  → dict de métricas
disambiguate(pred, true, names)  → dict vocabulario
results_table(m_mfcc, m_hubert)  → pd.DataFrame comparativa
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster     import KMeans
from sklearn.mixture     import GaussianMixture
from sklearn.metrics     import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

try:
    from config import N_CLUSTERS, CLUSTERING_METHOD, RANDOM_STATE
except ImportError:
    from src.config import N_CLUSTERS, CLUSTERING_METHOD, RANDOM_STATE


# ─────────────────────────────────────────────────────────────────────────────
# CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────

def cluster(
    X: np.ndarray,
    n_clusters: int  = N_CLUSTERS,
    method:     str  = CLUSTERING_METHOD,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, object, StandardScaler]:
    """
    Escala X y aplica el algoritmo de clustering configurado.

    PASO 1 — StandardScaler
    ────────────────────────
    Antes de clustering, escalamos los datos:
        X_scaled = (X - μ) / σ   (por cada feature/columna)
    donde μ es la media y σ la desviación estándar.

    ¿Por qué es obligatorio escalar antes de K-Means?
    K-Means minimiza la suma de distancias euclidianas al cuadrado.
    Si la feature i tiene rango [-100, 100] y la feature j tiene rango [0, 0.01],
    la distancia euclidea estará casi completamente dominada por la feature i.
    StandardScaler pone todas las features en el mismo orden de magnitud.

    MÉTODO 1 — K-Means
    ───────────────────
    Algoritmo iterativo:
      1. Inicializar K centroides (K-Means++ elige puntos bien separados)
      2. Asignar cada punto al centroide más cercano (paso E)
      3. Recalcular centroides como media de los puntos asignados (paso M)
      4. Repetir hasta convergencia (centroides no cambian)

    Hiperparámetros:
      n_init=20: ejecutar el algoritmo 20 veces con inicializaciones distintas
                 y quedarse con la solución de menor inercia.
                 ¿Por qué 20? K-Means puede quedar atrapado en mínimos locales.
                 Más inicializaciones = mayor probabilidad de encontrar el óptimo global.
      max_iter=500: máximo de iteraciones por ejecución.
      random_state=42: para reproducibilidad.

    Limitación de K-Means:
      - Asume clusters convexos (esféricos en el espacio escalado).
      - No funciona bien con clusters de forma irregular o tamaños muy distintos.
      - Para el caso de vocalizaciones caninas, es un baseline razonable.

    MÉTODO 2 — Gaussian Mixture Model (GMM)
    ─────────────────────────────────────────
    Modelo probabilístico: asume que los datos son generados por K distribuciones
    Gaussianas multivariadas con covarianza arbitraria (covariance_type="full").

    Ventaja sobre K-Means:
      - Los clusters pueden tener forma elipsoidal (no solo esférica).
      - Devuelve probabilidades de pertenencia, no solo asignaciones duras.
      - Más flexible para datos de audio cuya distribución no es esférica.

    Desventaja: más lento, más propenso a sobreajuste, más sensible a inicialización.

    Devuelve:
        labels  : array (N,) con el cluster asignado a cada muestra (0..K-1)
        model   : modelo ajustado (KMeans o GaussianMixture)
        scaler  : StandardScaler ajustado (para transformar nuevos datos
                  de la misma forma durante evaluación)
    """
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)   # ajustar μ/σ en train y transformar

    if method == "kmeans":
        model = KMeans(
            n_clusters=n_clusters,
            n_init=20,        # 20 reinicializaciones para evitar mínimos locales
            max_iter=500,     # máximo de iteraciones EM
            random_state=random_state,
        )
        labels = model.fit_predict(X_sc)  # ajusta el modelo y devuelve etiquetas

    elif method == "gmm":
        model = GaussianMixture(
            n_components=n_clusters,
            covariance_type="full",  # covarianza completa: clusters elipsoidales
            max_iter=300,
            n_init=5,
            random_state=random_state,
        )
        labels = model.fit_predict(X_sc)

    else:
        raise ValueError(f"Método no soportado: '{method}'. Usa 'kmeans' o 'gmm'.")

    return labels, model, scaler


# ─────────────────────────────────────────────────────────────────────────────
# MÉTRICAS DE EVALUACIÓN
# ─────────────────────────────────────────────────────────────────────────────

def _purity(true: np.ndarray, pred: np.ndarray) -> float:
    """
    Calcula la pureza del clustering.

    Definición:
        pureza = (1/N) * Σ_k  max_j |C_k ∩ L_j|

    donde C_k es el conjunto de puntos del cluster k,
          L_j es el conjunto de puntos de la clase real j,
          |C_k ∩ L_j| es el número de puntos del cluster k que pertenecen a L_j.

    Es decir: para cada cluster, contamos cuántos puntos tienen la etiqueta
    dominante, y sumamos. La pureza es esa suma dividida entre N total.

    Interpretación: fracción de muestras correctamente asignadas si
    etiquetamos cada cluster con su clase mayoritaria.

    Rango: [1/K, 1] donde K es el número de clusters.
      - 1.0: cada cluster contiene muestras de una sola clase (perfecto)
      - 1/K: distribución uniforme (equivalente a asignación aleatoria)

    Limitación: la pureza sube si se usan muchos clusters (K grande puede
    hacer clusters de tamaño 1, todos con pureza=1). Por eso se complementa
    con NMI y ARI que penalizan la granularidad excesiva.
    """
    total = 0
    for c in np.unique(pred):
        mask = pred == c           # muestras asignadas al cluster c
        if mask.sum() == 0:
            continue
        # np.bincount cuenta cuántas muestras de cada clase real hay en este cluster
        total += np.bincount(true[mask]).max()  # nos quedamos con la clase dominante
    return total / len(pred)


def evaluate(
    X:           np.ndarray,
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    scaler:      StandardScaler,
) -> dict:
    """
    Calcula las 4 métricas de evaluación del clustering.

    Las métricas se dividen en dos categorías:

    ══════════════════════════════════════════════════════════════
    MÉTRICAS INTERNAS  (no necesitan las etiquetas reales)
    ══════════════════════════════════════════════════════════════

    Silhouette score
    ─────────────────
    Para cada muestra i:
        a(i) = distancia media de i a las demás muestras de su cluster
               → cohesión interna: qué tan compacto es el cluster
        b(i) = distancia media de i al cluster más cercano (distinto al suyo)
               → separación: qué tan alejado está del siguiente cluster
        s(i) = (b(i) - a(i)) / max(a(i), b(i))

    s(i) ∈ [-1, 1]:
      +1 → bien asignado, lejos del siguiente cluster
       0 → en el borde entre dos clusters
      -1 → debería estar en el cluster vecino (mala asignación)

    El Silhouette score GLOBAL es la media de s(i) para todos los puntos.
    Valores > 0.5 indican estructura clara; < 0.2 indica solapamiento.

    ══════════════════════════════════════════════════════════════
    MÉTRICAS EXTERNAS  (comparan con las etiquetas reales)
    ══════════════════════════════════════════════════════════════

    NMI (Normalized Mutual Information)
    ─────────────────────────────────────
    Mide cuánta información comparten la asignación predicha y las etiquetas reales.
    Fórmula: NMI(Y, C) = 2 * I(Y; C) / (H(Y) + H(C))
    donde I(Y;C) es la información mutua y H es la entropía.

    Rango: [0, 1]
      1.0 → los clusters coinciden perfectamente con las clases reales
      0.0 → los clusters y las clases son estadísticamente independientes

    Ventaja: no depende de la permutación de etiquetas de cluster
    (el cluster 0 puede corresponder a la clase "L-S1" o a "GR-N", da igual).

    ARI (Adjusted Rand Index)
    ──────────────────────────
    Mide el acuerdo entre dos particiones contando pares de muestras:
    - Pares que están juntos en ambas particiones (verdaderos positivos)
    - Pares que están separados en ambas (verdaderos negativos)
    "Adjusted" = corregido por azar (ARI=0 si la asignación es aleatoria).

    Rango: [-1, 1]
      1.0 → acuerdo perfecto
      0.0 → acuerdo equivalente a azar
     <0  → peor que azar

    ARI es más conservador que NMI: penaliza más las discrepancias.

    Pureza
    ───────
    Ver función _purity() arriba.

    Devuelve un diccionario con las 4 métricas (floats).
    """
    X_sc = scaler.transform(X)   # usar el mismo scaler ajustado durante clustering
    return {
        "silhouette": float(silhouette_score(X_sc, pred_labels)),
        "nmi":        float(normalized_mutual_info_score(true_labels, pred_labels)),
        "ari":        float(adjusted_rand_score(true_labels, pred_labels)),
        "purity":     float(_purity(true_labels, pred_labels)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# CONSTRUCCIÓN DEL VOCABULARIO
# ─────────────────────────────────────────────────────────────────────────────

def disambiguate(
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    label_names: list[str],
) -> dict:
    """
    Asigna a cada cluster la etiqueta semántica real dominante.

    ¿Por qué hace falta este paso?
    ────────────────────────────────
    K-Means asigna IDs de cluster arbitrarios (0, 1, 2, ...). El cluster 0
    no tiene por qué ser "Ladrido ante extraño"; podría ser cualquier cosa.
    Para construir un vocabulario interpretable, necesitamos saber QUÉ
    tipo de vocalización captura cada cluster.

    Método de desambiguación (Hungarian assignment simplificado):
    Para cada cluster k:
      1. Tomamos las muestras asignadas a k.
      2. Contamos cuántas pertenecen a cada clase real (np.bincount).
      3. La clase con más muestras es la "etiqueta dominante" del cluster.
      4. La pureza del cluster = n_muestras_clase_dominante / n_muestras_cluster.

    Ejemplo:
      Cluster 3 contiene: 180 L-S1, 15 L-S2, 5 GR-N
      → dominant_label = "L-S1"
      → purity = 180/200 = 0.90  (90% del cluster es del tipo esperado)
      → size = 200

    Esto es la "desambiguación por voto mayoritario" o "majority voting".
    Es el método estándar en trabajos de descubrimiento de vocabulario
    no supervisado (ver Li et al. 2024, sección 2.5.2).

    Devuelve:
        {
          cluster_id (int): {
            "dominant_label": str,      # etiqueta semántica dominante
            "purity": float,            # fracción de muestras de esa etiqueta
            "size": int,                # total de muestras en el cluster
            "distribution": {           # desglose completo del cluster
              "L-S1": 180, "L-S2": 15, ...
            }
          },
          ...
        }
    """
    vocab = {}
    for c in sorted(np.unique(pred_labels)):
        mask = pred_labels == c          # booleano: ¿qué muestras van al cluster c?
        # np.bincount(arr, minlength=K): cuenta frecuencia de cada valor entero en arr
        # minlength asegura que el array tenga tantas posiciones como clases
        cnts = np.bincount(true_labels[mask], minlength=len(label_names))
        dom  = int(cnts.argmax())        # índice de la clase más frecuente

        vocab[int(c)] = {
            "dominant_label": label_names[dom],
            "purity":         float(cnts[dom] / mask.sum()),
            "size":           int(mask.sum()),
            "distribution":   {
                label_names[i]: int(cnts[i])
                for i in range(len(label_names)) if cnts[i] > 0
            },
        }
    return vocab


# ─────────────────────────────────────────────────────────────────────────────
# TABLA COMPARATIVA MFCC vs HuBERT
# ─────────────────────────────────────────────────────────────────────────────

def results_table(
    metrics_mfcc:   dict,
    metrics_hubert: dict,
) -> pd.DataFrame:
    """
    Construye la tabla comparativa de métricas lista para exportar a LaTeX/CSV.

    Formato:
        Métrica    | MFCC   | HuBERT | Mejor
        -----------+--------+--------+-------
        Silhouette | 0.xxxx | 0.xxxx | MFCC/HuBERT
        NMI        | 0.xxxx | 0.xxxx | ...
        ARI        | 0.xxxx | 0.xxxx | ...
        Pureza     | 0.xxxx | 0.xxxx | ...

    "Mejor" se determina por valor más alto en cada métrica.
    Para todas las métricas aquí usadas, mayor = mejor.
    """
    rows = []
    for key, label in [
        ("silhouette", "Silhouette"),
        ("nmi",        "NMI"),
        ("ari",        "ARI"),
        ("purity",     "Pureza"),
    ]:
        m     = metrics_mfcc[key]
        h     = metrics_hubert[key]
        mejor = "MFCC" if m >= h else "HuBERT"
        rows.append({
            "Métrica": label,
            "MFCC":    round(m, 4),
            "HuBERT":  round(h, 4),
            "Mejor":   mejor,
        })
    return pd.DataFrame(rows)


def print_results(
    metrics_mfcc:   dict,
    metrics_hubert: dict,
    vocab_mfcc:     dict,
    vocab_hubert:   dict,
) -> None:
    """
    Imprime en consola el resumen completo al estilo tabla de paper científico.
    Útil para revisar resultados rápidamente sin abrir archivos CSV.
    """
    sep = "─" * 60
    print(f"\n{sep}")
    print("  RESULTADOS CLUSTERING")
    print(sep)
    print(f"  {'Métrica':<14} {'MFCC':>10} {'HuBERT':>10}  {'Mejor'}")
    print(f"  {'-'*14} {'-'*10} {'-'*10}  {'-'*8}")
    for key, label in [
        ("silhouette", "Silhouette"), ("nmi", "NMI"),
        ("ari", "ARI"),               ("purity", "Pureza"),
    ]:
        m     = metrics_mfcc[key]
        h     = metrics_hubert[key]
        mejor = "← MFCC" if m >= h else "← HuBERT"
        print(f"  {label:<14} {m:>10.4f} {h:>10.4f}  {mejor}")

    for tag, vocab in [("MFCC", vocab_mfcc), ("HuBERT", vocab_hubert)]:
        print(f"\n  Vocabulario {tag}:")
        print(f"  {'C':<4} {'Etiqueta dominante':<26} {'Pureza':>8} {'N':>6}")
        print(f"  {'-'*4} {'-'*26} {'-'*8} {'-'*6}")
        for cid, info in sorted(vocab.items()):
            print(f"  C{cid:<3} {info['dominant_label']:<26} "
                  f"{info['purity']:>8.2f} {info['size']:>6,}")
    print()