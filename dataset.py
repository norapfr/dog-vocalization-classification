"""
dataset.py  —  Carga del corpus y estadísticas EDA
===================================================

RESPONSABILIDAD DE ESTE MÓDULO
--------------------------------
1. Escanear el corpus en disco y construir un DataFrame maestro
   con una fila por archivo de audio (build_inventory).
2. Calcular todas las estadísticas exploratorias (eda_summary, print_eda).

Este DataFrame es la "fuente de verdad" del proyecto: todos los demás
módulos (features_mfcc, features_hubert) reciben df como argumento
y procesan los archivos en el mismo orden, garantizando que la fila i
del DataFrame corresponde siempre a la fila i de la matriz de features.

ESTRUCTURA ESPERADA EN DISCO
------------------------------
    DATA_DIR/
        MAMAFISGON_120717/     ← carpeta de un perro (NOMBRE_FECHA)
            L-S1/
                MAH00382_8.wav
                ...
            CH-N/
                ...
        DOMINO_150318/
            L-S1/
                ...
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from config import (
        DATA_DIR, AUDIO_EXTS, LABEL_MAP, LABEL_NAMES,
        LABEL_FAMILIES, EXCLUDE_LABELS, SAMPLE_RATE,
    )
except ImportError:
    from src.config import (
        DATA_DIR, AUDIO_EXTS, LABEL_MAP, LABEL_NAMES,
        LABEL_FAMILIES, EXCLUDE_LABELS, SAMPLE_RATE,
    )

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# UTILIDADES INTERNAS
# ─────────────────────────────────────────────────────────────────────────────

def _parse_dog_folder(folder_name: str) -> tuple[str, str]:
    """
    Extrae el nombre del perro y la fecha de una carpeta como 'MAMAFISGON_120717'.

    El protocolo CICESE-UT3 nombra las carpetas como NOMBRE_DDMMYY.
    rsplit("_", 1) divide por el último guión bajo, separando la fecha del nombre.
    El regex r"^\d{6}$" verifica que la parte final sean exactamente 6 dígitos
    (formato DDMMYY). Esto maneja nombres con guiones bajos propios, como
    'PERRO_NEGRO_120717' → ('PERRO_NEGRO', '120717').

    Devuelve: (nombre_perro, fecha) o (folder_name, "") si no hay fecha válida.
    """
    parts = folder_name.rsplit("_", 1)
    if len(parts) == 2 and re.match(r"^\d{6}$", parts[1]):
        return parts[0], parts[1]
    return folder_name, ""


def _audio_duration(path: Path) -> float:
    """
    Devuelve la duración en segundos de un archivo de audio.

    librosa.get_duration(path=...) usa mutagen o soundfile internamente para
    leer solo el header del archivo (muy rápido, sin decodificar el audio).
    Devuelve -1.0 si el archivo está corrupto o tiene formato desconocido.

    ¿Por qué calcular duración en el EDA?
    Para verificar que el corpus tiene duraciones razonables y detectar
    outliers (archivos de 68 s que son ruido de fondo continuo).
    El parámetro --no_duration omite este paso para ejecución más rápida.
    """
    try:
        return round(librosa.get_duration(path=str(path)), 3)
    except Exception:
        return -1.0


# ─────────────────────────────────────────────────────────────────────────────
# CONSTRUCCIÓN DEL INVENTARIO
# ─────────────────────────────────────────────────────────────────────────────

def build_inventory(
    data_dir:         Path = DATA_DIR,
    compute_duration: bool = True,
    verbose:          bool = True,
) -> pd.DataFrame:
    """
    Recorre DATA_DIR y construye el DataFrame maestro del corpus.

    Lógica de escaneo (3 niveles de carpetas):
      Nivel 1: DATA_DIR/                    → raíz del corpus
      Nivel 2: PERRO_FECHA/                 → un sujeto canino
      Nivel 3: ETIQUETA/                    → una categoría semántica
      Nivel 4: archivo.wav                  → un segmento de audio

    Solo se incluyen:
      - Carpetas de nivel 2 que no empiecen por "." (ignoramos .DS_Store etc.)
      - Carpetas de nivel 3 cuyo nombre esté en LABEL_MAP (ignoramos carpetas
        desconocidas o de metadatos)
      - Archivos de nivel 4 con extensión en AUDIO_EXTS

    Columnas del DataFrame resultante:
    ──────────────────────────────────
    file_path   : Path — ruta absoluta al archivo WAV
    dog_name    : str  — nombre del perro (ej. "MAMAFISGON")
    record_date : str  — fecha de grabación en formato DDMMYY (ej. "120717")
    label       : str  — código de etiqueta (ej. "L-S1")
    label_name  : str  — nombre legible (ej. "Ladrido extraño")
    family      : str  — familia semántica ("Ladridos"/"Chillidos"/"Gruñidos"/"Fondo")
    label_int   : int  — entero para sklearn (ej. 0 para "L-S1")
    duration_s  : float— duración en segundos (-1 si no se pudo calcular)

    El orden de filas es determinista (sorted() en todos los niveles),
    lo que garantiza reproducibilidad: misma ejecución → mismo DataFrame.
    """
    records  = []
    data_dir = Path(data_dir)

    # sorted() → orden alfabético determinista en todos los sistemas operativos
    dog_folders = sorted([
        d for d in data_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    ])

    if verbose:
        print(f"Carpetas de perros encontradas: {len(dog_folders)}")

    for dog_folder in tqdm(dog_folders, desc="Escaneando", disable=not verbose):
        dog_name, record_date = _parse_dog_folder(dog_folder.name)

        for label_folder in sorted(dog_folder.iterdir()):
            if not label_folder.is_dir():
                continue
            label = label_folder.name
            if label not in LABEL_MAP:
                continue   # ignorar carpetas desconocidas (ej. "notas", ".DS_Store")

            label_name = LABEL_NAMES.get(label, label)
            family     = LABEL_FAMILIES.get(label, "Otro")
            label_int  = LABEL_MAP[label]

            for audio_file in sorted(label_folder.iterdir()):
                if audio_file.suffix.lower() not in AUDIO_EXTS:
                    continue

                duration = _audio_duration(audio_file) if compute_duration else -1.0

                records.append({
                    "file_path":   audio_file,
                    "dog_name":    dog_name,
                    "record_date": record_date,
                    "label":       label,
                    "label_name":  label_name,
                    "family":      family,
                    "label_int":   label_int,
                    "duration_s":  duration,
                })

    df = pd.DataFrame(records)
    if verbose:
        print(f"Total archivos de audio: {len(df)}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# ESTADÍSTICAS EDA
# ─────────────────────────────────────────────────────────────────────────────

def eda_summary(df: pd.DataFrame) -> dict:
    """
    Calcula todas las estadísticas exploratorias del corpus.

    ¿Por qué hace falta el EDA antes del experimento?
    El EDA justifica las decisiones de diseño:
      - N_CLUSTERS=7: hay 7 clases activas con N≥50
      - MAX_DURATION=5s: cubre el P95 de duraciones
      - EXCLUDE_LABELS={"S"}: "S" es el 48% del corpus y no es vocalización
      - El desbalance de clases (ratio 1385×) indica que métricas como
        accuracy serían misleading → usamos NMI, ARI, Pureza

    Secciones del dict devuelto:
      "dataset"       → totales generales (N archivos, perros, duración total)
      "per_label"     → estadísticas por etiqueta semántica
      "per_family"    → estadísticas por familia (ladridos/chillidos/gruñidos)
      "per_dog"       → muestras por sujeto canino
      "class_balance" → métricas de desbalance (ratio max/min, entropía)
      "duration_stats"→ cuartiles de duración por etiqueta
    """
    stats = {}

    # ── Totales generales ─────────────────────────────────────────────────────
    valid_dur = df[df["duration_s"] > 0]["duration_s"]  # excluir -1.0 (errores)
    stats["dataset"] = {
        "n_files":      len(df),
        "n_dogs":       df["dog_name"].nunique(),
        "n_labels":     df["label"].nunique(),
        "total_min":    round(valid_dur.sum() / 60, 2),
        "mean_dur_s":   round(valid_dur.mean(), 3),
        "median_dur_s": round(valid_dur.median(), 3),
        "min_dur_s":    round(valid_dur.min(), 3),
        "max_dur_s":    round(valid_dur.max(), 3),
    }

    # ── Por etiqueta ──────────────────────────────────────────────────────────
    # groupby + agg: calcula múltiples estadísticas por grupo en un solo paso.
    # lambda x: x[x > 0] filtra duraciones negativas (-1.0) dentro del grupo.
    per_label = (
        df.groupby(["label", "label_name", "family"])
        .agg(
            n_files    = ("file_path", "count"),
            total_s    = ("duration_s", lambda x: round(x[x > 0].sum(), 2)),
            mean_dur_s = ("duration_s", lambda x: round(x[x > 0].mean(), 3)),
            n_dogs     = ("dog_name", "nunique"),
        )
        .reset_index()
        .sort_values("n_files", ascending=False)
    )
    per_label["pct"] = (per_label["n_files"] / per_label["n_files"].sum() * 100).round(2)
    stats["per_label"] = per_label

    # ── Por familia ───────────────────────────────────────────────────────────
    per_family = (
        df.groupby("family")
        .agg(n_files=("file_path", "count"), total_s=("duration_s", "sum"))
        .reset_index()
        .sort_values("n_files", ascending=False)
    )
    per_family["pct"] = (per_family["n_files"] / per_family["n_files"].sum() * 100).round(2)
    stats["per_family"] = per_family

    # ── Por perro ─────────────────────────────────────────────────────────────
    per_dog = (
        df.groupby("dog_name")
        .agg(
            n_files  = ("file_path",  "count"),
            n_labels = ("label",      "nunique"),
            total_s  = ("duration_s", "sum"),
        )
        .reset_index()
        .sort_values("n_files", ascending=False)
    )
    stats["per_dog"] = per_dog

    # ── Desbalance de clases ──────────────────────────────────────────────────
    # Ratio max/min: cuántas veces más muestras tiene la clase más grande
    # que la más pequeña. Valor > 100× → desbalance severo.
    #
    # Entropía de Shannon: H = -Σ p_i * log2(p_i)
    # Entropía normalizada: H / H_max donde H_max = log2(K)
    # 1.0 = distribución perfectamente uniforme
    # 0.0 = todas las muestras en una sola clase
    # Este corpus tiene 0.569 → moderadamente desbalanceado
    counts      = per_label.set_index("label")["n_files"]
    p           = counts / counts.sum()
    entropy     = float(-(p * np.log2(p + 1e-12)).sum())   # +1e-12 evita log(0)
    max_entropy = float(np.log2(len(counts)))
    stats["class_balance"] = {
        "max_class":          counts.idxmax(),
        "max_count":          int(counts.max()),
        "min_class":          counts.idxmin(),
        "min_count":          int(counts.min()),
        "imbalance_ratio":    round(float(counts.max() / counts.min()), 2),
        "entropy_bits":       round(entropy, 4),
        "max_entropy_bits":   round(max_entropy, 4),
        "normalized_entropy": round(entropy / max_entropy, 4) if max_entropy > 0 else 0,
    }

    # ── Estadísticas de duración por etiqueta ─────────────────────────────────
    # .describe(percentiles=[0.25, 0.5, 0.75]) devuelve count, mean, std,
    # min, 25%, 50%, 75%, max para cada grupo. Útil para detectar outliers.
    dur_stats = (
        df[df["duration_s"] > 0]
        .groupby("label")["duration_s"]
        .describe(percentiles=[0.25, 0.5, 0.75])
        .round(3)
    )
    stats["duration_stats"] = dur_stats

    return stats


def print_eda(df: pd.DataFrame) -> None:
    """
    Imprime el resumen EDA completo en consola de forma legible.
    Secciones: resumen general, distribución por etiqueta, por familia,
    desbalance de clases y top-10 perros por número de muestras.
    """
    s = eda_summary(df)
    d = s["dataset"]
    b = s["class_balance"]
    sep = "-" * 60

    print(f"\n{sep}")
    print("  ANÁLISIS EXPLORATORIO DE DATOS (EDA)")
    print(sep)

    print(f"\n{sep}")
    print("  1. RESUMEN GENERAL DEL CORPUS")
    print(sep)
    print(f"  Archivos de audio  : {d['n_files']:,}")
    print(f"  Perros únicos      : {d['n_dogs']}")
    print(f"  Etiquetas presentes: {d['n_labels']}")
    print(f"  Duración total     : {d['total_min']:.1f} min")
    print(f"  Duración media     : {d['mean_dur_s']:.2f} s")
    print(f"  Duración mediana   : {d['median_dur_s']:.2f} s")
    print(f"  Rango duración     : [{d['min_dur_s']:.2f} s, {d['max_dur_s']:.2f} s]")

    print(f"\n{sep}")
    print("  2. DISTRIBUCIÓN POR ETIQUETA")
    print(sep)
    pl = s["per_label"]
    print(f"  {'Etiqueta':<8} {'Nombre':<28} {'N':>6} {'%':>6} {'Media(s)':>9} {'Perros':>7}")
    print(f"  {'-'*7} {'-'*27} {'-'*6} {'-'*6} {'-'*9} {'-'*7}")
    for _, row in pl.iterrows():
        print(f"  {row['label']:<8} {row['label_name']:<28} "
              f"{row['n_files']:>6,} {row['pct']:>5.1f}% "
              f"{row['mean_dur_s']:>9.2f} {row['n_dogs']:>7}")

    print(f"\n{sep}")
    print("  3. DISTRIBUCIÓN POR FAMILIA")
    print(sep)
    for _, row in s["per_family"].iterrows():
        bar = "#" * int(row["pct"] / 2)
        print(f"  {row['family']:<12} {row['n_files']:>5,}  {row['pct']:>5.1f}%  {bar}")

    print(f"\n{sep}")
    print("  4. DESBALANCE DE CLASES")
    print(sep)
    print(f"  Clase más frecuente : {b['max_class']} ({b['max_count']:,})")
    print(f"  Clase menos frecuente: {b['min_class']} ({b['min_count']:,})")
    print(f"  Ratio desbalance    : {b['imbalance_ratio']:.1f}×")
    print(f"  Entropía de clases  : {b['entropy_bits']:.3f} / {b['max_entropy_bits']:.3f} bits")
    print(f"  Entropía normalizada: {b['normalized_entropy']:.3f}  (1=equilibrio perfecto)")

    print(f"\n{sep}")
    print("  5. TOP-10 PERROS POR NÚMERO DE MUESTRAS")
    print(sep)
    for _, row in s["per_dog"].head(10).iterrows():
        print(f"  {row['dog_name']:<20} {row['n_files']:>5,} muestras  "
              f"{row['n_labels']:>2} etiquetas  {row['total_s']/60:>5.1f} min")

    print(f"\n{sep}\n")