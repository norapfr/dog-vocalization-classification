"""
dataset.py
==========
Carga la base de datos, construye el inventario y calcula todas
las estadísticas exploratorias (EDA) que se reportan en el trabajo.

Estructura esperada en disco:
    DATA_DIR/
        PERRO_FECHA/          ← p.ej. MAMAFISGON_120717
            L-S1/
                MAH00382_8.wav
                ...
            CH-N/
                ...
            S/
                ...

Funciones públicas
------------------
build_inventory(data_dir)   → pd.DataFrame con una fila por archivo
eda_summary(df)             → dict con todas las estadísticas
print_eda(df)               → imprime resumen legible en consola
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

# importación relativa-compatible con ejecución directa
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


# ─────────────────────────────────────────────────────────────
# CONSTRUCCIÓN DEL INVENTARIO
# ─────────────────────────────────────────────────────────────

def _parse_dog_folder(folder_name: str) -> tuple[str, str]:
    """
    Extrae nombre del perro y fecha de un nombre de carpeta como
    'MAMAFISGON_120717' → ('MAMAFISGON', '120717')
    Maneja nombres con varios guiones bajos tomando la última parte como fecha.
    """
    parts = folder_name.rsplit("_", 1)
    if len(parts) == 2 and re.match(r"^\d{6}$", parts[1]):
        return parts[0], parts[1]
    return folder_name, ""


def _audio_duration(path: Path) -> float:
    """Devuelve la duración en segundos de un archivo de audio; -1 si falla."""
    try:
        duration = librosa.get_duration(path=str(path))
        return round(duration, 3)
    except Exception:
        return -1.0


def build_inventory(
    data_dir: Path = DATA_DIR,
    compute_duration: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Recorre DATA_DIR y devuelve un DataFrame con una fila por archivo de audio.

    Columnas
    --------
    file_path   : Path absoluto al archivo
    dog_name    : nombre del perro (en mayúsculas)
    record_date : fecha de grabación (string DDMMYY)
    label       : código de etiqueta (L-S1, CH-N, …)
    label_name  : nombre legible
    family      : familia (Ladridos / Chillidos / Gruñidos / Fondo)
    label_int   : entero para sklearn
    duration_s  : duración en segundos (-1 si no se pudo leer)
    """
    records = []
    data_dir = Path(data_dir)

    dog_folders = sorted(
        [d for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
    )

    if verbose:
        print(f"Carpetas de perros encontradas: {len(dog_folders)}")

    for dog_folder in tqdm(dog_folders, desc="Escaneando", disable=not verbose):
        dog_name, record_date = _parse_dog_folder(dog_folder.name)

        # Iterar sobre subcarpetas de etiqueta
        for label_folder in sorted(dog_folder.iterdir()):
            if not label_folder.is_dir():
                continue
            label = label_folder.name
            if label not in LABEL_MAP:
                continue  # ignorar carpetas desconocidas

            label_name = LABEL_NAMES.get(label, label)
            family     = LABEL_FAMILIES.get(label, "Otro")
            label_int  = LABEL_MAP[label]

            for audio_file in sorted(label_folder.iterdir()):
                if audio_file.suffix.lower() not in AUDIO_EXTS:
                    continue

                duration = _audio_duration(audio_file) if compute_duration else -1.0

                records.append(
                    {
                        "file_path":   audio_file,
                        "dog_name":    dog_name,
                        "record_date": record_date,
                        "label":       label,
                        "label_name":  label_name,
                        "family":      family,
                        "label_int":   label_int,
                        "duration_s":  duration,
                    }
                )

    df = pd.DataFrame(records)

    if verbose:
        print(f"Total archivos de audio: {len(df)}")

    return df


# ─────────────────────────────────────────────────────────────
# ESTADÍSTICAS EDA
# ─────────────────────────────────────────────────────────────

def eda_summary(df: pd.DataFrame) -> dict:
    """
    Calcula y devuelve un dict con todas las estadísticas EDA:

    dataset         → totales generales
    per_label       → conteo y duración por etiqueta
    per_family      → conteo y duración por familia
    per_dog         → muestras por perro
    class_balance   → métricas de desbalance (ratio max/min, entropía)
    duration_stats  → cuartiles de duración por etiqueta
    """
    stats = {}

    # ── Totales generales ──────────────────────────────────────
    valid_dur = df[df["duration_s"] > 0]["duration_s"]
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

    # ── Por etiqueta ───────────────────────────────────────────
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

    # ── Por familia ────────────────────────────────────────────
    per_family = (
        df.groupby("family")
        .agg(n_files=("file_path", "count"), total_s=("duration_s", "sum"))
        .reset_index()
        .sort_values("n_files", ascending=False)
    )
    per_family["pct"] = (per_family["n_files"] / per_family["n_files"].sum() * 100).round(2)
    stats["per_family"] = per_family

    # ── Por perro ──────────────────────────────────────────────
    per_dog = (
        df.groupby("dog_name")
        .agg(n_files=("file_path", "count"), n_labels=("label", "nunique"),
             total_s=("duration_s", "sum"))
        .reset_index()
        .sort_values("n_files", ascending=False)
    )
    stats["per_dog"] = per_dog

    # ── Desbalance de clases ───────────────────────────────────
    counts = per_label.set_index("label")["n_files"]
    p = counts / counts.sum()
    entropy = float(-(p * np.log2(p + 1e-12)).sum())
    max_entropy = float(np.log2(len(counts)))
    stats["class_balance"] = {
        "max_class":         counts.idxmax(),
        "max_count":         int(counts.max()),
        "min_class":         counts.idxmin(),
        "min_count":         int(counts.min()),
        "imbalance_ratio":   round(float(counts.max() / counts.min()), 2),
        "entropy_bits":      round(entropy, 4),
        "max_entropy_bits":  round(max_entropy, 4),
        "normalized_entropy": round(entropy / max_entropy, 4) if max_entropy > 0 else 0,
    }

    # ── Estadísticas de duración por etiqueta ──────────────────
    dur_stats = (
        df[df["duration_s"] > 0]
        .groupby("label")["duration_s"]
        .describe(percentiles=[0.25, 0.5, 0.75])
        .round(3)
    )
    stats["duration_stats"] = dur_stats

    return stats


def print_eda(df: pd.DataFrame) -> None:
    """Imprime en consola el resumen EDA completo."""
    s = eda_summary(df)
    d = s["dataset"]
    b = s["class_balance"]

    sep = "═" * 60

    print(f"\n{sep}")
    print("  ANÁLISIS EXPLORATORIO DE DATOS (EDA)")
    print(sep)

    print(f"\n{'─'*60}")
    print("  1. RESUMEN GENERAL DEL CORPUS")
    print(f"{'─'*60}")
    print(f"  Archivos de audio  : {d['n_files']:,}")
    print(f"  Perros únicos      : {d['n_dogs']}")
    print(f"  Etiquetas presentes: {d['n_labels']}")
    print(f"  Duración total     : {d['total_min']:.1f} min")
    print(f"  Duración media     : {d['mean_dur_s']:.2f} s")
    print(f"  Duración mediana   : {d['median_dur_s']:.2f} s")
    print(f"  Rango duración     : [{d['min_dur_s']:.2f} s, {d['max_dur_s']:.2f} s]")

    print(f"\n{'─'*60}")
    print("  2. DISTRIBUCIÓN POR ETIQUETA")
    print(f"{'─'*60}")
    pl = s["per_label"]
    print(f"  {'Etiqueta':<8} {'Nombre':<28} {'N':>6} {'%':>6} {'Media(s)':>9} {'Perros':>7}")
    print(f"  {'-'*7} {'-'*27} {'-'*6} {'-'*6} {'-'*9} {'-'*7}")
    for _, row in pl.iterrows():
        print(f"  {row['label']:<8} {row['label_name']:<28} "
              f"{row['n_files']:>6,} {row['pct']:>5.1f}% "
              f"{row['mean_dur_s']:>9.2f} {row['n_dogs']:>7}")

    print(f"\n{'─'*60}")
    print("  3. DISTRIBUCIÓN POR FAMILIA")
    print(f"{'─'*60}")
    for _, row in s["per_family"].iterrows():
        bar = "█" * int(row["pct"] / 2)
        print(f"  {row['family']:<12} {row['n_files']:>5,}  {row['pct']:>5.1f}%  {bar}")

    print(f"\n{'─'*60}")
    print("  4. DESBALANCE DE CLASES")
    print(f"{'─'*60}")
    print(f"  Clase más frecuente : {b['max_class']} ({b['max_count']:,})")
    print(f"  Clase menos frecuente: {b['min_class']} ({b['min_count']:,})")
    print(f"  Ratio desbalance    : {b['imbalance_ratio']:.1f}x")
    print(f"  Entropía de clases  : {b['entropy_bits']:.3f} / {b['max_entropy_bits']:.3f} bits")
    print(f"  Entropía normalizada: {b['normalized_entropy']:.3f}  (1=perfecto equilibrio)")

    print(f"\n{'─'*60}")
    print("  5. TOP-10 PERROS POR NÚMERO DE MUESTRAS")
    print(f"{'─'*60}")
    top10 = s["per_dog"].head(10)
    for _, row in top10.iterrows():
        print(f"  {row['dog_name']:<20} {row['n_files']:>5,} muestras  "
              f"{row['n_labels']:>2} etiquetas  {row['total_s']/60:>5.1f} min")

    print(f"\n{sep}\n")
