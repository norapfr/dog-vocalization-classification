"""
01_eda.py  —  Análisis Exploratorio de Datos
============================================

OBJETIVO
---------
Primer paso del flujo experimental: conocer el corpus antes de modelarlo.
El EDA responde preguntas como:
  - ¿Cuántos archivos hay? ¿Cuántos perros? ¿Cuántas etiquetas?
  - ¿Está el corpus equilibrado o hay clases dominantes?
  - ¿Cuánto duran los segmentos? ¿Hay outliers?
  - ¿Se parecen los ladridos de distintos perros a nivel espectral?

Estas respuestas justifican decisiones de diseño:
  - N_CLUSTERS=7 (clases activas con N≥50)
  - MAX_DURATION=5s (cubre el P95 de duraciones)
  - EXCLUDE_LABELS={"S"} (48% del corpus, no es vocalización)
  - Uso de métricas externas en lugar de accuracy (desbalance severo: 1385×)

USO
----
    python 01_eda.py
    python 01_eda.py --data_dir "C:/ruta/a/vocab_animales"
    python 01_eda.py --no_duration    (más rápido, omite calcular duración)

SALIDAS
-------
  results/figures/01_label_distribution.png
  results/figures/02_family_pie.png
  results/figures/03_duration_boxplot.png
  results/figures/04_heatmap_dog_label.png
  results/figures/05_waveform_gallery.png
  results/figures/06_spectrogram_gallery.png
  results/tables/eda_per_label.csv
  results/tables/eda_per_dog.csv
  results/tables/eda_duration_stats.csv
  results/reports/eda_summary.txt
"""

import argparse
import sys
from pathlib import Path

# ── Ajuste de sys.path ────────────────────────────────────────────────────────
# sys.path es la lista de directorios donde Python busca módulos al hacer import.
# Si este script está en src/ y lo ejecutamos desde src/, Python ya lo encuentra.
# Si lo ejecutamos desde la raíz del proyecto, necesitamos añadir src/ al path.
_THIS_FILE = Path(__file__).resolve()
_THIS_DIR  = _THIS_FILE.parent

if not (_THIS_DIR / "config.py").exists():
    _src = _THIS_DIR / "src"
    if _src.exists():
        sys.path.insert(0, str(_src))
    else:
        print("ERROR: No se encontró config.py ni la carpeta src/")
        print(f"  Directorio actual: {_THIS_DIR}")
        sys.exit(1)
else:
    sys.path.insert(0, str(_THIS_DIR))

# ── Imports del proyecto ──────────────────────────────────────────────────────
from config import DATA_DIR, TABLES_DIR, REPORTS_DIR
from dataset import build_inventory, eda_summary, print_eda
from visualization import (
    fig_label_distribution,   # barras: N segmentos por etiqueta
    fig_family_pie,            # pastel: proporción por familia
    fig_duration_boxplot,      # boxplot: distribución de duraciones
    fig_samples_per_dog_heatmap,  # heatmap: perro × etiqueta
    fig_waveform_gallery,      # galería de formas de onda
    fig_spectrogram_gallery,   # galería de espectrogramas Mel
)


def main(data_dir: Path, compute_duration: bool = True) -> None:

    print("\n" + "-" * 60)
    print("  PASO 1 — ANÁLISIS EXPLORATORIO DE DATOS")
    print("-" * 60)

    # ── Verificar que la carpeta del corpus existe ────────────────────────────
    # Comprobación temprana: mejor fallar con un mensaje claro que con un
    # FileNotFoundError críptico más adelante en build_inventory().
    if not data_dir.exists():
        print(f"\n  ERROR: No se encontró la carpeta de datos:")
        print(f"    {data_dir.resolve()}")
        print()
        print("  Soluciones:")
        print("  1) Pasa la ruta explícitamente:")
        print('       python 01_eda.py --data_dir "C:/ruta/a/vocab_animales"')
        print()
        print("  2) O edita DATA_DIR en config.py.")
        sys.exit(1)

    print(f"\n  Carpeta de datos: {data_dir.resolve()}")

    # ── [1/3] Construir inventario ────────────────────────────────────────────
    # build_inventory escanea el corpus y devuelve un DataFrame con una fila
    # por archivo de audio. Con compute_duration=True calcula también la
    # duración de cada WAV (tarda ~1-2 min para 20000 archivos).
    print("\n[1/3] Construyendo inventario de archivos…")
    df = build_inventory(data_dir, compute_duration=compute_duration)

    if df.empty:
        print("\n  ERROR: No se encontraron archivos de audio.")
        print("  Comprueba que la estructura sea: vocab_animales/PERRO_FECHA/ETIQUETA/*.wav")
        sys.exit(1)

    # ── [2/3] Estadísticas ────────────────────────────────────────────────────
    print("\n[2/3] Calculando estadísticas…")
    print_eda(df)   # imprime resumen completo en consola
    stats = eda_summary(df)

    # Guardar tablas CSV para referencia y para el informe del TFG
    # to_csv con index=False: no incluir el índice de pandas en el CSV
    stats["per_label"].to_csv(TABLES_DIR / "eda_per_label.csv", index=False)
    stats["per_dog"].to_csv(TABLES_DIR   / "eda_per_dog.csv",   index=False)
    if compute_duration and "duration_stats" in stats:
        # duration_stats tiene índice (label) que sí queremos guardar
        stats["duration_stats"].to_csv(TABLES_DIR / "eda_duration_stats.csv")
    print(f"  Tablas CSV guardadas en: {TABLES_DIR}")

    # Guardar reporte de texto plano
    # Útil para incluir en el apéndice del TFG o para revisión rápida
    report_path = REPORTS_DIR / "eda_summary.txt"
    d = stats["dataset"]
    b = stats["class_balance"]
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("RESUMEN EDA — Corpus Vocalizaciones Caninas CICESE-UT3\n")
        f.write("-" * 52 + "\n\n")
        f.write(f"Archivos totales      : {d['n_files']:,}\n")
        f.write(f"Perros únicos         : {d['n_dogs']}\n")
        f.write(f"Etiquetas presentes   : {d['n_labels']}\n")
        f.write(f"Duración total        : {d['total_min']:.1f} min\n")
        f.write(f"Duración media        : {d['mean_dur_s']:.3f} s\n")
        f.write(f"Duración mediana      : {d['median_dur_s']:.3f} s\n")
        f.write(f"Ratio de desbalance   : {b['imbalance_ratio']}×\n")
        f.write(f"Entropía normalizada  : {b['normalized_entropy']}\n\n")
        f.write("Distribución por etiqueta:\n")
        for _, row in stats["per_label"].iterrows():
            f.write(f"  {row['label']:<8} {row['n_files']:>5,}  {row['pct']:>5.1f}%\n")
    print(f"  Reporte guardado: {report_path}")

    # ── [3/3] Figuras ─────────────────────────────────────────────────────────
    # Cada función fig_*() guarda automáticamente la imagen en results/figures/.
    print("\n[3/3] Generando figuras…")

    # Fig 1: Distribución de segmentos por etiqueta (barras coloreadas por familia)
    # Justifica visualmente el desbalance y los N de cada clase
    fig_label_distribution(df)

    # Fig 2: Pastel de familias (Ladridos/Chillidos/Gruñidos/Fondo)
    # Muestra que los ladridos son el 89% de las vocalizaciones reales
    fig_family_pie(df)

    # Fig 3: Boxplot de duraciones por etiqueta
    # Muestra que L-P tiene menor varianza (patrón estereotipado)
    # y S tiene outliers extremos (hasta 68 s de ruido continuo)
    if compute_duration:
        fig_duration_boxplot(df)

    # Fig 4: Heatmap sujeto × etiqueta (top-25 perros)
    # Permite detectar si hay perros con pocas etiquetas (sesgo de sujeto)
    fig_samples_per_dog_heatmap(df)

    # Fig 5: Galería de formas de onda (una por etiqueta)
    # Muestra diferencias temporales: ladridos impulsivos vs chillidos continuos
    fig_waveform_gallery(df)

    # Fig 6: Galería de espectrogramas Mel
    # Muestra diferencias espectrales: fundamental para motivar el uso de MFCCs
    # L-S1/L-S2: energía en bandas bajas/medias con armónicos
    # CH-N/CH-P: energía en bandas medias-altas (tonos más agudos)
    # GR-N/GR-P: energía en bandas bajas (textura fricativa)
    # S: energía distribuida homogéneamente (ruido de banda ancha)
    fig_spectrogram_gallery(df)

    print("\n" + "-" * 60)
    print("  EDA completado correctamente.")
    print("-" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="EDA del corpus de vocalizaciones caninas CICESE-UT3"
    )
    parser.add_argument(
        "--data_dir", type=Path, default=DATA_DIR,
        help=(
            "Ruta a la carpeta raíz del corpus. "
            f"Por defecto: {DATA_DIR}"
        ),
    )
    parser.add_argument(
        "--no_duration", action="store_true",
        help=(
            "Omite el cálculo de duración de cada archivo. "
            "Más rápido pero no genera la figura de boxplot de duraciones."
        ),
    )
    args = parser.parse_args()
    main(args.data_dir, compute_duration=not args.no_duration)