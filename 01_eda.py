"""
01_eda.py — Análisis Exploratorio de Datos
==========================================
Genera todas las estadísticas descriptivas y figuras EDA del trabajo.

Uso:
    python 01_eda.py --data_dir /ruta/vocab_animales [--no_duration]

Salidas (en results/)
---------------------
  figures/01_label_distribution.png
  figures/02_family_pie.png
  figures/03_duration_boxplot.png
  figures/04_heatmap_dog_label.png
  figures/05_waveform_gallery.png
  figures/06_spectrogram_gallery.png
  tables/eda_per_label.csv
  tables/eda_per_dog.csv
  tables/eda_duration_stats.csv
  reports/eda_summary.txt
"""

import argparse
import sys
from pathlib import Path

# Permite ejecutar desde la raíz del proyecto
sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import DATA_DIR, TABLES_DIR, REPORTS_DIR
from dataset import build_inventory, eda_summary, print_eda
from visualization import (
    fig_label_distribution,
    fig_family_pie,
    fig_duration_boxplot,
    fig_samples_per_dog_heatmap,
    fig_waveform_gallery,
    fig_spectrogram_gallery,
)


def main(data_dir: Path, compute_duration: bool = True) -> None:

    print("\n" + "-" * 60)
    print("  PASO 1 — ANÁLISIS EXPLORATORIO DE DATOS")
    print("-" * 60)

    # ── Inventario ────────────────────────────────────────────
    print("\n[1/3] Construyendo inventario de archivos…")
    df = build_inventory(data_dir, compute_duration=compute_duration)

    if df.empty:
        print("❌ No se encontraron archivos. Verifica --data_dir.")
        return

    # ── Estadísticas y consola ─────────────────────────────────
    print("\n[2/3] Calculando estadísticas…")
    print_eda(df)
    stats = eda_summary(df)

    # Guardar tablas CSV
    stats["per_label"].to_csv(TABLES_DIR / "eda_per_label.csv", index=False)
    stats["per_dog"].to_csv(TABLES_DIR / "eda_per_dog.csv", index=False)
    if compute_duration:
        stats["duration_stats"].to_csv(TABLES_DIR / "eda_duration_stats.csv")

    # Guardar reporte de texto
    report_path = REPORTS_DIR / "eda_summary.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        d = stats["dataset"]
        b = stats["class_balance"]
        f.write("RESUMEN EDA — Corpus de Vocalizaciones Caninas\n")
        f.write("-" * 50 + "\n\n")
        f.write(f"Archivos totales      : {d['n_files']:,}\n")
        f.write(f"Perros únicos         : {d['n_dogs']}\n")
        f.write(f"Etiquetas presentes   : {d['n_labels']}\n")
        f.write(f"Duración total        : {d['total_min']:.1f} min\n")
        f.write(f"Duración media        : {d['mean_dur_s']:.3f} s\n")
        f.write(f"Ratio desbalance      : {b['imbalance_ratio']}x\n")
        f.write(f"Entropía normalizada  : {b['normalized_entropy']}\n\n")
        f.write("Distribución por etiqueta:\n")
        for _, row in stats["per_label"].iterrows():
            f.write(f"  {row['label']:<8} {row['n_files']:>5,}  {row['pct']:>5.1f}%\n")
    print(f"  ✓ Reporte guardado: {report_path}")

    # ── Figuras ───────────────────────────────────────────────
    print("\n[3/3] Generando figuras…")
    fig_label_distribution(df)
    fig_family_pie(df)

    if compute_duration:
        fig_duration_boxplot(df)

    fig_samples_per_dog_heatmap(df)
    fig_waveform_gallery(df)
    fig_spectrogram_gallery(df)

    print("\n✓ EDA completado.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EDA — Vocalizaciones caninas")
    parser.add_argument("--data_dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--no_duration", action="store_true",
        help="Omitir cálculo de duración (más rápido para corpus grandes)",
    )
    args = parser.parse_args()
    main(args.data_dir, compute_duration=not args.no_duration)
