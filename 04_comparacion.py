"""
04_comparacion.py — Comparación final MFCC vs HuBERT
=====================================================
Lee los resultados de las pruebas anteriores y genera:
  - Figura de barras comparativa
  - Tabla resumen en CSV y formato LaTeX
  - Reporte de texto con interpretación

Uso:
    python 04_comparacion.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import PROC_DATA_DIR, TABLES_DIR, REPORTS_DIR
from clustering import results_table, print_results
from visualization import fig_comparison_bars


def main() -> None:

    print("\n" + "═" * 60)
    print("  PASO 4 — COMPARACIÓN FINAL")
    print("═" * 60)

    # ── Cargar métricas ───────────────────────────────────────
    mfcc_path   = PROC_DATA_DIR / "metrics_mfcc.npy"
    hubert_path = PROC_DATA_DIR / "metrics_hubert.npy"

    if not mfcc_path.exists() or not hubert_path.exists():
        print("❌ No se encontraron métricas. Ejecuta primero 02 y 03.")
        return

    metrics_mfcc   = np.load(mfcc_path,   allow_pickle=True)[0]
    metrics_hubert = np.load(hubert_path, allow_pickle=True)[0]

    # ── Cargar vocabularios ───────────────────────────────────
    vocab_mfcc_df   = pd.read_csv(TABLES_DIR / "vocab_mfcc.csv")
    vocab_hubert_df = pd.read_csv(TABLES_DIR / "vocab_hubert.csv")

    def df_to_vocab(df: pd.DataFrame) -> dict:
        vocab = {}
        for _, row in df.iterrows():
            vocab[int(row["cluster"])] = {
                "dominant_label": row["dominant_label"],
                "purity":         row["purity"],
                "size":           row["size"],
            }
        return vocab

    vocab_mfcc   = df_to_vocab(vocab_mfcc_df)
    vocab_hubert = df_to_vocab(vocab_hubert_df)

    # ── Consola ───────────────────────────────────────────────
    print_results(metrics_mfcc, metrics_hubert, vocab_mfcc, vocab_hubert)

    # ── Tabla resumen ─────────────────────────────────────────
    table = results_table(metrics_mfcc, metrics_hubert)
    print("\n  Tabla resumen:")
    print(table.to_string(index=False))

    # CSV
    table.to_csv(TABLES_DIR / "comparacion_final.csv", index=False)

    # LaTeX
    latex_path = TABLES_DIR / "comparacion_final.tex"
    with open(latex_path, "w", encoding="utf-8") as f:
        f.write("% Tabla comparativa MFCC vs HuBERT\n")
        f.write("\\begin{table}[h]\n")
        f.write("\\centering\n")
        f.write("\\caption{Comparación de métricas de clustering entre "
                "la representación MFCC y los embeddings HuBERT.}\n")
        f.write("\\label{tab:comparacion}\n")
        f.write("\\begin{tabular}{lccc}\n")
        f.write("\\toprule\n")
        f.write("\\textbf{Métrica} & \\textbf{MFCC} & "
                "\\textbf{HuBERT} & \\textbf{Mejor} \\\\\n")
        f.write("\\midrule\n")
        for _, row in table.iterrows():
            mejor_latex = (
                "\\textbf{MFCC}" if row["Mejor"] == "MFCC"
                else "\\textbf{HuBERT}"
            )
            f.write(f"{row['Métrica']} & {row['MFCC']} & {row['HuBERT']} "
                    f"& {mejor_latex} \\\\\n")
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    print(f"\n  ✓ LaTeX guardado: {latex_path}")

    # ── Figura ────────────────────────────────────────────────
    fig_comparison_bars(metrics_mfcc, metrics_hubert)

    # ── Reporte de texto ─────────────────────────────────────
    report_path = REPORTS_DIR / "comparacion_final.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("COMPARACIÓN FINAL: MFCC vs HuBERT\n")
        f.write("=" * 50 + "\n\n")

        for _, row in table.iterrows():
            f.write(f"{row['Métrica']:<14} MFCC={row['MFCC']}  "
                    f"HuBERT={row['HuBERT']}  → {row['Mejor']}\n")

        f.write("\nInterpretación\n")
        f.write("-" * 30 + "\n")

        best_method = table["Mejor"].value_counts().idxmax()
        f.write(f"En la mayoría de métricas el método ganador es: {best_method}\n\n")

        for key, label, interp in [
            ("silhouette", "Silhouette",
             "Mide si los clusters están bien separados internamente. "
             "Valores > 0.5 indican estructura clara."),
            ("nmi", "NMI",
             "Mide cuánta información comparten los clusters predichos "
             "con las etiquetas reales. 1 = perfecto."),
            ("ari", "ARI",
             "Acuerdo con las etiquetas reales corregido por azar. "
             "0 = aleatorio, 1 = perfecto."),
            ("purity", "Pureza",
             "Fracción de muestras correctamente asignadas al cluster "
             "con su etiqueta dominante."),
        ]:
            m = metrics_mfcc[key]
            h = metrics_hubert[key]
            f.write(f"\n{label}\n")
            f.write(f"  {interp}\n")
            f.write(f"  MFCC: {m:.4f}   HuBERT: {h:.4f}\n")
            diff = abs(h - m)
            winner = "HuBERT" if h > m else "MFCC"
            f.write(f"  Diferencia: {diff:.4f} a favor de {winner}\n")

    print(f"  ✓ Reporte guardado: {report_path}")
    print("\n✓ Comparación finalizada.\n")


if __name__ == "__main__":
    main()
