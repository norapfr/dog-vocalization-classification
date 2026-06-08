"""
04_comparacion.py  —  Comparación final MFCC vs HuBERT
=======================================================

OBJETIVO
---------
Agregar los resultados de las dos pruebas y responder la pregunta central
del trabajo: ¿Qué representación —MFCC clásico o embedding HuBERT profundo—
produce un vocabulario más coherente de vocalizaciones caninas?

METODOLOGÍA DE COMPARACIÓN
----------------------------
Comparamos en 4 métricas sobre el mismo conjunto de datos y el mismo
algoritmo de clustering (K-Means, K=7, random_state=42):

  Métrica         Tipo      Qué mide
  ─────────────── ───────── ──────────────────────────────────────────────
  Silhouette      Interna   Cohesión interna y separación entre clusters
                            sin usar etiquetas reales
  NMI             Externa   Información mutua normalizada entre clusters
                            predichos y etiquetas reales [0,1]
  ARI             Externa   Acuerdo con etiquetas reales corregido por azar
                            [-1,1]; 0=aleatorio, 1=perfecto
  Pureza          Externa   Fracción de muestras de la clase dominante
                            en cada cluster (promediada)

Al usar las mismas métricas, el mismo K y el mismo algoritmo, la única
fuente de variación es la representación de entrada.
Esto permite una comparación justa y reproducible (diseño experimental
de variable única: "tipo de features").

SALIDAS
-------
  results/tables/comparacion_final.csv    ← tabla en CSV
  results/tables/comparacion_final.tex    ← tabla lista para pegar en LaTeX
  results/figures/comparacion_mfcc_vs_hubert.png
  results/reports/comparacion_final.txt   ← interpretación en texto plano

USO
----
    python 04_comparacion.py
    (requiere haber ejecutado antes 02_prueba_mfcc.py y 03_prueba_hubert.py)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from config      import PROC_DATA_DIR, TABLES_DIR, REPORTS_DIR
from clustering  import results_table, print_results
from visualization import fig_comparison_bars


def main() -> None:

    print("\n" + "═" * 60)
    print("  PASO 4 — COMPARACIÓN FINAL")
    print("═" * 60)

    # ── [1] Cargar métricas de ambas pruebas ──────────────────────────────────
    # Las métricas se guardaron con np.save(..., allow_pickle=True) en formato
    # de array-of-dicts. np.load con allow_pickle=True recupera el dict original.
    # [0] porque guardamos np.array([metrics], dtype=object) → array de 1 elemento.
    mfcc_path   = PROC_DATA_DIR / "metrics_mfcc.npy"
    hubert_path = PROC_DATA_DIR / "metrics_hubert.npy"

    if not mfcc_path.exists() or not hubert_path.exists():
        print("❌ No se encontraron métricas. Ejecuta primero 02_prueba_mfcc.py y 03_prueba_hubert.py")
        return

    metrics_mfcc   = np.load(mfcc_path,   allow_pickle=True)[0]
    metrics_hubert = np.load(hubert_path, allow_pickle=True)[0]

    # ── [2] Cargar vocabularios ───────────────────────────────────────────────
    # Los vocabularios se guardaron como CSV por cada prueba.
    # Los reconstruimos como dicts {cluster_id: {dominant_label, purity, size}}
    # para poder imprimirlos con print_results().
    vocab_mfcc_df   = pd.read_csv(TABLES_DIR / "vocab_mfcc.csv")
    vocab_hubert_df = pd.read_csv(TABLES_DIR / "vocab_hubert.csv")

    def df_to_vocab(df: pd.DataFrame) -> dict:
        """Convierte el CSV de vocabulario al dict que espera print_results()."""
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

    # ── [3] Resumen en consola ────────────────────────────────────────────────
    # print_results() formatea la tabla comparativa al estilo de un paper
    # científico, con los vocabularios de ambas pruebas lado a lado.
    print_results(metrics_mfcc, metrics_hubert, vocab_mfcc, vocab_hubert)

    # ── [4] Tabla resumen ─────────────────────────────────────────────────────
    # results_table() devuelve un DataFrame con columnas:
    # Métrica | MFCC | HuBERT | Mejor
    table = results_table(metrics_mfcc, metrics_hubert)
    print("\n  Tabla resumen:")
    print(table.to_string(index=False))

    # Guardar en CSV (para Excel, pandas, etc.)
    table.to_csv(TABLES_DIR / "comparacion_final.csv", index=False)

    # ── [5] Exportar tabla a LaTeX ────────────────────────────────────────────
    # Generamos el código LaTeX manualmente (más control sobre el formato
    # que el to_latex() de pandas, que a veces produce código no compilable).
    # Esta tabla se puede pegar directamente en el documento del TFG.
    latex_path = TABLES_DIR / "comparacion_final.tex"
    with open(latex_path, "w", encoding="utf-8") as f:
        f.write("% Tabla comparativa MFCC vs HuBERT\n")
        f.write("% Generada automáticamente por 04_comparacion.py\n\n")
        f.write("\\begin{table}[h]\n")
        f.write("\\centering\n")
        f.write(
            "\\caption{Comparación de métricas de clustering entre "
            "la representación MFCC y los embeddings HuBERT "
            "sobre el corpus CICESE-UT3 con $K=7$ clusters.}\n"
        )
        f.write("\\label{tab:comparacion}\n")
        f.write("\\begin{tabular}{lccc}\n")
        f.write("\\toprule\n")
        f.write(
            "\\textbf{Métrica} & \\textbf{MFCC} & "
            "\\textbf{HuBERT} & \\textbf{Mejor} \\\\\n"
        )
        f.write("\\midrule\n")
        for _, row in table.iterrows():
            # Poner en negrita el método ganador en la columna "Mejor"
            mejor_latex = (
                "\\textbf{MFCC}"   if row["Mejor"] == "MFCC"
                else "\\textbf{HuBERT}"
            )
            f.write(
                f"{row['Métrica']} & {row['MFCC']} & {row['HuBERT']} "
                f"& {mejor_latex} \\\\\n"
            )
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    print(f"\n  ✓ LaTeX guardado: {latex_path}")

    # ── [6] Figura de barras comparativa ─────────────────────────────────────
    # Gráfico de barras agrupadas: para cada métrica, una barra MFCC y otra HuBERT.
    # Permite ver de un vistazo en qué métricas gana cada representación.
    fig_comparison_bars(metrics_mfcc, metrics_hubert)

    # ── [7] Reporte de texto con interpretación ───────────────────────────────
    # Generamos un resumen legible con interpretación automática de los resultados.
    # Este texto puede servir como borrador para la sección de resultados del TFG.
    report_path = REPORTS_DIR / "comparacion_final.txt"
    with open(report_path, "w", encoding="utf-8") as f:

        f.write("COMPARACIÓN FINAL: MFCC vs HuBERT\n")
        f.write("=" * 50 + "\n\n")

        # Tabla numérica
        for _, row in table.iterrows():
            f.write(
                f"{row['Métrica']:<14} MFCC={row['MFCC']}  "
                f"HuBERT={row['HuBERT']}  → {row['Mejor']}\n"
            )

        f.write("\nInterpretación\n")
        f.write("-" * 30 + "\n")

        # Determinar el método ganador global (mayoría de métricas)
        best_method = table["Mejor"].value_counts().idxmax()
        f.write(
            f"En la mayoría de métricas el método ganador es: {best_method}\n\n"
        )

        # Interpretación métrica a métrica
        for key, label, interp in [
            (
                "silhouette", "Silhouette",
                "Mide si los clusters están bien separados internamente "
                "sin usar etiquetas reales. "
                "Valores > 0.5 indican estructura clara; < 0.2, solapamiento."
            ),
            (
                "nmi", "NMI",
                "Mide cuánta información comparten los clusters predichos "
                "con las etiquetas reales. "
                "0 = independencia total; 1 = coincidencia perfecta."
            ),
            (
                "ari", "ARI",
                "Acuerdo con las etiquetas reales corregido por azar. "
                "0 = aleatorio; 1 = perfecto. "
                "Métrica más conservadora que NMI."
            ),
            (
                "purity", "Pureza",
                "Fracción de muestras correctamente asignadas al cluster "
                "con su etiqueta dominante. "
                "Sensible al número de clusters (más K → más pureza)."
            ),
        ]:
            m    = metrics_mfcc[key]
            h    = metrics_hubert[key]
            diff = abs(h - m)
            winner = "HuBERT" if h > m else "MFCC"

            f.write(f"\n{label}\n")
            f.write(f"  {interp}\n")
            f.write(f"  MFCC: {m:.4f}   HuBERT: {h:.4f}\n")
            f.write(f"  Diferencia: {diff:.4f} a favor de {winner}\n")

        # Interpretación del vocabulario
        f.write("\n\nVocabulario MFCC\n")
        f.write("-" * 30 + "\n")
        for cid, info in sorted(vocab_mfcc.items()):
            f.write(
                f"  C{cid}: '{info['dominant_label']}'  "
                f"pureza={info['purity']:.2f}  N={info['size']}\n"
            )

        f.write("\nVocabulario HuBERT\n")
        f.write("-" * 30 + "\n")
        for cid, info in sorted(vocab_hubert.items()):
            f.write(
                f"  C{cid}: '{info['dominant_label']}'  "
                f"pureza={info['purity']:.2f}  N={info['size']}\n"
            )

        # Análisis de cobertura del vocabulario:
        # ¿cuántas etiquetas distintas aparecen como dominantes?
        labels_mfcc   = {v["dominant_label"] for v in vocab_mfcc.values()}
        labels_hubert = {v["dominant_label"] for v in vocab_hubert.values()}

        f.write(f"\nEtiquetas cubiertas por MFCC   : {sorted(labels_mfcc)}\n")
        f.write(f"Etiquetas cubiertas por HuBERT : {sorted(labels_hubert)}\n")

        only_mfcc   = labels_mfcc   - labels_hubert
        only_hubert = labels_hubert - labels_mfcc
        shared      = labels_mfcc   & labels_hubert

        if only_mfcc:
            f.write(
                f"\nEtiquetas solo en MFCC (no capturadas por HuBERT): "
                f"{sorted(only_mfcc)}\n"
            )
        if only_hubert:
            f.write(
                f"Etiquetas solo en HuBERT (no capturadas por MFCC): "
                f"{sorted(only_hubert)}\n"
            )
        f.write(f"Etiquetas compartidas: {sorted(shared)}\n")

    print(f"  ✓ Reporte guardado: {report_path}")
    print("\n✓ Comparación finalizada.\n")


if __name__ == "__main__":
    main()