"""
prueba3_comparacion.py  -  Comparacion final: P1/P2 vs P3
==========================================================

Lee los resumenes de las 3 pruebas y genera:
  - Tabla comparativa global (CSV + LaTeX)
  - Figura de barras agrupadas por metrica y estrategia
  - Reporte de texto con interpretacion

La comparacion responde la pregunta clave:
  "Cuanto mejoran NMI, ARI y Pureza al aplicar balanceo
   y clustering jerarquico por familia?"

Para comparar de forma justa se usa la MEDIA ponderada por N
de las metricas de P3 (porque P3 tiene una metrica por familia).

Media ponderada:
    metrica_global = sum(metrica_familia * N_familia) / N_total
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "src"))
sys.path.insert(0, str(_HERE.parent))

from config_p3 import TABLES_P3, FIGURES_P3, REPORTS_P3


def weighted_mean(resumen: pd.DataFrame, col: str) -> float:
    """
    Media ponderada de una metrica por N de cada familia.
    Convierte el rendimiento por familia a un unico numero comparable
    con las metricas globales de P1/P2.
    """
    total_n = resumen["N"].sum()
    return float((resumen[col] * resumen["N"]).sum() / total_n)


def load_p3_summary(path: Path) -> dict:
    """
    Lee el CSV de resumen de P3 y calcula media ponderada de cada metrica.
    Devuelve dict {silhouette, nmi, ari, purity}.
    """
    df = pd.read_csv(path)
    return {
        "silhouette": weighted_mean(df, "Silhouette"),
        "nmi":        weighted_mean(df, "NMI"),
        "ari":        weighted_mean(df, "ARI"),
        "purity":     weighted_mean(df, "Pureza"),
        "_df":        df,   # guardamos el df completo para la tabla detallada
    }


def fig_comparison_p3(all_metrics: dict) -> None:
    """
    Barras agrupadas: P1-MFCC, P2-HuBERT, P3-MFCC, P3-HuBERT para cada metrica.

    Esta es la figura central de la Prueba 3: muestra de un vistazo
    cuanto mejoran (o no) las estrategias de balanceo y clustering jerarquico.
    """
    metric_keys  = ["silhouette", "nmi", "ari", "purity"]
    metric_names = ["Silhouette", "NMI", "ARI", "Pureza"]

    labels_exp = list(all_metrics.keys())
    colors = {
        "P1 MFCC (global)":    "#4C72B0",
        "P2 HuBERT (global)":  "#DD8452",
        "P3 MFCC (familia)":   "#55A868",
        "P3 HuBERT (familia)": "#C44E52",
    }

    x     = np.arange(len(metric_keys))
    width = 0.18
    n_exp = len(labels_exp)

    fig, ax = plt.subplots(figsize=(13, 6))

    for i, (exp_name, metrics) in enumerate(all_metrics.items()):
        offset = (i - n_exp / 2 + 0.5) * width
        vals   = [metrics[k] for k in metric_keys]
        bars   = ax.bar(
            x + offset, vals, width,
            label=exp_name,
            color=colors.get(exp_name, f"C{i}"),
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.008,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=7,
                color=colors.get(exp_name, "black"),
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=11)
    ax.set_ylabel("Valor de la metrica")
    ax.set_ylim(0, 1.15)
    ax.set_title("Comparacion P1/P2 (global) vs P3 (balanceo + familia)")
    ax.legend(fontsize=9, loc="upper right")
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.3)

    out = FIGURES_P3 / "p3_comparacion_global.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Figura: {out}")


def main():
    print("\n" + "=" * 60)
    print("  PRUEBA 3 - COMPARACION FINAL P1/P2 vs P3")
    print("=" * 60)

    # ---- Metricas P1 y P2 (hardcodeadas del README) -------------------------
    # Se leen directamente de los valores reportados en el README
    # para no depender de que los archivos .npy de P1/P2 esten accesibles
    # desde la carpeta prueba3/.
    # Si quieres leerlos dinamicamente, descomenta el bloque alternativo abajo.
    metrics_p1 = {"silhouette": 0.0666, "nmi": 0.0864, "ari": 0.0599, "purity": 0.4584}
    metrics_p2 = {"silhouette": 0.1351, "nmi": 0.0312, "ari": 0.0255, "purity": 0.4415}

    # Alternativa dinamica (descomentar si los .npy estan disponibles):
    # import sys; sys.path.insert(0, str(_HERE.parent / "src"))
    # from config import PROC_DATA_DIR
    # metrics_p1 = np.load(PROC_DATA_DIR/"metrics_mfcc.npy",  allow_pickle=True)[0]
    # metrics_p2 = np.load(PROC_DATA_DIR/"metrics_hubert.npy",allow_pickle=True)[0]

    # ---- Metricas P3 (leer CSVs generados por prueba3_mfcc y prueba3_hubert) -
    path_p3_mfcc   = TABLES_P3 / "p3_mfcc_resumen.csv"
    path_p3_hubert = TABLES_P3 / "p3_hubert_resumen.csv"

    if not path_p3_mfcc.exists() or not path_p3_hubert.exists():
        print("[X] No se encontraron los resumenes de P3.")
        print("    Ejecuta primero: prueba3_mfcc.py y prueba3_hubert.py")
        return

    m_p3_mfcc   = load_p3_summary(path_p3_mfcc)
    m_p3_hubert = load_p3_summary(path_p3_hubert)

    # ---- Tabla comparativa global -------------------------------------------
    all_metrics = {
        "P1 MFCC (global)":    metrics_p1,
        "P2 HuBERT (global)":  metrics_p2,
        "P3 MFCC (familia)":   m_p3_mfcc,
        "P3 HuBERT (familia)": m_p3_hubert,
    }

    rows = []
    for exp, m in all_metrics.items():
        rows.append({
            "Experimento": exp,
            "Silhouette":  round(m["silhouette"], 4),
            "NMI":         round(m["nmi"],        4),
            "ARI":         round(m["ari"],         4),
            "Pureza":      round(m["purity"],      4),
        })
    tabla = pd.DataFrame(rows)
    print("\n  Comparacion global (P3 = media ponderada por familia):")
    print(tabla.to_string(index=False))
    tabla.to_csv(TABLES_P3 / "p3_comparacion_global.csv", index=False)

    # ---- Tabla detallada por familia ----------------------------------------
    print("\n  Detalle P3 MFCC por familia:")
    print(m_p3_mfcc["_df"].to_string(index=False))
    print("\n  Detalle P3 HuBERT por familia:")
    print(m_p3_hubert["_df"].to_string(index=False))

    # ---- LaTeX --------------------------------------------------------------
    latex_path = TABLES_P3 / "p3_comparacion_global.tex"
    with open(latex_path, "w", encoding="utf-8") as f:
        f.write("% Tabla comparativa P1/P2 vs P3\n\n")
        f.write("\\begin{table}[h]\n\\centering\n")
        f.write("\\caption{Comparacion de metricas: estrategia global (P1/P2) "
                "vs. balanceo y clustering por familia (P3). "
                "Los valores de P3 son medias ponderadas por N de familia.}\n")
        f.write("\\label{tab:p3_comparacion}\n")
        f.write("\\begin{tabular}{lcccc}\n\\toprule\n")
        f.write("\\textbf{Experimento} & \\textbf{Silhouette} & "
                "\\textbf{NMI} & \\textbf{ARI} & \\textbf{Pureza} \\\\\n")
        f.write("\\midrule\n")
        for _, row in tabla.iterrows():
            f.write(f"{row['Experimento']} & {row['Silhouette']} & "
                    f"{row['NMI']} & {row['ARI']} & {row['Pureza']} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    print(f"\n  LaTeX: {latex_path}")

    # ---- Figura -------------------------------------------------------------
    fig_comparison_p3(all_metrics)

    # ---- Reporte de interpretacion ------------------------------------------
    rpt = REPORTS_P3 / "p3_comparacion_final.txt"
    with open(rpt, "w", encoding="utf-8") as f:
        f.write("COMPARACION FINAL: P1/P2 (global) vs P3 (balanceo+familia)\n")
        f.write("=" * 60 + "\n\n")
        f.write(tabla.to_string(index=False))
        f.write("\n\nInterpretacion\n" + "-" * 40 + "\n")

        # Calcular mejoras de P3 respecto a P1/P2
        for metrica in ["nmi", "ari", "purity"]:
            m_key = metrica.upper() if metrica != "purity" else "Pureza"
            p1v = metrics_p1[metrica]
            p3m = m_p3_mfcc[metrica]
            p3h = m_p3_hubert[metrica]
            mejora_mfcc   = (p3m - p1v) / (p1v + 1e-9) * 100
            mejora_hubert = (p3h - metrics_p2[metrica]) / (metrics_p2[metrica] + 1e-9) * 100
            f.write(f"\n{m_key}:\n")
            f.write(f"  P1 MFCC  {p1v:.4f} -> P3 MFCC  {p3m:.4f}  "
                    f"({'+'if mejora_mfcc>=0 else ''}{mejora_mfcc:.1f}%)\n")
            f.write(f"  P2 HuBERT {metrics_p2[metrica]:.4f} -> P3 HuBERT {p3h:.4f}  "
                    f"({'+'if mejora_hubert>=0 else ''}{mejora_hubert:.1f}%)\n")

        f.write("\n\nVocabularios por familia (P3)\n" + "-" * 40 + "\n")
        for fname, path in [("MFCC", path_p3_mfcc), ("HuBERT", path_p3_hubert)]:
            df_res = pd.read_csv(path)
            f.write(f"\n{fname}:\n")
            f.write(df_res.to_string(index=False) + "\n")

    print(f"  Reporte: {rpt}")
    print("\n  Comparacion Prueba 3 finalizada.\n")


if __name__ == "__main__":
    main()
