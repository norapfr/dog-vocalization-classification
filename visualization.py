"""
visualization.py  —  Todas las figuras del proyecto
====================================================

ORGANIZACIÓN DEL MÓDULO
-------------------------
Dos bloques de funciones:

  BLOQUE A — Figuras EDA (llamadas desde 01_eda.py)
    fig_label_distribution     → barras: N segmentos por etiqueta
    fig_family_pie             → pastel: proporción por familia
    fig_duration_boxplot       → boxplot: distribución de duraciones
    fig_samples_per_dog_heatmap→ heatmap: perro × etiqueta
    fig_waveform_gallery       → galería de formas de onda
    fig_spectrogram_gallery    → galería de espectrogramas Mel

  BLOQUE B — Figuras de clustering (llamadas desde 02, 03, 04)
    fig_elbow                  → curva del codo (inercia vs K)
    fig_silhouette_bars        → barras Silhouette vs K
    fig_tsne                   → proyección t-SNE 2D
    fig_confusion_heatmap      → heatmap cluster vs etiqueta real
    fig_vocabulary_table       → tabla resumen del vocabulario
    fig_comparison_bars        → barras comparativas MFCC vs HuBERT

CONVENCIÓN
-----------
Todas las funciones:
  - Reciben los datos como argumentos (sin acceder a variables globales)
  - Guardan la figura automáticamente en FIGURES_DIR
  - Llaman a plt.close() para liberar memoria (crucial con muchas figuras)
  - No devuelven nada (efectos secundarios: archivos en disco)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # backend sin pantalla: funciona en servidores y WSL
                        # "Agg" = Anti-Grain Geometry, renderiza a fichero
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from sklearn.manifold        import TSNE
from sklearn.preprocessing   import StandardScaler

try:
    from config import FIGURES_DIR, SAMPLE_RATE, N_FFT, HOP_LENGTH
    from features_mfcc import load_and_pad
except ImportError:
    from src.config import FIGURES_DIR, SAMPLE_RATE, N_FFT, HOP_LENGTH
    from src.features_mfcc import load_and_pad

# Paleta de colores por familia de vocalización
# Colores escogidos para ser distinguibles en blanco y negro (accesibilidad)
FAMILY_COLORS = {
    "Ladridos":  "#4C72B0",   # azul
    "Chillidos": "#55A868",   # verde
    "Gruñidos":  "#C44E52",   # rojo
    "Fondo":     "#8C8C8C",   # gris
}

# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE A — FIGURAS EDA
# ─────────────────────────────────────────────────────────────────────────────

def fig_label_distribution(df: pd.DataFrame) -> None:
    """
    Barras horizontales: número de segmentos por etiqueta, coloreadas por familia.

    ¿Por qué horizontal? Las etiquetas tienen nombres largos (L-S1, CH-N, etc.)
    que no caben en barras verticales sin rotar el texto y dificultar la lectura.

    Orden: de mayor a menor N, para que visualmente se aprecie el desbalance
    (la clase 'S' y 'L-S1' dominan claramente).
    """
    per_label = (
        df.groupby(["label", "family"])
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=True)   # ascending=True porque barh las invierte
    )

    colors = [FAMILY_COLORS.get(f, "#999") for f in per_label["family"]]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(per_label["label"], per_label["n"], color=colors)

    # Anotar el valor numérico al final de cada barra
    for bar, n in zip(bars, per_label["n"]):
        ax.text(bar.get_width() + 30, bar.get_y() + bar.get_height() / 2,
                f"{n:,}", va="center", fontsize=9)

    # Leyenda manual para las familias
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=c, label=f) for f, c in FAMILY_COLORS.items()
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    ax.set_xlabel("Número de segmentos")
    ax.set_title("Distribución de segmentos por etiqueta semántica")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_label_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {FIGURES_DIR / '01_label_distribution.png'}")


def fig_family_pie(df: pd.DataFrame) -> None:
    """
    Gráfico de pastel: proporción de segmentos por familia.

    Muestra de un vistazo que los ladridos son ~46% del corpus
    (o ~89% de las vocalizaciones reales excluyendo fondo).
    """
    per_family = df.groupby("family").size().reset_index(name="n")
    colors = [FAMILY_COLORS.get(f, "#999") for f in per_family["family"]]

    fig, ax = plt.subplots(figsize=(7, 7))
    wedges, texts, autotexts = ax.pie(
        per_family["n"],
        labels=per_family["family"],
        autopct="%1.1f%%",        # mostrar porcentaje en cada sector
        colors=colors,
        startangle=140,
        pctdistance=0.82,
    )
    for t in autotexts:
        t.set_fontsize(11)

    ax.set_title("Distribución por familia de vocalización")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_family_pie.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {FIGURES_DIR / '02_family_pie.png'}")


def fig_duration_boxplot(df: pd.DataFrame) -> None:
    """
    Boxplot de la distribución de duraciones por etiqueta.

    Un boxplot muestra: mediana (línea), IQR (caja), rango (bigotes) y outliers (puntos).
    Permite identificar etiquetas con alta varianza (S, CH-N) y con baja varianza (L-P).
    La escala logarítmica en el eje Y facilita ver simultáneamente segmentos
    de 0.1 s y outliers de 60+ s.
    """
    valid = df[df["duration_s"] > 0].copy()
    order = (
        valid.groupby("label")["duration_s"]
        .median()
        .sort_values()
        .index.tolist()
    )

    data_by_label = [valid[valid["label"] == lbl]["duration_s"].values for lbl in order]

    fig, ax = plt.subplots(figsize=(14, 6))
    bp = ax.boxplot(
        data_by_label,
        labels=order,
        patch_artist=True,   # rellenar las cajas con color
        showfliers=True,     # mostrar outliers como puntos
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.3},
    )

    # Colorear las cajas según familia
    family_map = df.drop_duplicates("label").set_index("label")["family"].to_dict()
    for patch, lbl in zip(bp["boxes"], order):
        patch.set_facecolor(FAMILY_COLORS.get(family_map.get(lbl, ""), "#999"))
        patch.set_alpha(0.7)

    ax.set_yscale("log")   # escala log para ver outliers y valores pequeños juntos
    ax.set_ylabel("Duración (s) — escala logarítmica")
    ax.set_xlabel("Etiqueta")
    ax.set_title("Distribución de duración por etiqueta semántica")
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_duration_boxplot.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {FIGURES_DIR / '03_duration_boxplot.png'}")


def fig_samples_per_dog_heatmap(df: pd.DataFrame) -> None:
    """
    Heatmap N_segmentos × (top-25 perros × etiquetas).

    Permite detectar sesgo de sujeto: si un perro contribuye con el 80% de
    muestras de una etiqueta, el modelo aprenderá características de ese
    perro individual, no de la categoría semántica en general.
    Ayuda a decidir si hace falta estratificación por sujeto en el split.
    """
    top_dogs = df["dog_name"].value_counts().head(25).index
    sub      = df[df["dog_name"].isin(top_dogs)]
    pivot    = sub.pivot_table(
        index="dog_name", columns="label", values="file_path",
        aggfunc="count", fill_value=0,
    )

    fig, ax = plt.subplots(figsize=(14, 9))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="N segmentos")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_title("Distribución de segmentos por perro (top-25) y etiqueta")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_heatmap_dog_label.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {FIGURES_DIR / '04_heatmap_dog_label.png'}")


def fig_waveform_gallery(df: pd.DataFrame) -> None:
    """
    Galería de formas de onda: un ejemplo representativo por etiqueta.

    La forma de onda muestra amplitud vs tiempo. Permite comparar:
    - Ladridos: estructura impulsiva (picos), cortos y repetitivos
    - Chillidos: señal continua con envolvente sostenida
    - Gruñidos: señal continua con amplitud baja y textura rugosa
    - Fondo: amplitud aproximadamente constante y baja
    """
    labels = df["label"].unique()
    n_cols = 4
    n_rows = int(np.ceil(len(labels) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 3))
    axes = axes.flatten()

    for i, lbl in enumerate(sorted(labels)):
        sample = df[df["label"] == lbl].iloc[0]
        try:
            import librosa
            y, sr = librosa.load(str(sample["file_path"]), sr=SAMPLE_RATE, mono=True)
            t = np.arange(len(y)) / sr
            axes[i].plot(t, y, linewidth=0.5, color=FAMILY_COLORS.get(
                sample.get("family", ""), "#555"))
            axes[i].set_title(f"{lbl}\n({sample.get('label_name', '')})", fontsize=8)
            axes[i].set_xlabel("Tiempo (s)", fontsize=7)
            axes[i].set_ylim(-1.05, 1.05)
        except Exception:
            axes[i].text(0.5, 0.5, "Error", ha="center", va="center")
            axes[i].set_title(lbl, fontsize=8)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)   # ocultar subplots vacíos

    fig.suptitle("Galería de formas de onda por etiqueta", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_waveform_gallery.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {FIGURES_DIR / '05_waveform_gallery.png'}")


def fig_spectrogram_gallery(df: pd.DataFrame) -> None:
    """
    Galería de espectrogramas Mel: un ejemplo representativo por etiqueta.

    El espectrograma Mel muestra energía en frecuencia (eje Y, escala Mel)
    vs tiempo (eje X). La escala Mel es perceptualmente lineal para el oído.
    Colormap 'magma': oscuro = poca energía, claro/amarillo = mucha energía.

    Esta figura es la motivación visual para usar MFCCs:
    si los espectrogramas de distintas etiquetas son claramente diferentes,
    la envolvente espectral (que capturan los MFCCs) debería ser discriminativa.
    """
    import librosa
    import librosa.display

    labels = df["label"].unique()
    n_cols = 4
    n_rows = int(np.ceil(len(labels) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 3))
    axes = axes.flatten()

    for i, lbl in enumerate(sorted(labels)):
        sample = df[df["label"] == lbl].iloc[0]
        try:
            y, sr = librosa.load(str(sample["file_path"]), sr=SAMPLE_RATE, mono=True)
            # Mel spectrogram: espectrograma con banco de filtros Mel
            # n_mels=64: 64 bandas de frecuencia en escala Mel
            S = librosa.feature.melspectrogram(
                y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=64,
            )
            # power_to_db: convierte potencia lineal a decibelios (escala logarítmica)
            # ref=np.max normaliza respecto al máximo del espectrograma
            S_db = librosa.power_to_db(S, ref=np.max)
            librosa.display.specshow(
                S_db, sr=sr, hop_length=HOP_LENGTH,
                x_axis="time", y_axis="mel",
                ax=axes[i], cmap="magma",
            )
            axes[i].set_title(f"{lbl} — {sample.get('label_name', '')}", fontsize=8)
        except Exception:
            axes[i].text(0.5, 0.5, "Error", ha="center", va="center")
            axes[i].set_title(lbl, fontsize=8)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Galería de espectrogramas Mel por etiqueta", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_spectrogram_gallery.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {FIGURES_DIR / '06_spectrogram_gallery.png'}")


# ─────────────────────────────────────────────────────────────────────────────
# BLOQUE B — FIGURAS DE CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────

def fig_elbow(k_list: list, inertias: list, title: str) -> None:
    """
    Curva del codo: inercia de K-Means vs número de clusters K.

    La inercia decrece monótonamente con K. El "codo" es el punto donde
    la reducción de inercia al añadir un cluster más se hace marginal.
    Visualmente es el punto de inflexión de la curva.

    ¿Por qué no siempre hay un codo claro?
    En datos reales con clusters solapados, la curva puede ser suave
    sin un codo pronunciado → se usa Silhouette como criterio complementario.
    """
    safe_title = title.replace(" ", "_").lower()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_list, inertias, "o-", color="#4C72B0", linewidth=2, markersize=6)
    ax.set_xlabel("Número de clusters K")
    ax.set_ylabel("Inercia (suma de distancias al cuadrado)")
    ax.set_title(f"Curva del Codo — {title}")
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # Anotar el punto de menor segunda derivada (codo aproximado)
    if len(inertias) > 2:
        second_deriv = np.diff(np.diff(inertias))
        elbow_idx    = int(np.argmax(second_deriv)) + 1
        ax.axvline(x=k_list[elbow_idx], color="red", linestyle="--",
                   alpha=0.7, label=f"Codo aprox. K={k_list[elbow_idx]}")
        ax.legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"elbow_{safe_title}.png", dpi=150)
    plt.close()
    print(f"  ✓ elbow_{safe_title}.png")


def fig_silhouette_bars(k_list: list, silhouettes: list, title: str) -> None:
    """
    Barras del Silhouette score para cada K.

    Barra más alta = K con mejor separación/cohesión.
    La línea roja marca el K configurado (n_clusters=7) para que sea
    fácil comparar el K óptimo matemático con el K semántico.
    """
    safe_title = title.replace(" ", "_").lower()
    best_idx   = int(np.argmax(silhouettes))

    colors = ["#C44E52" if i == best_idx else "#4C72B0"
              for i in range(len(k_list))]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(k_list, silhouettes, color=colors, edgecolor="white")

    # Anotar valor en cada barra
    for bar, s in zip(bars, silhouettes):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{s:.3f}", ha="center", va="bottom", fontsize=8)

    ax.axvline(x=7, color="green", linestyle="--", alpha=0.7, label="K=7 (semántico)")
    ax.set_xlabel("Número de clusters K")
    ax.set_ylabel("Silhouette score")
    ax.set_title(f"Silhouette score por K — {title}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"silhouette_{safe_title}.png", dpi=150)
    plt.close()
    print(f"  ✓ silhouette_{safe_title}.png")


def fig_tsne(
    X:           np.ndarray,
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    label_names: list[str],
    title:       str,
) -> None:
    """
    Proyección t-SNE 2D de los embeddings, con dos subplots:
      - Izquierda: coloreado por cluster predicho (K-Means)
      - Derecha:   coloreado por etiqueta real

    ¿Qué es t-SNE?
    t-distributed Stochastic Neighbor Embedding reduce alta dimensionalidad
    a 2D preservando relaciones de vecindad local:
    - Puntos cercanos en el espacio original → cercanos en 2D
    - Puntos lejanos → separados en 2D

    Interpretación:
    - Si los colores de ambos subplots coinciden → el clustering descubrió
      la estructura semántica real (buen resultado)
    - Si hay mezcla de colores → los clusters no corresponden a clases reales

    Limitación de t-SNE:
    - Estocástico (diferentes seeds → diferentes proyecciones).
    - No preserva distancias globales, solo locales.
    - Solo para visualización, no para medir calidad del clustering.

    perplexity=30: balance entre estructura local y global (estándar).
    n_iter=1000: iteraciones para convergencia (más → mejor, pero más lento).
    """
    safe_title = title.replace(" ", "_").lower()

    print("  Calculando t-SNE (puede tardar 1-3 min para N>10000)…")
    X_sc   = StandardScaler().fit_transform(X)
    X_2d   = TSNE(
        n_components=2,
        perplexity=30,
        n_iter=1000,
        random_state=42,   # para reproducibilidad
    ).fit_transform(X_sc)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    # Subplot izquierdo: clusters predichos
    scatter1 = ax1.scatter(
        X_2d[:, 0], X_2d[:, 1],
        c=pred_labels, cmap="tab10",
        s=5, alpha=0.6, linewidths=0,
    )
    plt.colorbar(scatter1, ax=ax1, label="Cluster predicho")
    ax1.set_title(f"Clusters predichos — {title}")
    ax1.set_xlabel("t-SNE dim 1")
    ax1.set_ylabel("t-SNE dim 2")

    # Subplot derecho: etiquetas reales
    unique_true = np.unique(true_labels)
    cmap_true   = plt.cm.get_cmap("tab10", len(unique_true))
    for i, lbl_int in enumerate(unique_true):
        mask = true_labels == lbl_int
        name = label_names[lbl_int] if lbl_int < len(label_names) else str(lbl_int)
        ax2.scatter(
            X_2d[mask, 0], X_2d[mask, 1],
            c=[cmap_true(i)], s=5, alpha=0.6, linewidths=0,
            label=name,
        )
    ax2.legend(markerscale=3, fontsize=7, loc="best")
    ax2.set_title(f"Etiquetas reales — {title}")
    ax2.set_xlabel("t-SNE dim 1")
    ax2.set_ylabel("t-SNE dim 2")

    plt.suptitle(f"Proyección t-SNE — {title}", fontsize=13)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"tsne_{safe_title}.png", dpi=150)
    plt.close()
    print(f"  ✓ tsne_{safe_title}.png")


def fig_confusion_heatmap(
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    label_names: list[str],
    title:       str,
) -> None:
    """
    Heatmap de la "matriz de confusión" del clustering:
    filas = clusters predichos (C0..CK-1)
    columnas = etiquetas reales
    celda (i,j) = número de muestras del cluster i que son de la clase j

    ¿Qué indica esta matriz?
    - Si cada fila tiene UN valor dominante alto → clusters puros (bueno)
    - Si una fila tiene varios valores altos → el cluster mezcla clases (malo)
    - Si dos filas tienen el mismo valor dominante → dos clusters capturan
      la misma clase (señal de que K podría reducirse)

    Normalización por filas: divide cada fila entre la suma de esa fila.
    Así cada celda muestra el porcentaje de esa clase en ese cluster,
    independientemente del tamaño del cluster.
    """
    safe_title = title.replace(" ", "_").lower()
    n_clusters = len(np.unique(pred_labels))
    n_classes  = len(label_names)

    # Construir la matriz de confusión manualmente
    conf_matrix = np.zeros((n_clusters, n_classes), dtype=int)
    for c in range(n_clusters):
        mask = pred_labels == c
        if mask.sum() == 0:
            continue
        cnts = np.bincount(true_labels[mask], minlength=n_classes)
        conf_matrix[c] = cnts

    # Normalizar por filas (porcentaje de cada clase dentro del cluster)
    row_sums = conf_matrix.sum(axis=1, keepdims=True)
    conf_norm = np.where(row_sums > 0, conf_matrix / row_sums, 0)

    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(conf_norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, label="Proporción (normalizado por cluster)")

    # Anotar cada celda con el valor numérico si es significativo
    for i in range(n_clusters):
        for j in range(n_classes):
            val = conf_norm[i, j]
            if val > 0.05:   # solo anotar si > 5% (evitar ruido visual)
                color = "white" if val > 0.6 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=7, color=color)

    ax.set_xticks(range(n_classes))
    ax.set_xticklabels(label_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n_clusters))
    ax.set_yticklabels([f"C{c}" for c in range(n_clusters)])
    ax.set_xlabel("Etiqueta real")
    ax.set_ylabel("Cluster predicho")
    ax.set_title(f"Heatmap Cluster vs Etiqueta Real — {title}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"confusion_{safe_title}.png", dpi=150)
    plt.close()
    print(f"  ✓ confusion_{safe_title}.png")


def fig_vocabulary_table(vocab: dict, title: str) -> None:
    """
    Tabla visual del vocabulario descubierto por clustering.

    Muestra para cada cluster:
      - ID del cluster
      - Etiqueta dominante (la más frecuente en ese cluster)
      - Pureza (qué fracción del cluster es de esa etiqueta)
      - Tamaño (número de segmentos en el cluster)

    Las celdas de pureza se colorean de rojo (baja) a verde (alta)
    usando un gradiente, lo que permite identificar de un vistazo
    qué clusters son semánticamente coherentes.
    """
    safe_title = title.replace(" ", "_").lower()

    rows = [
        [f"C{cid}", info["dominant_label"],
         f"{info['purity']:.2f}", f"{info['size']:,}"]
        for cid, info in sorted(vocab.items())
    ]
    columns = ["Cluster", "Etiqueta dominante", "Pureza", "N muestras"]

    fig, ax = plt.subplots(figsize=(9, max(3, len(rows) * 0.55 + 1)))
    ax.axis("off")

    tbl = ax.table(
        cellText=rows,
        colLabels=columns,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.auto_set_column_width([0, 1, 2, 3])

    # Colorear cabeceras
    for j in range(len(columns)):
        tbl[0, j].set_facecolor("#2C3E50")
        tbl[0, j].set_text_props(color="white", fontweight="bold")

    # Colorear celdas de pureza (columna 2) con gradiente rojo→verde
    import matplotlib.colors as mcolors
    cmap_rg = plt.cm.RdYlGn   # rojo-amarillo-verde

    for i, (_, info) in enumerate(sorted(vocab.items()), start=1):
        purity = info["purity"]
        color  = cmap_rg(purity)   # purity ∈ [0,1] → color del gradiente
        tbl[i, 2].set_facecolor(color)
        # Contraste: texto blanco si fondo oscuro
        brightness = 0.299*color[0] + 0.587*color[1] + 0.114*color[2]
        tbl[i, 2].set_text_props(color="white" if brightness < 0.5 else "black")

    ax.set_title(f"Vocabulario descubierto — {title}", fontsize=12, pad=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"vocab_{safe_title}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ vocab_{safe_title}.png")


def fig_comparison_bars(metrics_mfcc: dict, metrics_hubert: dict) -> None:
    """
    Barras agrupadas comparando las 4 métricas de MFCC vs HuBERT.

    Para cada métrica hay dos barras lado a lado: azul (MFCC) y naranja (HuBERT).
    La barra más alta indica el método ganador en esa métrica.
    Los valores se anotan encima de cada barra para facilitar la lectura exacta.

    Esta es la figura central del TFG: responde visualmente la pregunta
    "¿qué representación es mejor para descubrir vocabulario canino?"
    """
    metrics_keys  = ["silhouette", "nmi", "ari", "purity"]
    metrics_names = ["Silhouette", "NMI", "ARI", "Pureza"]
    mfcc_vals   = [metrics_mfcc[k]   for k in metrics_keys]
    hubert_vals = [metrics_hubert[k] for k in metrics_keys]

    x     = np.arange(len(metrics_keys))
    width = 0.35   # ancho de cada barra

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, mfcc_vals,   width, label="MFCC",   color="#4C72B0")
    bars2 = ax.bar(x + width/2, hubert_vals, width, label="HuBERT", color="#DD8452")

    # Anotar valores encima de cada barra
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{bar.get_height():.3f}",
                ha="center", va="bottom", fontsize=9, color="#4C72B0")
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{bar.get_height():.3f}",
                ha="center", va="bottom", fontsize=9, color="#DD8452")

    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, fontsize=11)
    ax.set_ylabel("Valor de la métrica")
    ax.set_ylim(0, 1.15)
    ax.set_title("Comparación MFCC vs HuBERT — Métricas de clustering")
    ax.legend(fontsize=11)
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.3)  # línea de referencia

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "comparacion_mfcc_vs_hubert.png", dpi=150)
    plt.close()
    print(f"  ✓ comparacion_mfcc_vs_hubert.png")