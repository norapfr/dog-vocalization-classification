"""
visualization.py
================
Genera todas las figuras del trabajo de investigación.
Cada función guarda su figura en FIGURES_DIR y la devuelve.

Figuras EDA
-----------
fig_label_distribution(df)     → barras horizontales por etiqueta
fig_family_pie(df)             → pastel por familia
fig_duration_boxplot(df)       → boxplot duración por etiqueta
fig_samples_per_dog(df)        → muestras por perro (heatmap etiqueta×perro)
fig_audio_waveform(df, label)  → forma de onda de ejemplo por etiqueta
fig_spectrogram(df, label)     → espectrograma mel de ejemplo

Figuras de clustering
---------------------
fig_tsne(X, pred, true, names, title)
fig_confusion_heatmap(pred, true, label_names, title)
fig_elbow(X, k_range, title)
fig_silhouette_bars(k_range, scores, title)
fig_vocabulary_table(vocab, title)

Figura comparativa
------------------
fig_comparison_bars(metrics_mfcc, metrics_hubert)
"""

from __future__ import annotations

from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

try:
    from config import FIGURES_DIR, LABEL_NAMES, SAMPLE_RATE, N_FFT, HOP_LENGTH
except ImportError:
    from src.config import FIGURES_DIR, LABEL_NAMES, SAMPLE_RATE, N_FFT, HOP_LENGTH

# ─── Paleta común ─────────────────────────────────────────────
PALETTE_FAMILY = {
    "Ladridos":  "#7F77DD",
    "Chillidos": "#1D9E75",
    "Gruñidos":  "#D85A30",
    "Fondo":     "#888780",
}
CMAP_CONF = "Blues"


def _save(fig: plt.Figure, name: str, out_dir: Path = FIGURES_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Guardada: {path.name}")
    return path


# ─────────────────────────────────────────────────────────────
# EDA — DISTRIBUCIÓN DE ETIQUETAS
# ─────────────────────────────────────────────────────────────

def fig_label_distribution(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """
    Barras horizontales ordenadas por frecuencia, coloreadas por familia.
    Incluye conteo y porcentaje en cada barra.
    """
    counts = (
        df.groupby(["label", "label_name", "family"])
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=True)
    )
    total = counts["n"].sum()

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = [PALETTE_FAMILY.get(f, "#888780") for f in counts["family"]]

    bars = ax.barh(counts["label_name"], counts["n"], color=colors, edgecolor="none")

    for bar, n in zip(bars, counts["n"]):
        pct = n / total * 100
        ax.text(
            bar.get_width() + total * 0.004,
            bar.get_y() + bar.get_height() / 2,
            f"{n:,}  ({pct:.1f}%)",
            va="center", ha="left", fontsize=9,
        )

    # Leyenda de familias
    from matplotlib.patches import Patch
    handles = [Patch(color=c, label=f) for f, c in PALETTE_FAMILY.items()
               if f in counts["family"].values]
    ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.8)

    ax.set_xlabel("Número de segmentos")
    ax.set_title("Distribución de muestras por etiqueta", fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_xlim(0, counts["n"].max() * 1.2)
    sns.despine(ax=ax, left=True)
    ax.tick_params(left=False)
    fig.tight_layout()
    return _save(fig, "01_label_distribution.png", out_dir)


def fig_family_pie(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Gráfico de pastel por familia de vocalización."""
    counts = df.groupby("family").size().sort_values(ascending=False)
    colors = [PALETTE_FAMILY.get(f, "#888780") for f in counts.index]

    fig, ax = plt.subplots(figsize=(6, 6))
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=counts.index,
        colors=colors,
        autopct="%1.1f%%",
        startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    for t in autotexts:
        t.set_fontsize(10)
    ax.set_title("Distribución por familia de vocalización", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "02_family_pie.png", out_dir)


def fig_duration_boxplot(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """
    Boxplot de duración (segundos) por etiqueta.
    Solo incluye archivos con duración válida (> 0).
    """
    valid = df[df["duration_s"] > 0].copy()
    order = (
        valid.groupby("label")["duration_s"].median()
        .sort_values(ascending=False).index.tolist()
    )
    name_map = {k: v for k, v in LABEL_NAMES.items()}
    valid["label_name_short"] = valid["label"]

    fig, ax = plt.subplots(figsize=(11, 5))
    palette = {
        lbl: PALETTE_FAMILY.get(df.loc[df["label"] == lbl, "family"].iloc[0], "#888")
        for lbl in valid["label"].unique()
    }
    sns.boxplot(
        data=valid, x="label", y="duration_s", order=order,
        palette=palette, linewidth=0.8, fliersize=2, ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Duración (s)")
    ax.set_title("Distribución de duración por etiqueta", fontweight="bold")
    ax.set_xticklabels(order, rotation=35, ha="right", fontsize=9)
    sns.despine(ax=ax)
    fig.tight_layout()
    return _save(fig, "03_duration_boxplot.png", out_dir)


def fig_samples_per_dog_heatmap(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """
    Heatmap etiqueta × perro (top-25 perros con más muestras).
    Muestra qué etiquetas tiene cada perro y cuántas muestras.
    """
    top_dogs = (
        df.groupby("dog_name").size().nlargest(25).index.tolist()
    )
    pivot = (
        df[df["dog_name"].isin(top_dogs)]
        .groupby(["label", "dog_name"])
        .size()
        .unstack(fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(14, 6))
    sns.heatmap(
        pivot, cmap="YlOrBr", linewidths=0.3, linecolor="#ddd",
        annot=True, fmt="d", annot_kws={"size": 7},
        cbar_kws={"label": "N segmentos"},
        ax=ax,
    )
    ax.set_title("Muestras por etiqueta y perro (top-25)", fontweight="bold")
    ax.set_xlabel("Perro")
    ax.set_ylabel("Etiqueta")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    fig.tight_layout()
    return _save(fig, "04_heatmap_dog_label.png", out_dir)


def fig_waveform_gallery(
    df: pd.DataFrame,
    labels: list[str] | None = None,
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """
    Galería de formas de onda: un ejemplo representativo por etiqueta.
    Elige el ejemplo cuya duración es la más cercana a la mediana de su clase.
    """
    if labels is None:
        labels = sorted(df["label"].unique())
    labels = [l for l in labels if l in df["label"].values]

    n = len(labels)
    ncols = 3
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3 * nrows))
    axes = axes.flatten()

    for i, label in enumerate(labels):
        subset = df[df["label"] == label].copy()
        median_dur = subset["duration_s"].median()
        row = subset.iloc[(subset["duration_s"] - median_dur).abs().argsort().iloc[0]]

        try:
            y, sr = librosa.load(str(row["file_path"]), sr=SAMPLE_RATE, mono=True,
                                 duration=5.0)
        except Exception:
            axes[i].set_visible(False)
            continue

        t = np.linspace(0, len(y) / sr, len(y))
        color = PALETTE_FAMILY.get(row["family"], "#888")
        axes[i].plot(t, y, color=color, lw=0.5, alpha=0.85)
        axes[i].set_title(
            f"{label} — {LABEL_NAMES.get(label, label)}", fontsize=9, fontweight="bold"
        )
        axes[i].set_xlabel("Tiempo (s)", fontsize=7)
        axes[i].set_ylabel("Amplitud", fontsize=7)
        axes[i].tick_params(labelsize=7)
        sns.despine(ax=axes[i])

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Ejemplos de forma de onda por etiqueta", fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save(fig, "05_waveform_gallery.png", out_dir)


def fig_spectrogram_gallery(
    df: pd.DataFrame,
    labels: list[str] | None = None,
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """
    Galería de espectrogramas Mel (dB): un ejemplo representativo por etiqueta.
    """
    if labels is None:
        labels = sorted(df["label"].unique())
    labels = [l for l in labels if l in df["label"].values]

    n = len(labels)
    ncols = 3
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3 * nrows))
    axes = axes.flatten()

    for i, label in enumerate(labels):
        subset = df[df["label"] == label].copy()
        median_dur = subset["duration_s"].median()
        row = subset.iloc[(subset["duration_s"] - median_dur).abs().argsort().iloc[0]]

        try:
            y, sr = librosa.load(str(row["file_path"]), sr=SAMPLE_RATE, mono=True,
                                 duration=5.0)
        except Exception:
            axes[i].set_visible(False)
            continue

        S = librosa.feature.melspectrogram(
            y=y, sr=sr, n_mels=64, n_fft=N_FFT, hop_length=HOP_LENGTH
        )
        S_db = librosa.power_to_db(S, ref=np.max)

        img = librosa.display.specshow(
            S_db, sr=sr, hop_length=HOP_LENGTH,
            x_axis="time", y_axis="mel", ax=axes[i], cmap="magma",
        )
        axes[i].set_title(
            f"{label} — {LABEL_NAMES.get(label, label)}", fontsize=9, fontweight="bold"
        )
        axes[i].tick_params(labelsize=7)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Espectrogramas Mel por etiqueta", fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save(fig, "06_spectrogram_gallery.png", out_dir)


# ─────────────────────────────────────────────────────────────
# CLUSTERING
# ─────────────────────────────────────────────────────────────

def fig_elbow(
    k_range: list[int],
    inertias: list[float],
    title: str = "",
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Curva del codo (inertia vs K) para elegir número de clusters."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(k_range, inertias, "o-", color="#7F77DD", lw=2, ms=6)
    ax.set_xlabel("Número de clusters K")
    ax.set_ylabel("Inercia (suma distancias²)")
    ax.set_title(title or "Curva del codo — selección de K", fontweight="bold")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
    sns.despine(ax=ax)
    fig.tight_layout()
    name = f"elbow_{title.lower().replace(' ', '_')[:20]}.png"
    return _save(fig, name, out_dir)


def fig_silhouette_bars(
    k_range: list[int],
    scores: list[float],
    title: str = "",
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Barras de Silhouette score vs K."""
    best_k = k_range[int(np.argmax(scores))]
    colors = ["#7F77DD" if k == best_k else "#D3D1C7" for k in k_range]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(k_range, scores, color=colors, edgecolor="none")
    ax.set_xlabel("Número de clusters K")
    ax.set_ylabel("Silhouette score")
    ax.set_title(title or "Silhouette score vs K", fontweight="bold")
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
    ax.annotate(
        f"K óptimo = {best_k}",
        xy=(best_k, max(scores)),
        xytext=(best_k + 0.3, max(scores) + 0.01),
        arrowprops={"arrowstyle": "->", "color": "#333"},
        fontsize=9,
    )
    sns.despine(ax=ax)
    fig.tight_layout()
    name = f"silhouette_{title.lower().replace(' ', '_')[:20]}.png"
    return _save(fig, name, out_dir)


def fig_tsne(
    X: np.ndarray,
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    label_names: list[str],
    title: str,
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """
    Proyección t-SNE 2D.
    Panel izquierdo → clusters predichos.
    Panel derecho  → etiquetas reales.
    """
    print(f"  Calculando t-SNE ({len(X)} puntos)…")
    X_sc = StandardScaler().fit_transform(X)

    # Reducir dimensión primero con PCA si X es muy grande
    if X_sc.shape[1] > 50:
        n_comp = min(50, X_sc.shape[0] - 1, X_sc.shape[1])
        X_sc = PCA(n_components=n_comp, random_state=42).fit_transform(X_sc)

    X_2d = TSNE(
        n_components=2, perplexity=min(30, len(X) // 4),
        random_state=42, n_iter=1000, learning_rate="auto", init="pca",
    ).fit_transform(X_sc)

    n_pred  = len(np.unique(pred_labels))
    palette = sns.color_palette("tab10", n_colors=max(n_pred, len(label_names)))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontweight="bold")

    # Izquierda: clusters predichos
    ax = axes[0]
    for c in sorted(np.unique(pred_labels)):
        m = pred_labels == c
        ax.scatter(X_2d[m, 0], X_2d[m, 1], s=8, alpha=0.55,
                   color=palette[c % len(palette)], label=f"C{c}")
    ax.set_title("Clusters predichos")
    ax.legend(fontsize=7, markerscale=2, ncol=2,
              loc="best", framealpha=0.7)
    ax.set_xticks([]); ax.set_yticks([])

    # Derecha: etiquetas reales
    ax = axes[1]
    for i, name in enumerate(label_names):
        m = true_labels == i
        if m.sum() == 0:
            continue
        ax.scatter(X_2d[m, 0], X_2d[m, 1], s=8, alpha=0.55,
                   color=palette[i % len(palette)], label=name)
    ax.set_title("Etiquetas reales")
    ax.legend(fontsize=7, markerscale=2, ncol=2,
              loc="best", framealpha=0.7)
    ax.set_xticks([]); ax.set_yticks([])

    fig.tight_layout()
    name = f"tsne_{title.lower().replace(' ', '_')[:30]}.png"
    return _save(fig, name, out_dir)


def fig_confusion_heatmap(
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    label_names: list[str],
    title: str,
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """
    Heatmap normalizado por fila (etiquetas reales × clusters predichos).
    Permite ver qué cluster captura cada tipo de vocalización.
    """
    from sklearn.metrics import confusion_matrix
    n_pred = len(np.unique(pred_labels))
    cm = confusion_matrix(
        true_labels, pred_labels,
        labels=list(range(len(label_names))),
    )
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

    fig, ax = plt.subplots(figsize=(max(8, n_pred), max(5, len(label_names) * 0.6)))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap=CMAP_CONF,
        xticklabels=[f"C{c}" for c in range(n_pred)],
        yticklabels=label_names,
        linewidths=0.3, linecolor="#eee",
        vmin=0, vmax=1, ax=ax,
        cbar_kws={"label": "Proporción"},
    )
    ax.set_xlabel("Cluster predicho")
    ax.set_ylabel("Etiqueta real")
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    name = f"confusion_{title.lower().replace(' ', '_')[:30]}.png"
    return _save(fig, name, out_dir)


def fig_vocabulary_table(
    vocab: dict,
    title: str,
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """
    Tabla visual del vocabulario desambiguado:
    Cluster | Etiqueta dominante | Pureza | N muestras
    """
    rows = [
        {
            "Cluster": f"C{cid}",
            "Etiqueta dominante": info["dominant_label"],
            "Pureza": f"{info['purity']:.2f}",
            "N": info["size"],
        }
        for cid, info in sorted(vocab.items())
    ]
    table_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8, max(3, len(rows) * 0.45 + 1)))
    ax.axis("off")
    tbl = ax.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.5)

    # Cabecera con color
    for j in range(len(table_df.columns)):
        tbl[(0, j)].set_facecolor("#7F77DD")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")

    ax.set_title(title, fontweight="bold", pad=10)
    fig.tight_layout()
    name = f"vocab_{title.lower().replace(' ', '_')[:30]}.png"
    return _save(fig, name, out_dir)


# ─────────────────────────────────────────────────────────────
# COMPARACIÓN FINAL
# ─────────────────────────────────────────────────────────────

def fig_comparison_bars(
    metrics_mfcc: dict,
    metrics_hubert: dict,
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """
    Gráfico de barras agrupadas comparando las 4 métricas de clustering
    entre Prueba 1 (MFCC) y Prueba 2 (HuBERT).
    """
    metric_keys   = ["silhouette", "nmi", "ari", "purity"]
    metric_labels = ["Silhouette", "NMI", "ARI", "Pureza"]

    x = np.arange(len(metric_keys))
    w = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - w / 2,
                   [metrics_mfcc[k]   for k in metric_keys],
                   w, label="Prueba 1: MFCC",   color="#7F77DD", alpha=0.88)
    bars2 = ax.bar(x + w / 2,
                   [metrics_hubert[k] for k in metric_keys],
                   w, label="Prueba 2: HuBERT", color="#1D9E75", alpha=0.88)

    ax.bar_label(bars1, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(bars2, fmt="%.3f", padding=3, fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Puntuación")
    ax.set_title("Comparación MFCC vs HuBERT", fontweight="bold")
    ax.axhline(0.5, ls="--", color="#888", lw=0.9, alpha=0.6)
    ax.legend(fontsize=10, framealpha=0.85)
    sns.despine(ax=ax)
    fig.tight_layout()
    return _save(fig, "10_comparison_mfcc_vs_hubert.png", out_dir)
