"""
config.py
=========
Punto único de configuración para todo el proyecto.
Modifica DATA_DIR para apuntar a tu carpeta raíz.
"""

from pathlib import Path

# ─────────────────────────────────────────────────────────────
# RUTAS
# ─────────────────────────────────────────────────────────────

# Raíz de la base de datos (carpetas NOMBRE_FECHA/ETIQUETA/*.wav)
DATA_DIR = Path("./vocab_animales")

# Salidas
RESULTS_DIR   = Path("./results")
FIGURES_DIR   = RESULTS_DIR / "figures"
TABLES_DIR    = RESULTS_DIR / "tables"
REPORTS_DIR   = RESULTS_DIR / "reports"
PROC_DATA_DIR = Path("./data/processed")

for _d in [FIGURES_DIR, TABLES_DIR, REPORTS_DIR, PROC_DATA_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# AUDIO
# ─────────────────────────────────────────────────────────────

SAMPLE_RATE   = 16_000   # Hz
MAX_DURATION  = 5.0      # segundos — truncar / rellenar
AUDIO_EXTS    = {".wav", ".mp3", ".flac", ".ogg", ".mp4", ".mts", ".avi", ".mov"}

# ─────────────────────────────────────────────────────────────
# ETIQUETAS
# Estructura real: vocab_animales/PERRO_FECHA/ETIQUETA/*.wav
# ─────────────────────────────────────────────────────────────

LABEL_MAP: dict[str, int] = {
    "L-S1":  0,   # Ladrido normal ante extraño
    "L-S2":  1,   # Ladrido muy agresivo ante extraño
    "L-S3":  2,   # Ladrido de temor ante extraño
    "L-A":   3,   # Ladrido por agresión al dueño
    "L-PA":  4,   # Ladrido por estimulación al paseo
    "L-P":   5,   # Ladrido durante el juego
    "L-O":   6,   # Ladrido sin clasificar
    "L-TA":  7,   # Ladrido de tristeza/ansiedad
    "L-H":   8,   # Ladrido llegada del dueño a casa
    "CH-P":  9,   # Chillido positivo
    "CH-N":  10,  # Chillido negativo
    "GR-P":  11,  # Gruñido positivo
    "GR-N":  12,  # Gruñido negativo
    "S":     13,  # Sonidos de fondo (no vocalización)
}

# Nombre legible para figuras
LABEL_NAMES: dict[str, str] = {
    "L-S1":  "Ladrido extraño",
    "L-S2":  "Ladrido extraño agresivo",
    "L-S3":  "Ladrido de temor",
    "L-A":   "Ladrido agresión",
    "L-PA":  "Ladrido paseo",
    "L-P":   "Ladrido juego",
    "L-O":   "Ladrido otro",
    "L-TA":  "Ladrido ansiedad",
    "L-H":   "Ladrido llegada",
    "CH-P":  "Chillido positivo",
    "CH-N":  "Chillido negativo",
    "GR-P":  "Gruñido positivo",
    "GR-N":  "Gruñido negativo",
    "S":     "Sonido fondo",
}

# Familias para agrupaciones en gráficas
LABEL_FAMILIES: dict[str, str] = {
    "L-S1": "Ladridos", "L-S2": "Ladridos", "L-S3": "Ladridos",
    "L-A":  "Ladridos", "L-PA": "Ladridos", "L-P":  "Ladridos",
    "L-O":  "Ladridos", "L-TA": "Ladridos", "L-H":  "Ladridos",
    "CH-P": "Chillidos", "CH-N": "Chillidos",
    "GR-P": "Gruñidos",  "GR-N": "Gruñidos",
    "S":    "Fondo",
}

# Etiquetas a EXCLUIR del análisis (fondo, sin vocalización)
EXCLUDE_LABELS: set[str] = {"S"}

# ─────────────────────────────────────────────────────────────
# MFCC
# ─────────────────────────────────────────────────────────────

N_MFCC      = 40
N_FFT       = 1024
HOP_LENGTH  = 512

# ─────────────────────────────────────────────────────────────
# HUBERT
# ─────────────────────────────────────────────────────────────

HUBERT_MODEL  = "facebook/hubert-base-ls960"
HUBERT_LAYER  = -1   # -1 = última capa (más semántica)

# ─────────────────────────────────────────────────────────────
# CLUSTERING
# ─────────────────────────────────────────────────────────────

N_CLUSTERS       = 7     # ajustar según etiquetas que uses
CLUSTERING_METHOD = "kmeans"   # "kmeans" | "gmm"
RANDOM_STATE      = 42
