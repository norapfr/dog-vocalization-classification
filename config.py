"""
config.py  —  Punto único de configuración del proyecto
"""

from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# RUTAS DEL PROYECTO
# ─────────────────────────────────────────────────────────────────────────────

# __file__ es la ruta de este mismo archivo en disco.
# .resolve() convierte la ruta a absoluta (sin ".." ni symlinks).
# .parent sube un nivel de directorio.
_HERE         = Path(__file__).resolve().parent   # .../vocab_animales/src/
_PROJECT_DIR  = _HERE.parent                      # .../vocab_animales/
_ANIMALES_DIR = _PROJECT_DIR.parent               # .../animales/


def _find_data() -> Path:
    """
    Busca la carpeta raíz del corpus probando varias ubicaciones posibles.

    Por qué no hardcodear la ruta:
        Si hardcodeamos "C:/Users/HP/Desktop/...", el código no funcionaría
        en el ordenador del tutor ni en un servidor de cómputo. Esta función
        busca automáticamente la carpeta en las ubicaciones más probables.

    Criterio de reconocimiento:
        Una carpeta válida contiene subcarpetas con "_" en el nombre
        (formato PERRO_FECHA), lo que identifica inequívocamente el corpus.
    """
    candidates = [
        _PROJECT_DIR,
        _ANIMALES_DIR / "vocab_animales",
        _HERE / "vocab_animales",
        Path("vocab_animales"),
        Path("../vocab_animales"),
    ]
    for c in candidates:
        if c.exists() and any(
            d.is_dir() and "_" in d.name
            for d in c.iterdir()
            if not d.name.startswith(".")
        ):
            return c
    # Si no se encuentra, devolvemos el candidato más probable y el script
    # de EDA dará un error descriptivo con instrucciones al usuario.
    return _ANIMALES_DIR / "vocab_animales"


DATA_DIR = _find_data()  # Ruta al corpus (se pasa como argumento si falla)

# Directorios de salida — se crean automáticamente si no existen
RESULTS_DIR   = Path("./results")
FIGURES_DIR   = RESULTS_DIR / "figures"   # imágenes .png
TABLES_DIR    = RESULTS_DIR / "tables"    # CSVs y LaTeX
REPORTS_DIR   = RESULTS_DIR / "reports"   # resúmenes .txt
PROC_DATA_DIR = Path("./data/processed")  # matrices numpy en caché

for _d in [FIGURES_DIR, TABLES_DIR, REPORTS_DIR, PROC_DATA_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# PARÁMETROS DE AUDIO
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_RATE  = 16_000   # Hz — tasa de muestreo
# Por qué 16 kHz:
#   - HuBERT (facebook/hubert-base-ls960) fue preentrenado con audio a 16 kHz.
#     Si le pasamos audio a 44.1 kHz o a 8 kHz, el modelo ve un dominio
#     diferente al que aprendió y su representación se degrada.
#   - 16 kHz captura frecuencias hasta 8 kHz (teorema de Nyquist: fs/2),
#     suficiente para vocalizaciones caninas cuya energía principal está
#     entre 200 Hz y 4 kHz.

MAX_DURATION = 5.0      # segundos — duración fija de cada segmento procesado
# Por qué duración fija:
#   - K-Means y los extractores de MFCC necesitan vectores de longitud fija.
#   - 5 s cubre el percentil 95 de duraciones reales del corpus (ver EDA:
#     la mediana es ~0.75 s, el máximo de vocalizaciones reales ~14 s,
#     pero el P95 está por debajo de 5 s excluyendo fondo).
#   - Segmentos más cortos se rellenan con ceros (zero-padding):
#     el silencio no aporta energía espectral y no contamina el vector.
#   - Segmentos más largos se truncan por el inicio (head truncation):
#     los primeros ms de un ladrido son los más informativos (onset).

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".mp4", ".mts", ".avi", ".mov"}
# El corpus CICESE-UT3 incluye tanto archivos WAV extraídos como vídeos MTS
# originales de la cámara Sony HDR-CX405.

# ─────────────────────────────────────────────────────────────────────────────
# ETIQUETAS SEMÁNTICAS
# ─────────────────────────────────────────────────────────────────────────────
# El corpus sigue el protocolo CICESE-UT3 con 14 categorías. Cada etiqueta
# corresponde a un contexto emocional/conductual bien definido.
# LABEL_MAP convierte nombre → entero para que sklearn pueda operar con ellos.

LABEL_MAP: dict[str, int] = {
    "L-S1":  0,   # Ladrido normal ante extraño      — más frecuente (22.4%)
    "L-S2":  1,   # Ladrido muy agresivo ante extraño— 2ª más frecuente (16.2%)
    "L-S3":  2,   # Ladrido de temor ante extraño
    "L-A":   3,   # Ladrido por agresión al dueño
    "L-PA":  4,   # Ladrido por estimulación al paseo
    "L-P":   5,   # Ladrido durante el juego
    "L-O":   6,   # Ladrido sin clasificar / otro
    "L-TA":  7,   # Ladrido de tristeza/ansiedad (separación)
    "L-H":   8,   # Ladrido llegada del dueño a casa
    "CH-P":  9,   # Chillido positivo (juego)
    "CH-N":  10,  # Chillido negativo (extraño)
    "GR-P":  11,  # Gruñido positivo (juego)
    "GR-N":  12,  # Gruñido negativo (extraño/agresión)
    "S":     13,  # Sonidos de fondo — NO es vocalización, se excluye
}

# Nombres legibles para los ejes de figuras
LABEL_NAMES: dict[str, str] = {
    "L-S1": "Ladrido extraño",       "L-S2": "Ladrido extraño agresivo",
    "L-S3": "Ladrido de temor",      "L-A":  "Ladrido agresión",
    "L-PA": "Ladrido paseo",         "L-P":  "Ladrido juego",
    "L-O":  "Ladrido otro",          "L-TA": "Ladrido ansiedad",
    "L-H":  "Ladrido llegada",       "CH-P": "Chillido positivo",
    "CH-N": "Chillido negativo",     "GR-P": "Gruñido positivo",
    "GR-N": "Gruñido negativo",      "S":    "Sonido fondo",
}

# Agrupación en familias para gráficas de pastel y heatmaps
LABEL_FAMILIES: dict[str, str] = {
    "L-S1": "Ladridos", "L-S2": "Ladridos", "L-S3": "Ladridos",
    "L-A":  "Ladridos", "L-PA": "Ladridos", "L-P":  "Ladridos",
    "L-O":  "Ladridos", "L-TA": "Ladridos", "L-H":  "Ladridos",
    "CH-P": "Chillidos", "CH-N": "Chillidos",
    "GR-P": "Gruñidos",  "GR-N": "Gruñidos",
    "S":    "Fondo",
}

# Etiquetas excluidas de los experimentos de clustering
EXCLUDE_LABELS: set[str] = {"S"}
# Por qué excluir "S" (Sonidos de fondo):
#   - "S" no es una vocalización canina: representa ruido ambiental.
#   - Incluirla inflaría artificialmente el desbalance de clases (48.1%
#     del corpus) y sesgaría los clusters hacia "silencio vs. ladrido".
#   - Nuestro objetivo es descubrir un *vocabulario* de vocalizaciones,
#     no distinguir vocalización de fondo.

# ─────────────────────────────────────────────────────────────────────────────
# PARÁMETROS MFCC  (Prueba 1)
# ─────────────────────────────────────────────────────────────────────────────

N_MFCC     = 40    # número de coeficientes cepstrales Mel
# Por qué 40:
#   - Los 12-13 primeros coeficientes capturan la envolvente espectral
#     (timbre, formantes). Los siguientes capturan detalles de textura.
#   - 40 coeficientes es el estándar para tareas de reconocimiento de voz
#     y audio en general; con menos se pierde información discriminativa.

N_FFT      = 1024  # tamaño de la ventana FFT en muestras = 64 ms a 16 kHz
# Por qué 1024:
#   - Resolución frecuencial: Δf = sr/N_FFT = 16000/1024 ≈ 15.6 Hz.
#     Suficiente para separar los armónicos de vocalizaciones caninas.
#   - A 16 kHz, 1024 muestras ≈ 64 ms: cubre un periodo completo de un
#     ladrido corto sin perder información temporal.

HOP_LENGTH = 512   # desplazamiento entre ventanas = 32 ms (50% solapamiento)
# Por qué 50% solapamiento:
#   - Solapamiento del 50% es el estándar en análisis STFT. Captura
#     transiciones entre frames sin redundancia excesiva.

# ─────────────────────────────────────────────────────────────────────────────
# PARÁMETROS HUBERT  (Prueba 2)
# ─────────────────────────────────────────────────────────────────────────────

HUBERT_MODEL = "facebook/hubert-base-ls960"
# Por qué este modelo:
#   - HuBERT (Hidden-Unit BERT, Hsu et al. 2021) aprende representaciones
#     de audio de forma auto-supervisada: predice pseudo-etiquetas de
#     unidades acústicas enmascaradas, igual que BERT predice palabras.
#   - 'base' tiene 12 capas transformer y 95M parámetros — buen balance
#     entre calidad de representación y coste computacional.
#   - 'ls960' = preentrenado en LibriSpeech 960h (voz humana inglesa).
#     Aunque el dominio origen es voz humana, Hagiwara (2023) demostró
#     que HuBERT transfiere bien a vocalizaciones animales (AVES model).
#     El paper de Li et al. (2024) que inspiró este trabajo también usa
#     exactamente este modelo.

HUBERT_LAYER = -1
# Por qué capa -1 (última):
#   - Las capas iniciales de un transformer capturan rasgos acústicos
#     de bajo nivel (energía, pitch). Las capas finales capturan
#     representaciones semánticas más abstractas.
#   - Para clustering semántico (¿es este ladrido de miedo o de juego?),
#     las capas profundas son más discriminativas.
#   - En Python, índice -1 = última capa de la lista de hidden_states.

# ─────────────────────────────────────────────────────────────────────────────
# PARÁMETROS DE CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────

N_CLUSTERS        = 7    # número de clusters K-Means
# Por qué 7:
#   - Tenemos 7 clases activas tras excluir "S" y clases con N < 50
#     (ver EDA sección 10.1): L-S1, L-S2, L-A, GR-N, CH-N, L-P, L-TA.
#   - K = número real de clases es el punto de partida natural para
#     evaluar si el clustering recupera la estructura semántica real.
#   - Se valida con la curva del codo y el Silhouette score (scripts 02/03).

CLUSTERING_METHOD = "kmeans"   # "kmeans" | "gmm"
# Por qué K-Means como método principal:
#   - Simple, eficiente y ampliamente utilizado como baseline en tareas
#     de descubrimiento de vocabulario (ver paper Li et al. 2024).
#   - GMM (Gaussian Mixture Model) es una alternativa más flexible que
#     permite clusters de forma elipsoidal, pero más lento y sensible
#     a inicialización. Lo incluimos como comparación opcional.

RANDOM_STATE = 42  # semilla para reproducibilidad de resultados
# Por qué fijar la semilla:
#   - K-Means usa inicialización aleatoria (K-Means++). Con RANDOM_STATE=42
#     los resultados son 100% reproducibles: los mismos datos → los mismos
#     clusters en cada ejecución, lo que permite comparar experimentos.