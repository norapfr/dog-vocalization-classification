"""
config_p3.py  -  Configuracion exclusiva de la Prueba 3
========================================================

DIFERENCIAS RESPECTO A config.py ORIGINAL
-------------------------------------------
1. EXCLUDE_LABELS incluye "S" (fondo): se excluye en todas las pruebas base,
   pero aqui ademas se trabaja solo con vocalizaciones reales.

2. N_CLUSTERS se calcula dinamicamente por familia en prueba3_main.py,
   no se fija globalmente. Aqui se definen los K por familia.

3. MAX_SAMPLES_PER_CLASS: submuestreo para balanceo. Se limita cada clase
   a este numero de muestras antes del clustering. Valor None = sin limite.

4. FAMILIAS_K: numero de clusters a usar dentro de cada familia.
   Se basa en cuantas etiquetas activas (N >= MIN_SAMPLES) hay en cada familia.

Esta Prueba 3 tiene tres estrategias combinadas:
  A) Excluir fondo (S) - ya se hacia, se mantiene
  B) Submuestreo para balancear clases dentro de cada familia
  C) Clustering jerarquico: primero por familia, luego dentro de cada familia
"""

from pathlib import Path
import sys

# Estructura esperada:
#   vocab_animales/
#       src/
#           config.py        <- modulos base del proyecto
#           dataset.py
#           ...
#           prueba3/         <- esta carpeta (src/prueba3/)
#               config_p3.py
#               ...
#
# _HERE  = .../src/prueba3/
# _SRC   = .../src/           <- aqui estan config.py, dataset.py, etc.
# _ROOT  = .../vocab_animales/ (por si se ejecuta desde la raiz)

_HERE = Path(__file__).resolve().parent   # src/prueba3/
_SRC  = _HERE.parent                      # src/

# Anadir src/ al path para poder importar config, dataset, features_*, etc.
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_HERE))

from config import (
    DATA_DIR, SAMPLE_RATE, MAX_DURATION, N_MFCC, N_FFT, HOP_LENGTH,
    HUBERT_MODEL, HUBERT_LAYER, RANDOM_STATE, LABEL_MAP, LABEL_NAMES,
    LABEL_FAMILIES, AUDIO_EXTS,
)

# ------------------------------------------------------------------ rutas P3
# Los resultados de P3 se guardan dentro de src/prueba3/results/
# y los caches en src/prueba3/data/processed/
# Asi todo lo de P3 queda autocontenido dentro de su carpeta.
P3_DIR     = _HERE
RESULTS_P3 = P3_DIR / "results"
FIGURES_P3 = RESULTS_P3 / "figures"
TABLES_P3  = RESULTS_P3 / "tables"
REPORTS_P3 = RESULTS_P3 / "reports"
PROC_P3    = P3_DIR / "data" / "processed"

for _d in [FIGURES_P3, TABLES_P3, REPORTS_P3, PROC_P3]:
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------- etiquetas excluidas
# Excluimos fondo (S) y clases con muy pocos ejemplos que no tienen masa
# suficiente para formar un cluster propio con ninguna representacion.
# L-H (24) y L-O (7) se excluyen porque 1 cluster de 15 muestras no es
# estadisticamente significativo y distorsiona las metricas externas.
EXCLUDE_LABELS_P3 = {"S", "L-H", "L-O"}

# ---------------------------------------------------- balanceo por submuestreo
# Cuantas muestras maximo por clase antes del clustering.
# Si None, no se aplica submuestreo (igual que pruebas 1 y 2).
# Valor elegido: mediana del N de clases activas ~ 363 (L-P).
# Esto reduce L-S1 de 4506 a 363 y L-S2 de 3271 a 363,
# dando a todas las clases el mismo peso en la geometria del espacio.
MAX_SAMPLES_PER_CLASS = 363

# --------------------------------------- K por familia (clustering jerarquico)
# Cuantos clusters usar dentro de cada familia.
# Se elige igual al numero de etiquetas activas en esa familia
# (las que tienen N >= MIN_SAMPLES tras el submuestreo).
MIN_SAMPLES = 30   # umbral minimo de muestras para incluir una etiqueta

FAMILIAS_K = {
    # Ladridos: L-S1, L-S2, L-A, L-P, L-TA, L-PA, L-S3 = 7 etiquetas activas
    # (L-H y L-O excluidos por N muy bajo)
    "Ladridos":  7,
    # Chillidos: CH-N, CH-P = 2 etiquetas
    "Chillidos": 2,
    # Grunidos:  GR-N, GR-P = 2 etiquetas
    "Grunidos":  2,
}

# Metodo de clustering (igual que pruebas 1 y 2 para comparabilidad)
CLUSTERING_METHOD = "kmeans"