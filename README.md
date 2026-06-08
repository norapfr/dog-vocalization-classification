# Análisis Exploratorio del Corpus de Vocalizaciones Caninas
### *Mescalina Bark ID Database — CICESE-UT³*

---

> **Atribución requerida:**
> "The Mescalina Bark ID Data Base is a property of **Efecto Mescalina SAPI de CV**."
> "We like to thank **Dr. Humberto Pérez-Espinosa**, for their dedication of the collection of the Mescalina Bark ID data base."
>
> **Cita obligatoria:**
> Pérez-Espinosa, H., Reyes-Meza, V., Aguilar-Benitez, E., & Sanzón-Rosas, Y. M. (2018). *Automatic individual dog recognition based on the acoustic properties of its barks*. **Journal of Intelligent & Fuzzy Systems**, 34(5), pp. 3273–3280.

---

## Índice

1. [Descripción del corpus](#1-descripción-del-corpus)
2. [Estructura de la base de datos](#2-estructura-de-la-base-de-datos)
3. [Estadísticas generales](#3-estadísticas-generales)
4. [Distribución por etiqueta](#4-distribución-por-etiqueta)
5. [Distribución por familia de vocalización](#5-distribución-por-familia-de-vocalización)
6. [Análisis de duración de segmentos](#6-análisis-de-duración-de-segmentos)
7. [Contribución por sujeto](#7-contribución-por-sujeto)
8. [Análisis de desbalance de clases](#8-análisis-de-desbalance-de-clases)
9. [Inspección acústica por etiqueta](#9-inspección-acústica-por-etiqueta)
10. [Implicaciones para el modelado](#10-implicaciones-para-el-modelado)
11. [Flujo del experimento](#11-flujo-del-experimento)
12. [Uso del código](#12-uso-del-código)
13. [Licencia y atribución](#13-licencia-y-atribución)

---

## 1. Descripción del corpus

El **Mescalina Bark ID Database** es un corpus de vocalizaciones caninas recopilado por el grupo CICESE-UT³ con el propósito de desarrollar sistemas automáticos de reconocimiento e identificación de perros a partir de sus ladridos. La base de datos fue diseñada para cubrir un amplio espectro de contextos emocionales y conductuales del perro doméstico, grabados en condiciones naturales dentro y fuera del domicilio del propietario.

Las grabaciones se realizaron con una **videocámara Sony HDR-CX405** y un **dispositivo Bluetooth manos libres** fijado al collar del perro para capturar el audio a corta distancia. Los videos fueron segmentados automáticamente con un script Python (`segmentador.py`) y clasificados manualmente por etiqueta semántica, generando segmentos de audio individuales de duración variable.

El corpus analizado corresponde a la versión procesada y segmentada del **protocolo 2017**, con 14 categorías semánticas y 91 sujetos caninos de razas pequeñas (Chihuahua, French Poodle, Schnauzer y cruces).

---

## 2. Estructura de la base de datos

Cada sujeto dispone de una carpeta raíz con el formato `NOMBRE_FECHA/` que contiene subcarpetas por tipo de vocalización:

```
vocab_animales/
└── MAMAFISGON_120717/
    ├── L-S1/    ← Ladrido normal ante un extraño
    ├── L-S2/    ← Ladrido muy agresivo ante un extraño
    ├── L-S3/    ← Ladrido de temor ante un extraño
    ├── L-A/     ← Ladrido por agresión al dueño
    ├── L-PA/    ← Ladrido por estimulación al paseo
    ├── L-P/     ← Ladrido durante el juego
    ├── L-O/     ← Ladrido no clasificado
    ├── L-TA/    ← Ladrido de tristeza/ansiedad
    ├── L-H/     ← Ladrido llegada del dueño a casa
    ├── CH-P/    ← Chillido positivo (durante el juego)
    ├── CH-N/    ← Chillido negativo (presencia de extraño)
    ├── GR-P/    ← Gruñido positivo (durante el juego)
    ├── GR-N/    ← Gruñido negativo (presencia de extraño)
    └── S/       ← Sonidos de fondo (no vocalización)
```

Los estímulos aplicados durante la grabación siguieron el **protocolo estandarizado CICESE-UT³** con 11 situaciones controladas: presencia de extraño, agresión simulada al perro y al dueño, palabras de cariño, rascado, juego, llegada a casa, paseo, separación y agresión en parque.

---

## 3. Estadísticas generales

| Parámetro | Valor |
|---|---|
| **Total de segmentos de audio** | 20 138 |
| **Sujetos únicos (perros)** | 91 |
| **Etiquetas semánticas** | 14 |
| **Duración total del corpus** | 417.0 min (≈ 6.95 h) |
| **Duración media por segmento** | 1.242 s |
| **Duración mediana por segmento** | 0.747 s |
| **Duración mínima** | 0.039 s |
| **Duración máxima** | 68.056 s |
| **Ratio de desbalance (max/min clases)** | 1 385× |
| **Entropía normalizada de clases** | 0.569 |

El corpus totaliza **6.95 horas de audio** distribuidas en 20 138 segmentos cortos. La marcada diferencia entre media (1.24 s) y mediana (0.75 s) indica una distribución fuertemente sesgada a la derecha, con una cola larga de segmentos prolongados, principalmente en la categoría de sonidos de fondo (`S`), que alcanza los 68 s.

---

## 4. Distribución por etiqueta

![Distribución por etiqueta](results/figures/01_label_distribution.png)

*Figura 1. Distribución del número de segmentos por etiqueta semántica. Las barras están coloreadas por familia de vocalización: azul (ladridos), verde (chillidos), naranja/rojo (gruñidos) y gris (fondo).*

| Etiqueta | Nombre | N segmentos | % | Media dur. (s) | σ (s) |
|---|---|---:|---:|---:|---:|
| S | Sonido de fondo | 9 696 | 48.1 | 1.510 | 2.750 |
| L-S1 | Ladrido extraño | 4 506 | 22.4 | 0.843 | 0.785 |
| L-S2 | Ladrido extraño agresivo | 3 271 | 16.2 | 1.035 | 1.246 |
| L-A | Ladrido agresión al dueño | 777 | 3.9 | 1.173 | 1.491 |
| GR-N | Gruñido negativo | 542 | 2.7 | 1.122 | 0.853 |
| CH-N | Chillido negativo | 413 | 2.0 | 1.563 | 2.665 |
| L-P | Ladrido juego | 363 | 1.8 | 1.225 | 0.532 |
| L-TA | Ladrido ansiedad | 280 | 1.4 | 0.693 | 0.735 |
| CH-P | Chillido positivo | 95 | 0.5 | 1.592 | 2.291 |
| L-PA | Ladrido paseo | 61 | 0.3 | 1.367 | 1.238 |
| L-S3 | Ladrido de temor | 54 | 0.3 | 0.835 | 0.821 |
| GR-P | Gruñido positivo | 49 | 0.2 | 1.559 | 2.129 |
| L-H | Ladrido llegada del dueño | 24 | 0.1 | 1.092 | 0.856 |
| L-O | Ladrido otro | 7 | 0.0 | 0.869 | 0.800 |

Las tres etiquetas más frecuentes (`S`, `L-S1`, `L-S2`) concentran el **86.7 %** del total de segmentos. Esta distribución refleja fielmente el protocolo de grabación: los estímulos de presencia de extraño y agresión fueron los más efectivos para provocar respuestas vocales, mientras que los estímulos de juego, paseo y llegada del dueño generaron vocalizaciones más esporádicas.

---

## 5. Distribución por familia de vocalización

![Distribución por familia](results/figures/02_family_pie.png)

*Figura 2. Proporción de segmentos por familia semántica. Los ladridos representan casi la mitad de las vocalizaciones reales; chillidos y gruñidos son clases minoritarias acústicamente distintas.*

| Familia | N segmentos | % |
|---|---:|---:|
| Fondo (S) | 9 696 | 48.1 |
| Ladridos | 9 343 | 46.4 |
| Gruñidos | 591 | 2.9 |
| Chillidos | 508 | 2.5 |

Los **ladridos** constituyen el 89.4 % de las vocalizaciones reales (excluyendo fondo), consistente con la etología canina: el ladrido es la vocalización más versátil y frecuente del perro doméstico. Los **chillidos y gruñidos**, aunque con menor representación cuantitativa, son acústicamente muy distintos y tienen alta relevancia semántica para inferir el estado emocional del animal.

---

## 6. Análisis de duración de segmentos

![Distribución de duración](results/figures/03_duration_boxplot.png)

*Figura 3. Distribución de la duración en segundos por etiqueta (boxplot). Los valores atípicos extremos corresponden principalmente a la clase S (sonidos de fondo continuos de hasta 68 s) y a chillidos prolongados.*

### Estadísticos descriptivos completos

| Etiqueta | Media (s) | σ (s) | P25 (s) | Mediana (s) | P75 (s) | Máx (s) |
|---|---:|---:|---:|---:|---:|---:|
| S | 1.510 | 2.750 | 0.475 | 0.800 | 1.519 | **68.056** |
| CH-N | 1.563 | 2.665 | 0.622 | 0.800 | 1.289 | 22.921 |
| CH-P | 1.592 | 2.291 | 0.512 | 0.753 | 1.516 | 14.980 |
| GR-P | 1.559 | 2.129 | 0.485 | 0.848 | 1.642 | 12.254 |
| L-A | 1.173 | 1.491 | 0.462 | 0.740 | 1.297 | 13.585 |
| L-P | **1.225** | **0.532** | 0.950 | 1.150 | 1.500 | 3.950 |
| L-PA | 1.367 | 1.238 | 0.646 | 0.950 | 1.705 | 5.808 |
| L-S2 | 1.035 | 1.246 | 0.405 | 0.700 | 1.120 | 22.407 |
| L-S1 | 0.843 | 0.785 | 0.513 | 0.700 | 0.900 | 14.897 |
| L-TA | 0.693 | 0.735 | 0.204 | 0.528 | 0.768 | 5.430 |
| L-S3 | 0.835 | 0.821 | 0.402 | 0.545 | 0.802 | 4.312 |
| GR-N | 1.122 | 0.853 | 0.548 | 0.861 | 1.419 | 5.532 |
| L-H | 1.092 | 0.856 | 0.364 | 1.026 | 1.487 | 3.412 |
| L-O | 0.869 | 0.800 | 0.308 | 0.623 | 1.186 | 2.302 |

**Observaciones clave:**

- La clase `L-P` (ladrido durante el juego) es la más **homogénea en duración** (σ = 0.53 s), lo que sugiere un patrón temporal estereotipado para esta conducta.
- `S`, `CH-N` y `CH-P` presentan las mayores varianzas, indicando segmentos muy heterogéneos que van de eventos muy breves hasta grabaciones continuas prolongadas.
- La mediana de todas las clases cae entre 0.5 y 1.2 s, consistente con la duración típica de una vocalización canina individual.
- El rango intercuartílico estrecho de `L-S1` (IQR = 0.39 s) apunta a ladridos cortos y repetitivos, característicos de la respuesta al extraño.

---

## 7. Contribución por sujeto

![Heatmap sujeto × etiqueta](results/figures/04_heatmap_dog_label.png)

*Figura 4. Heatmap de la distribución de segmentos por sujeto (top-25) y etiqueta. Las celdas más oscuras indican mayor número de segmentos. Las líneas blancas separan familias de etiquetas.*

### Top-15 sujetos por número de segmentos

| Sujeto | N segmentos | Etiquetas distintas | Duración total (min) |
|---|---:|---:|---:|
| MESTIZOS | 671 | 3 | 8.3 |
| DOMINO | 573 | 5 | 9.5 |
| PEQUE | 564 | 4 | 7.2 |
| CHABELA | 552 | 6 | 8.4 |
| CACHITO | 523 | 7 | 8.8 |
| MUÑE | 520 | 5 | 13.4 |
| MEGARA | 512 | **12** | 9.2 |
| LILY | 511 | 8 | 11.4 |
| TURUGUS | 496 | 7 | 8.2 |
| KATY | 495 | 3 | 14.6 |
| ANTARES | 469 | 3 | 7.0 |
| PERRY | 467 | 7 | 11.8 |
| ZARA | 449 | 7 | 7.7 |
| MAIKY | 442 | 6 | 6.6 |
| CAMPANA | 398 | 5 | 6.7 |

**MEGARA** es el sujeto con mayor diversidad de etiquetas (12 de 14 posibles), convirtiéndola en el individuo más representativo para análisis multi-clase. En contraste, sujetos como **CHEVE**, **GRETA** o **KIWI** solo contribuyen con una etiqueta, limitando su utilidad para tareas supervisadas.

La distribución de segmentos por sujeto es marcadamente asimétrica: el 20 % de los perros aporta aproximadamente el 60 % de los segmentos totales, consecuencia natural del protocolo donde la reactividad individual del animal determina el volumen de material obtenido.

---

## 8. Análisis de desbalance de clases

El corpus presenta un **desbalance severo** con implicaciones directas para el modelado:

| Métrica | Valor | Interpretación |
|---|---|---|
| Ratio de desbalance (max/min) | **1 385×** | S (9 696 muestras) vs. L-O (7 muestras) |
| Entropía normalizada | **0.569** | 1.0 = distribución perfectamente uniforme |
| Clases con N < 100 | **4** | GR-P, L-H, L-O, L-PA |
| Clases con N > 1 000 | **3** | S, L-S1, L-S2 |

Una entropía normalizada de 0.569 sobre 14 clases indica que la distribución dista significativamente del equilibrio uniforme. El contraste entre las tres clases mayoritarias (S, L-S1, L-S2) que suman el 86.7 % del corpus y las cuatro clases con menos de 100 muestras es el principal reto de esta base de datos para tareas de aprendizaje automático.

**Estrategias recomendadas:**

1. **Exclusión de `S`**: los segmentos de fondo no representan vocalización canina y conviene tratarlos como clase de rechazo independiente.
2. **Oversampling** (SMOTE o augmentación de audio: pitch shifting, time stretching, adición de ruido) para clases con N < 100.
3. **Pesos de clase inversos** en la función de pérdida al entrenar clasificadores supervisados.
4. **Métricas macro** (F1-macro, balanced accuracy) en lugar de accuracy global para no enmascarar el rendimiento en clases minoritarias.

---

## 9. Inspección acústica por etiqueta

### 9.1 Formas de onda

![Galería de formas de onda](results/figures/05_waveform_gallery.png)

*Figura 5. Ejemplos representativos de forma de onda temporal para cada etiqueta. Se selecciona el segmento cuya duración es la más cercana a la mediana de su clase.*

Las formas de onda revelan diferencias cualitativas entre familias:

- **Ladridos (L-S1, L-S2, L-A)**: ráfagas de energía bien delimitadas con períodos de silencio entre ellas, consistentes con la naturaleza impulsiva del ladrido.
- **L-S2 vs. L-S1**: el ladrido muy agresivo muestra envolventes de mayor amplitud sostenida; el extraño normal presenta ráfagas más cortas y separadas.
- **Chillidos (CH-N, CH-P)**: estructura continua y tonal, con modulación de amplitud más gradual.
- **Gruñidos (GR-N, GR-P)**: baja amplitud con textura rugosa y sin modulación impulsiva clara.
- **L-TA (ansiedad)**: ráfagas repetitivas regulares con patrón rítmico propio de la vocalización de separación.
- **S (fondo)**: amplitud aproximadamente constante, ruido de banda ancha sin estructura temporal definida.

### 9.2 Espectrogramas Mel

![Galería de espectrogramas](results/figures/06_spectrogram_gallery.png)

*Figura 6. Espectrogramas Mel (escala logarítmica de frecuencia, colormap magma) para un ejemplo representativo de cada etiqueta.*

El análisis espectral confirma y enriquece las diferencias observadas en las formas de onda:

- **L-S1 / L-S2**: energía concentrada en bandas bajas y medias (200–2 000 Hz) con armónicos visibles y variación temporal asociada a cada ladrido individual.
- **CH-N / CH-P**: energía sostenida en bandas medias-altas (1 000–4 000 Hz) con estructura tonal más pura, propia de chillidos de tonalidad elevada.
- **GR-N / GR-P**: actividad espectral distribuida en las bandas bajas (< 1 000 Hz) con textura rugosa en tiempo-frecuencia, reflejo de la naturaleza fricativa del gruñido.
- **L-TA**: patrón temporal repetitivo con armónicos bien definidos, consistente con el carácter rítmico del ladrido de ansiedad.
- **S (fondo)**: energía distribuida homogéneamente en todo el espectro sin estructura definida, lo que lo distingue visualmente del resto de clases.

Estas diferencias espectrales son el fundamento acústico para esperar que representaciones como los **MFCCs** (que modelan la envolvente espectral en escala Mel) y los **embeddings HuBERT** (que capturan representaciones contextuales profundas) sean discriminativas en la tarea de clustering semántico.

---

## 10. Implicaciones para el modelado

Con base en el EDA, se identifican los siguientes puntos críticos para las fases experimentales de clustering:

### 10.1 Clases activas para los experimentos

Excluyendo `S` y las clases con N < 50, las clases activas son:

| Código | Nombre | N |
|---|---|---:|
| L-S1 | Ladrido extraño | 4 506 |
| L-S2 | Ladrido extraño agresivo | 3 271 |
| L-A | Ladrido agresión | 777 |
| GR-N | Gruñido negativo | 542 |
| CH-N | Chillido negativo | 413 |
| L-P | Ladrido juego | 363 |
| L-TA | Ladrido ansiedad | 280 |

**Total: 10 152 segmentos / 7 clases** activas.

### 10.2 Configuración de preprocesado

| Parámetro | Valor | Justificación |
|---|---|---|
| Frecuencia de muestreo | 16 000 Hz | Compatible con HuBERT preentrenado |
| Normalización | Pico a ±1 | Elimina variabilidad de ganancia entre grabaciones |
| Duración fija | 5.0 s | Truncado/relleno con ceros; cubre el P95 de duración real |
| MFCC | 40 coeficientes + Δ + ΔΔ | Vector de 124 dimensiones por segmento |
| HuBERT | Capa -1 (última) | Representación semántica más abstracta |

### 10.3 Métricas de evaluación del clustering

| Métrica | Tipo | Rango | Mejor valor |
|---|---|---|---|
| Silhouette score | Interna | [−1, 1] | 1 |
| NMI | Externa | [0, 1] | 1 |
| ARI | Externa | [−1, 1] | 1 |
| Pureza de cluster | Externa | [0, 1] | 1 |

---

## 11. Flujo del experimento

```
vocab_animales/
  PERRO_FECHA/ETIQUETA/*.wav
        │
        ▼
  01_eda.py  ──────────────────────────► results/figures/ + tables/ + reports/
  (inventario + estadísticas + figuras)
        │
        ▼
  02_prueba_mfcc.py
  (MFCCs 124 dims → K-Means/GMM → vocabulario desambiguado)
        │
        ▼
  03_prueba_hubert.py
  (HuBERT 768 dims → K-Means/GMM → vocabulario desambiguado)
        │
        ▼
  04_comparacion.py
  (Silhouette / NMI / ARI / Pureza → tabla LaTeX para paper)
```

---

## 12. Uso del código

### Instalación

```bash
pip install -r requirements.txt
```

### Ejecución

```bash
# Desde la carpeta src/ del proyecto
cd vocab_animales/src

# 1. Análisis exploratorio (reproduce todas las figuras de este documento)
python 01_eda.py

# Con ruta explícita (recomendado en Windows):
python 01_eda.py --data_dir "C:/Users/HP/Desktop/dream/animales/vocab_animales"

# Más rápido, sin calcular duración de archivos:
python 01_eda.py --no_duration

# 2. Prueba 1 — MFCCs
python 02_prueba_mfcc.py

# 3. Prueba 2 — HuBERT
python 03_prueba_hubert.py

# 4. Comparación final
python 04_comparacion.py
```

### Estructura de salidas

```
results/
├── figures/
│   ├── 01_label_distribution.png
│   ├── 02_family_pie.png
│   ├── 03_duration_boxplot.png
│   ├── 04_heatmap_dog_label.png
│   ├── 05_waveform_gallery.png
│   ├── 06_spectrogram_gallery.png
│   ├── elbow_prueba_1_mfcc.png
│   ├── silhouette_prueba_1_mfcc.png
│   ├── tsne_prueba_1_mfcc.png
│   ├── confusion_prueba_1_mfcc.png
│   ├── tsne_prueba_2_hubert.png
│   ├── confusion_prueba_2_hubert.png
│   └── comparacion_mfcc_vs_hubert.png
├── tables/
│   ├── eda_per_label.csv
│   ├── eda_per_dog.csv
│   ├── metrics_mfcc.csv
│   ├── metrics_hubert.csv
│   └── comparacion_final.tex    ← tabla lista para pegar en LaTeX/Word
└── reports/
    ├── eda_summary.txt
    └── comparacion_final.txt
```

---

## 13. Licencia y atribución

Este trabajo utiliza la **Mescalina Bark ID Database**, propiedad de **Efecto Mescalina SAPI de CV**. Su uso en publicaciones científicas requiere incluir la siguiente mención:

> "The Mescalina Bark ID Data Base is a property of Efecto Mescalina SAPI de CV."
> "We like to thank Dr. Humberto Pérez-Espinosa, for their dedication of the collection of the Mescalina Bark ID data base."

Y citar el trabajo original:

```bibtex
@article{perezespinosa2018dog,
  author  = {P{\'{e}}rez-Espinosa, Humberto and Reyes-Meza, Ver{\'{o}}nica
             and Aguilar-Benitez, Emilio and Sanz{\'{o}}n-Rosas, Yetlanezi M.},
  title   = {Automatic individual dog recognition based on the acoustic
             properties of its barks},
  journal = {Journal of Intelligent \& Fuzzy Systems},
  volume  = {34},
  number  = {5},
  pages   = {3273--3280},
  year    = {2018}
}
```

El código de análisis de este repositorio se distribuye bajo licencia **MIT** para uso académico y de investigación.

---

*Documento generado como parte del proyecto de investigación sobre reconocimiento y clasificación de vocalizaciones caninas mediante representaciones MFCCs y embeddings HuBERT con clustering no supervisado — CICESE-UT³.*
