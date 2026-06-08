# Prueba 3 - Balanceo + Clustering jerarquico por familia

Carpeta completamente independiente de las pruebas 1 y 2.
No sobreescribe ningun archivo del proyecto base.

---

## Motivacion

Las pruebas 1 y 2 producen vocabularios dominados por L-S1 y L-S2 porque el corpus tiene tres problemas acumulados:

| Problema | Detalle |
|---|---|
| Desbalance extremo | Ratio 1385x entre la clase mayor (S, 9696) y la menor (L-O, 7) |
| Dominancia del fondo | S representa el 48.1% del corpus y no es vocalizacion |
| Competencia entre familias | Ladridos (89% de vocalizaciones) absorben todos los clusters globales |

La hipotesis de esta prueba es que si eliminamos el fondo, balanceamos las clases y hacemos clustering dentro de cada familia por separado, los clusters deberan alinearse mejor con las etiquetas semanticas reales.

---

## Estrategias aplicadas

| Estrategia | Descripcion | Justificacion |
|---|---|---|
| A | Excluir S, L-H, L-O | S no es vocalizacion; L-H (24) y L-O (7) no tienen masa suficiente para un cluster estadisticamente significativo |
| B | Submuestreo: max 363 muestras/clase | Mediana del N de clases activas; da igual peso a todas las clases en la geometria del espacio |
| C | Clustering jerarquico por familia | Garantiza que Chillidos y Grunidos tengan sus propios clusters independientemente de cuantos ladridos existan |

---

## Estructura

```
prueba3/
    config_p3.py              configuracion independiente
    utils_p3.py               balanceo, split por familia, remap de etiquetas
    prueba3_mfcc.py           Prueba 3A: MFCC + estrategias
    prueba3_hubert.py         Prueba 3B: HuBERT + estrategias
    prueba3_comparacion.py    comparacion P1/P2 vs P3
    README_p3.md              este archivo
    results/
        figures/              figuras de P3
        tables/               CSVs y LaTeX de P3
        reports/              reportes de texto de P3
    data/processed/           caches .npy de P3 (separados de P1/P2)
```

---

## Como ejecutar

Desde src/prueba3/:

```bash
python prueba3_mfcc.py
python prueba3_hubert.py
python prueba3_comparacion.py
```

O desde src/:

```bash
python prueba3/prueba3_mfcc.py
python prueba3/prueba3_hubert.py
python prueba3/prueba3_comparacion.py
```

---

## Parametros clave (config_p3.py)

| Parametro | Valor | Justificacion |
|---|---|---|
| EXCLUDE_LABELS_P3 | {S, L-H, L-O} | S es fondo; L-H/L-O tienen N < 30 |
| MAX_SAMPLES_PER_CLASS | 363 | Mediana del N de clases activas (L-P tiene exactamente 363) |
| MIN_SAMPLES | 30 | Umbral minimo para incluir una etiqueta tras el submuestreo |
| FAMILIAS_K | Ladridos:7, Chillidos:2, Grunidos:2 | Igual al numero de etiquetas activas por familia |

---

## Resultados

### Comparacion global P1/P2 vs P3

Los valores de P3 son medias ponderadas por N de familia (Ladridos N=1847, Chillidos N=458).

| Experimento | Silhouette | NMI | ARI | Pureza |
|---|---:|---:|---:|---:|
| P1 MFCC (global) | 0.0666 | 0.0864 | 0.0599 | 0.4584 |
| P2 HuBERT (global) | 0.1351 | 0.0312 | 0.0255 | 0.4415 |
| **P3 MFCC (familia)** | 0.1126 | **0.2188** | **0.1528** | **0.5467** |
| P3 HuBERT (familia) | **0.1873** | 0.0587 | 0.0514 | 0.4191 |

### Mejoras de P3 respecto a P1/P2

| Metrica | P1 MFCC -> P3 MFCC | P2 HuBERT -> P3 HuBERT |
|---|---|---|
| NMI | 0.0864 -> 0.2188 (+153%) | 0.0312 -> 0.0587 (+88%) |
| ARI | 0.0599 -> 0.1528 (+155%) | 0.0255 -> 0.0514 (+102%) |
| Pureza | 0.4584 -> 0.5467 (+19%) | 0.4415 -> 0.4191 (-5%) |

### Vocabulario P3 MFCC — Ladridos

![Vocabulario MFCC Ladridos](results/figures/vocab_p3_mfcc_ladridos.png)

| Cluster | Etiqueta dominante | Pureza | N |
|---:|---|---:|---:|
| C0 | L-TA | **0.95** | 95 |
| C1 | L-P | **0.96** | 268 |
| C2 | L-A | 0.33 | 510 |
| C3 | L-A | 0.39 | 202 |
| C4 | L-S1 | 0.61 | 283 |
| C5 | L-A | 0.39 | 44 |
| C6 | L-S2 | 0.25 | 445 |

Los clusters C0 y C1 son el resultado mas destacado de todo el experimento: pureza 0.95 y 0.96 respectivamente, descubiertos sin usar las etiquetas en ningún momento.

### Vocabulario P3 MFCC — Chillidos

![Vocabulario MFCC Chillidos](results/figures/vocab_p3_mfcc_chillidos.png)

| Cluster | Etiqueta dominante | Pureza | N |
|---:|---|---:|---:|
| C0 | CH-N | 0.80 | 402 |
| C1 | CH-N | 0.73 | 56 |

Ambos clusters quedan dominados por CH-N. CH-P no forma un cluster propio.

### Vocabulario P3 HuBERT — Ladridos

![Vocabulario HuBERT Ladridos](results/figures/vocab_p3_hubert_ladridos.png)

| Cluster | Etiqueta dominante | Pureza | N |
|---:|---|---:|---:|
| C0 | L-P | 0.47 | 367 |
| C1 | L-TA | 0.42 | 182 |
| C2 | L-S1 | 0.30 | 399 |
| C3 | L-S2 | 0.25 | 134 |
| C4 | L-S1 | 0.24 | 429 |
| C5 | L-A | 0.32 | 84 |
| C6 | L-A | 0.27 | 252 |

HuBERT si identifica L-P y L-TA como etiquetas dominantes en C0 y C1, pero con purezas mucho menores que MFCC (0.47/0.42 frente a 0.95/0.96).

---

## Heatmaps de confusion

### MFCC Ladridos
![Confusion MFCC Ladridos](results/figures/confusion_p3_mfcc_ladridos.png)

La diagonal de C0 (L-TA, 0.95) y C1 (L-P, 0.96) destaca claramente en azul oscuro. El resto de clusters muestra mezcla entre L-S1, L-S2 y L-A, que son los tres tipos de ladrido de alerta ante extrano: semanticamente distintos pero acusticamente solapados.

### MFCC Chillidos
![Confusion MFCC Chillidos](results/figures/confusion_p3_mfcc_chillidos.png)

Ambos clusters tienen proporcion mayoritaria de CH-N (0.80 y 0.73). La columna CH-P es siempre minoritaria, lo que indica que CH-P y CH-N no tienen firma acustica claramente separable con MFCC.

### HuBERT Ladridos
![Confusion HuBERT Ladridos](results/figures/confusion_p3_hubert_ladridos.png)

La matriz es mucho mas uniforme que la de MFCC. Ningun cluster concentra una etiqueta con claridad, lo que explica el NMI=0.0723 y ARI=0.0552 de HuBERT en esta familia.

### HuBERT Chillidos
![Confusion HuBERT Chillidos](results/figures/confusion_p3_hubert_chillidos.png)

Patron identico al de MFCC: ambos clusters dominados por CH-N.

---

## Silhouette scores por K

### MFCC Ladridos
![Silhouette MFCC Ladridos](results/figures/silhouette_p3_mfcc_ladridos.png)

El K optimo matematico es K=3, pero el K semantico es K=7. A K=7 el Silhouette es 0.056, muy bajo, lo que indica que los 7 tipos de ladrido no forman clusters geometricamente separados. La estructura semantica existe pero no se refleja en compacidad geometrica.

### MFCC Chillidos
![Silhouette MFCC Chillidos](results/figures/silhouette_p3_mfcc_chillidos.png)

K=2 es claramente el optimo (0.341), consistente con el K semantico. Esto confirma que los chillidos forman dos grupos acusticos bien separados, aunque ambos esten dominados por CH-N.

### HuBERT Ladridos
![Silhouette HuBERT Ladridos](results/figures/silhouette_p3_hubert_ladridos.png)

K=2 es el optimo (0.259). A K=7 el Silhouette cae a 0.139. HuBERT ve los ladridos como 2 grupos, no como 7.

### HuBERT Chillidos
![Silhouette HuBERT Chillidos](results/figures/silhouette_p3_hubert_chillidos.png)

K=2 es el optimo (0.381), el mas alto de todos los experimentos de chillidos. HuBERT separa los chillidos en dos grupos compactos, aunque esos grupos no corresponden a CH-N vs CH-P.

---

## Conclusiones

### 1. La hipotesis del desbalance era correcta (para MFCC)

El NMI de MFCC pasa de 0.0864 a 0.2188 (+153%) y el ARI de 0.0599 a 0.1528 (+155%). Esto demuestra que el bajo rendimiento de la Prueba 1 no se debia a que los MFCCs fueran una representacion inadecuada, sino al efecto del desbalance y la competencia entre familias. Con las condiciones corregidas, MFCC recupera capacidad discriminativa real.

### 2. Dos etiquetas tienen firma acustica perfectamente reconocible

Los clusters C0 (L-TA, pureza 0.95) y C1 (L-P, pureza 0.96) del vocabulario MFCC de Ladridos son el resultado mas relevante de todo el proyecto. El sistema descubrio automaticamente, sin usar las etiquetas, que:

- **L-TA (ladrido de tristeza/ansiedad)** tiene una firma espectral radicalmente distinta al resto: vocalizaciones sostenidas, de frecuencia media-alta, sin la impulsividad de los ladridos de alerta.
- **L-P (ladrido de juego)** tambien es acusticamente unico: ladridos cortos, agudos y repetitivos con patron temporal muy estereotipado (varianza de duracion minima, como confirmo el EDA).

Esto valida que el enfoque de clustering no supervisado puede descubrir patrones semanticamente significativos cuando el problema esta bien condicionado.

### 3. MFCC supera consistentemente a HuBERT en alineacion semantica

En las tres pruebas, MFCC gana a HuBERT en NMI, ARI y Pureza. HuBERT gana en Silhouette, lo que indica que forma clusters geometricamente mas compactos, pero esa compacidad no corresponde a las etiquetas semanticas del protocolo. Los embeddings de HuBERT preentrenado en voz humana (LibriSpeech) parecen organizar las vocalizaciones caninas segun propiedades acusticas generales (energia, timbre del sujeto, condicion de grabacion) que no coinciden con la taxonomia conductual CICESE-UT3.

Para que HuBERT iguale o supere a MFCC en metricas externas seria necesario fine-tuning en vocalizaciones caninas, que es exactamente lo que hacen Li et al. (2024) con dos rondas de preentrenamiento.

### 4. Los ladridos de alerta siguen siendo el problema irreducible

L-S1, L-S2 y L-A representan el 60% de las vocalizaciones activas y son acusticamente muy similares entre si (todos son ladridos ante un extrano, variando solo en intensidad y contexto). Incluso con balanceo y clustering por familia, los clusters que los contienen tienen purezas bajas (0.25-0.39). Esto sugiere que la distincion entre estos tres tipos es principalmente conductual y contextual, no espectral, lo que hace dificil separarlos con representaciones acusticas puras.

### 5. CH-P y CH-N no son separables acusticamente

En todas las configuraciones probadas (MFCC global, HuBERT global, MFCC por familia, HuBERT por familia), los chillidos positivos y negativos no forman clusters separados. Ambas clases quedan mezcladas en los mismos clusters, siempre dominados por CH-N (que tiene 4x mas muestras que CH-P incluso tras el submuestreo). La hipotesis mas probable es que el contexto emocional (positivo vs negativo) no modifica suficientemente las propiedades espectrales del chillido para que sean separables sin informacion contextual adicional.

