# Vocabulario acustico de vocalizaciones caninas

Este proyecto explora si es posible construir un **vocabulario acustico no supervisado** de vocalizaciones caninas a partir de segmentos de audio etiquetados. La idea principal es representar cada audio con caracteristicas acusticas, agruparlos mediante clustering y despues comparar los grupos descubiertos con las etiquetas reales del corpus.

El repositorio contiene dos experimentos actuales:

- **Prueba 1 - MFCC**: representacion acustica clasica basada en coeficientes cepstrales.
- **Prueba 2 - HuBERT**: representacion profunda basada en embeddings de audio.

Los resultados, tablas y figuras que se muestran aqui son los que existen actualmente en `results/`.

## Datos y referencia

Los datos provienen de la **Mescalina Bark ID Database**, utilizada en el estudio:

> Perez-Espinosa, H., Reyes-Meza, V., Aguilar-Benitez, E., & Sanzon-Rosas, Y. M. (2018). *Automatic individual dog recognition based on the acoustic properties of its barks*. Journal of Intelligent & Fuzzy Systems, 34(5), 3273-3280.

Referencia de atribucion incluida en la base de datos:

> "The Mescalina Bark ID Data Base is a property of Efecto Mescalina SAPI de CV."
> "We like to thank Dr. Humberto Perez-Espinosa, for their dedication of the collection of the Mescalina Bark ID data base."

## Objetivo del analisis

El objetivo no es entrenar un clasificador supervisado, sino evaluar si las vocalizaciones forman grupos acusticos reconocibles sin usar las etiquetas durante el agrupamiento. Despues del clustering, las etiquetas reales se usan solo para interpretar los grupos mediante metricas externas como NMI, ARI y pureza.

Este enfoque permite responder preguntas como:

- Si las vocalizaciones con etiquetas similares quedan cerca en el espacio acustico.
- Si MFCC o HuBERT producen grupos mas interpretables.
- Si el desbalance de clases afecta la formacion del vocabulario acustico.
- Que etiquetas aparecen como dominantes en los clusters descubiertos.

## Metodologia general

El flujo del proyecto se divide en cuatro etapas. Primero se hace un analisis exploratorio del corpus para entender volumen, duraciones, etiquetas, perros y desbalance. Despues se extraen representaciones acusticas de cada segmento. En tercer lugar se aplica clustering para descubrir grupos sin usar las etiquetas. Por ultimo, los clusters se comparan contra las etiquetas reales para saber si el vocabulario descubierto tiene interpretacion semantica.

```text
Audios segmentados
      |
      v
01_eda.py
Inventario, estadisticas, distribuciones y visualizaciones acusticas
      |
      v
02_prueba_mfcc.py
MFCC -> clustering -> vocabulario acustico MFCC
      |
      v
03_prueba_hubert.py
HuBERT -> clustering -> vocabulario acustico HuBERT
      |
      v
04_comparacion.py
Comparacion MFCC vs HuBERT con metricas internas y externas
```

La parte importante del diseno experimental es que las etiquetas no se usan para crear los clusters. Las etiquetas aparecen despues, como una herramienta de auditoria: permiten ver si cada cluster descubierto se parece a una categoria real o si mezcla varios tipos de vocalizacion.

## Como leer las metricas

Para interpretar los resultados se usan cuatro metricas:

| Metrica | Que mide | Lectura practica |
|---|---|---|
| Silhouette | Separacion interna de los clusters sin mirar etiquetas | Valores cercanos a 1 indican grupos compactos y separados; valores cercanos a 0 indican solapamiento |
| NMI | Informacion compartida entre clusters y etiquetas reales | 0 indica independencia; 1 indica correspondencia perfecta |
| ARI | Acuerdo entre clusters y etiquetas, corregido por azar | Es mas estricto que NMI; cerca de 0 sugiere poca estructura semantica |
| Pureza | Proporcion de muestras que coinciden con la etiqueta dominante de su cluster | Facil de interpretar, pero sensible al numero y tamano de clusters |

Esta distincion importa porque una representacion puede generar clusters compactos, pero no necesariamente alineados con las categorias humanas. Eso es justo lo que ocurre parcialmente con HuBERT: mejora la separacion interna, pero no mejora la correspondencia con las etiquetas reales.

## Resumen del corpus procesado

El analisis exploratorio actual resume **20,138 segmentos de audio**, correspondientes a **91 perros** y **14 etiquetas**. La duracion total del material procesado es de **417.0 minutos**.

| Metrica | Valor |
|---|---:|
| Archivos totales | 20,138 |
| Perros unicos | 91 |
| Etiquetas presentes | 14 |
| Duracion total | 417.0 min |
| Duracion media | 1.242 s |
| Duracion mediana | 0.747 s |
| Ratio de desbalance | 1,385.14x |
| Entropia normalizada | 0.5687 |

La diferencia entre la duracion media y la mediana indica que la mayoria de segmentos son cortos, pero existen algunos audios bastante largos que elevan el promedio. El ratio de desbalance tambien es muy alto: algunas clases tienen miles de segmentos, mientras que otras tienen muy pocos ejemplos.

Desde el punto de vista de modelado, este resumen ya anticipa el principal problema: el clustering no parte de un corpus equilibrado. Las zonas con mas datos tienen mas capacidad para definir la geometria del espacio acustico, de modo que las clases grandes pueden arrastrar la estructura global y dejar a las clases pequenas sin clusters propios.

## Distribucion de etiquetas

![Distribucion por etiqueta](results/figures/01_label_distribution.png)

La distribucion muestra que el corpus esta dominado por tres clases: `S`, `L-S1` y `L-S2`. En conjunto concentran la mayor parte de los segmentos, por lo que cualquier experimento de clustering queda fuertemente condicionado por estas categorias. Esto es importante porque un modelo no supervisado tiende a formar grupos alrededor de las zonas mas densas del espacio acustico.

| Etiqueta | Segmentos | % |
|---|---:|---:|
| S | 9,696 | 48.1 |
| L-S1 | 4,506 | 22.4 |
| L-S2 | 3,271 | 16.2 |
| L-A | 777 | 3.9 |
| GR-N | 542 | 2.7 |
| CH-N | 413 | 2.0 |
| L-P | 363 | 1.8 |
| L-TA | 280 | 1.4 |
| CH-P | 95 | 0.5 |
| L-PA | 61 | 0.3 |
| L-S3 | 54 | 0.3 |
| GR-P | 49 | 0.2 |
| L-H | 24 | 0.1 |
| L-O | 7 | 0.0 |

Lectura principal:

- `S` es la clase mas grande con **9,696 segmentos**, casi la mitad del corpus.
- `L-S1` y `L-S2` suman **7,777 segmentos**, por lo que los ladridos ante extrano dominan la parte vocal del dataset.
- Las clases `L-H` y `L-O` tienen muy pocos ejemplos, con 24 y 7 segmentos respectivamente.
- El clustering global tiene pocas oportunidades de crear clusters especificos para clases pequenas, salvo que esas clases tengan una firma acustica extremadamente distinta.

## Familias de vocalizacion

![Distribucion por familia](results/figures/02_family_pie.png)

Esta figura agrupa las etiquetas por familias generales. La clase de fondo `S` representa casi la mitad del corpus, mientras que los ladridos forman la mayor parte de las vocalizaciones reales. Los chillidos y grunidos aparecen con mucha menor frecuencia, lo que dificulta que el clustering les asigne grupos propios cuando se trabaja con todos los segmentos.

El reparto por familias muestra una tension clara: semanticamente hay varias familias, pero numericamente el corpus esta concentrado en fondo y ladridos. Esto explica por que los vocabularios descubiertos terminan representando sobre todo `L-S1` y `L-S2`, aunque existan chillidos y grunidos en los datos.

## Duracion de los segmentos

![Duracion por etiqueta](results/figures/03_duration_boxplot.png)

La distribucion de duraciones confirma que el corpus esta formado principalmente por eventos cortos. Algunas etiquetas presentan colas largas, especialmente la clase `S`, que puede contener sonidos de fondo mas prolongados. Esta variabilidad temporal afecta la extraccion de caracteristicas, porque segmentos muy cortos y muy largos deben convertirse a vectores comparables.

Resumen por etiquetas:

| Etiqueta | N | Media (s) | Mediana (s) | Max. (s) |
|---|---:|---:|---:|---:|
| S | 9,696 | 1.510 | 0.800 | 68.056 |
| L-S1 | 4,506 | 0.843 | 0.700 | 14.897 |
| L-S2 | 3,271 | 1.035 | 0.700 | 22.407 |
| L-A | 777 | 1.173 | 0.740 | 13.585 |
| GR-N | 542 | 1.122 | 0.861 | 5.532 |
| CH-N | 413 | 1.563 | 0.800 | 22.921 |
| L-P | 363 | 1.225 | 1.150 | 3.950 |
| L-TA | 280 | 0.693 | 0.528 | 5.430 |
| CH-P | 95 | 1.592 | 0.753 | 14.980 |
| L-PA | 61 | 1.367 | 0.950 | 5.808 |
| L-S3 | 54 | 0.835 | 0.545 | 4.312 |
| GR-P | 49 | 1.559 | 0.848 | 12.254 |
| L-H | 24 | 1.092 | 1.026 | 3.412 |
| L-O | 7 | 0.869 | 0.623 | 2.302 |

Hay dos detalles relevantes. Primero, `L-P` tiene una duracion bastante estable: su media es 1.225 s y su maximo es 3.950 s, mucho menor que el de otras clases. Segundo, `S`, `CH-N`, `L-S2` y `CH-P` presentan colas largas, lo que sugiere mayor heterogeneidad interna o segmentos que capturan eventos mas extendidos.

## Distribucion por perro y etiqueta

![Heatmap perro-etiqueta](results/figures/04_heatmap_dog_label.png)

El heatmap permite ver que no todos los perros aportan ejemplos de todas las etiquetas. Algunos sujetos concentran muchas grabaciones en pocas categorias, mientras que otros tienen mayor variedad. Esto introduce otro tipo de desbalance: ademas del desbalance por clase, tambien existe desbalance por individuo.

Top de perros por numero de segmentos:

| Perro | Segmentos | Etiquetas | Duracion total (s) |
|---|---:|---:|---:|
| MESTIZOS | 671 | 3 | 497.909 |
| DOMINO | 573 | 5 | 570.045 |
| PEQUE | 564 | 4 | 431.777 |
| CHABELA | 552 | 6 | 502.857 |
| CACHITO | 523 | 7 | 525.349 |
| MUNE | 520 | 5 | 801.264 |
| MEGARA | 512 | 12 | 554.829 |
| LILY | 511 | 8 | 681.396 |
| TURUGUS | 496 | 7 | 489.810 |
| KATY | 495 | 3 | 877.090 |

`MEGARA` destaca porque aparece con **12 etiquetas**, lo que la convierte en un sujeto especialmente diverso dentro del corpus. En cambio, otros perros aportan muchos segmentos pero pocas etiquetas. Para un clasificador supervisado, esto seria una alerta de posible sesgo por individuo; para clustering, indica que parte de la estructura puede venir del perro que vocaliza y no solo del tipo de vocalizacion.

## Inspeccion acustica

![Formas de onda](results/figures/05_waveform_gallery.png)

Las formas de onda muestran diferencias temporales entre etiquetas. Los ladridos suelen aparecer como eventos impulsivos y separados; los chillidos tienden a ser mas continuos; y los grunidos presentan una textura distinta, normalmente menos impulsiva.

Esta inspeccion sirve como control cualitativo. Antes de confiar en un embedding o en una metrica, conviene verificar visualmente que los audios contienen patrones diferenciables: energia impulsiva, pausas, eventos sostenidos, amplitudes distintas o cambios de textura temporal.

![Espectrogramas](results/figures/06_spectrogram_gallery.png)

Los espectrogramas permiten observar como se distribuye la energia en frecuencia. Esta vista justifica el uso de representaciones acusticas como MFCC, que resumen la envolvente espectral, y HuBERT, que genera embeddings profundos aprendidos a partir de audio.

En un portafolio, esta parte es importante porque conecta la intuicion acustica con el modelado: no se aplican algoritmos a ciegas, sino que se comprueba que el problema tiene senales observables en tiempo y frecuencia.

## Prueba 1 - MFCC

En la primera experimentacion se extrajeron caracteristicas **MFCC** y se aplico clustering para construir un vocabulario acustico. MFCC es una representacion compacta y tradicional en analisis de audio: resume la forma espectral de cada segmento y suele funcionar bien cuando las diferencias entre sonidos son principalmente acusticas.

La ventaja de MFCC es que produce vectores relativamente pequenos y faciles de comparar. Su limitacion es que resume el audio de forma bastante manual: captura bien timbre y envolvente espectral, pero puede perder informacion temporal fina o contexto acustico complejo. Por eso es una buena linea base para saber cuanto se puede explicar con rasgos acusticos clasicos antes de usar modelos profundos.

### Diagnostico del numero de clusters

![Elbow MFCC](results/figures/elbow_prueba_1_mfcc.png)

La curva elbow ayuda a inspeccionar si existe un punto donde aumentar el numero de clusters deja de aportar una mejora clara. En este experimento se trabaja con un vocabulario de **7 clusters**, buscando un equilibrio entre simplicidad e interpretabilidad.

![Silhouette MFCC](results/figures/silhouette_prueba_1_mfcc.png)

El silhouette de MFCC es **0.0666**, un valor bajo. Esto indica que los clusters no estan bien separados y que muchas muestras quedan en zonas de solapamiento. En terminos practicos, MFCC encuentra cierta estructura, pero no separa de forma limpia las etiquetas semanticas.

Este resultado no invalida el experimento. En clustering con audio real, especialmente con clases desbalanceadas y etiquetas semanticamente cercanas, un silhouette bajo suele indicar que la estructura no tiene fronteras naturales fuertes. Aqui la lectura correcta es que MFCC encuentra agrupaciones parciales, pero el espacio acustico de las etiquetas se mezcla.

### Proyeccion del espacio acustico

![t-SNE MFCC](results/figures/tsne_prueba_1_mfcc.png)

La proyeccion t-SNE permite visualizar en dos dimensiones la geometria aproximada del espacio MFCC. La figura muestra mezcla entre clases y predominio de las etiquetas mayoritarias. Esto coincide con las metricas: el agrupamiento no es aleatorio, pero tampoco produce fronteras claramente separadas.

El t-SNE debe leerse como una ayuda visual, no como una prueba definitiva. Su valor esta en mostrar si existen islas o regiones separadas. En esta prueba, la visualizacion apoya la misma conclusion que las metricas: hay estructura local, pero no una separacion clara de todas las etiquetas.

### Matriz de confusion y vocabulario MFCC

![Matriz de confusion MFCC](results/figures/confusion_prueba_1_mfcc.png)

La matriz de confusion cruza clusters predichos con etiquetas reales. Sirve para interpretar que etiqueta domina cada cluster. En MFCC, los clusters quedan dominados casi exclusivamente por `L-S1` y `L-S2`, lo que refleja la fuerza de las clases mayoritarias.

![Vocabulario MFCC](results/figures/vocab_prueba_1_mfcc.png)

| Cluster | Etiqueta dominante | Pureza | N |
|---:|---|---:|---:|
| 0 | L-S2 | 0.388 | 2,276 |
| 1 | L-S1 | 0.641 | 3,011 |
| 2 | L-S2 | 0.330 | 279 |
| 3 | L-S1 | 0.404 | 1,215 |
| 4 | L-S2 | 0.904 | 115 |
| 5 | L-S1 | 0.390 | 2,391 |
| 6 | L-S1 | 0.307 | 1,155 |

El cluster mas interpretable es **C4**, asociado a `L-S2`, con una pureza de **0.904**, aunque contiene solo 115 segmentos. Los clusters grandes tienen purezas mas bajas, lo que indica que agrupan audios acusticamente parecidos pero semanticamente mezclados.

Lectura por cluster:

- **C1** es el cluster mas grande, con 3,011 segmentos, y esta dominado por `L-S1` con pureza 0.641. Es el grupo MFCC mas fuerte para ladrido normal ante extrano.
- **C4** es pequeno pero muy limpio: 115 segmentos y pureza 0.904 para `L-S2`. Esto sugiere que existe un subconjunto de ladridos agresivos acusticamente muy caracteristico.
- **C0**, **C2**, **C3**, **C5** y **C6** tienen purezas bajas o medias. Estos clusters mezclan varias etiquetas, lo que indica que las fronteras acusticas no coinciden perfectamente con las etiquetas humanas.
- El vocabulario MFCC no cubre de forma dominante chillidos, grunidos o clases minoritarias; el resultado se concentra en `L-S1` y `L-S2`.

| Metrica | Valor |
|---|---:|
| Silhouette | 0.0666 |
| NMI | 0.0864 |
| ARI | 0.0599 |
| Pureza | 0.4584 |

Interpretacion de la prueba MFCC:

- La **pureza de 0.4584** indica que, si cada cluster se etiqueta con su clase dominante, menos de la mitad de las muestras quedan alineadas con esa etiqueta dominante.
- El **NMI de 0.0864** muestra que existe poca informacion compartida entre clusters y etiquetas reales, aunque no es nula.
- El **ARI de 0.0599** confirma que el acuerdo corregido por azar es bajo.
- Aun asi, MFCC produce algunos clusters interpretables, especialmente para subconjuntos de `L-S1` y `L-S2`.

## Prueba 2 - HuBERT

En la segunda experimentacion se usaron embeddings **HuBERT**, una representacion profunda de audio. A diferencia de MFCC, HuBERT no solo resume propiedades espectrales simples, sino que captura patrones aprendidos de audio a mayor escala. La expectativa era que esta representacion pudiera organizar mejor el espacio acustico.

HuBERT es interesante porque parte de un modelo preentrenado en audio. En teoria, sus embeddings pueden capturar patrones que MFCC no representa directamente: contexto temporal, estructura fonetica/acustica y relaciones mas abstractas entre segmentos. En este proyecto se usa como alternativa profunda para comparar contra la linea base clasica.

### Diagnostico del numero de clusters

![Elbow HuBERT](results/figures/elbow_prueba_2_hubert.png)

La curva elbow de HuBERT permite revisar la compactacion de los clusters en el espacio de embeddings. Igual que en MFCC, se mantiene una configuracion comparable de **7 clusters**.

![Silhouette HuBERT](results/figures/silhouette_prueba_2_hubert.png)

HuBERT obtiene un silhouette de **0.1351**, superior al de MFCC. Esto significa que, internamente, los clusters de HuBERT estan algo mejor separados. Aun asi, el valor sigue siendo bajo, por lo que la separacion acustica continua siendo limitada.

La mejora de silhouette indica que HuBERT organiza el espacio de forma mas compacta. Sin embargo, silhouette no sabe nada de las etiquetas reales: solo mide geometria interna. Por tanto, un mejor silhouette no significa automaticamente mejor vocabulario semantico.

### Proyeccion del espacio HuBERT

![t-SNE HuBERT](results/figures/tsne_prueba_2_hubert.png)

La proyeccion t-SNE muestra la organizacion de los embeddings en dos dimensiones. HuBERT genera una estructura interna mas marcada que MFCC, pero esa estructura no se corresponde necesariamente con las etiquetas manuales del corpus.

Esto sugiere que HuBERT podria estar separando propiedades acusticas utiles, pero diferentes de las categorias del dataset. Por ejemplo, puede organizar segmentos por timbre, energia, ruido, duracion efectiva o caracteristicas del sujeto, en lugar de hacerlo exactamente por etiqueta semantica.

### Matriz de confusion y vocabulario HuBERT

![Matriz de confusion HuBERT](results/figures/confusion_prueba_2_hubert.png)

La matriz de confusion vuelve a mostrar que los clusters quedan dominados por `L-S1` y `L-S2`. Aunque HuBERT separa mejor internamente, no consigue recuperar mejor las categorias semanticas de referencia.

![Vocabulario HuBERT](results/figures/vocab_prueba_2_hubert.png)

| Cluster | Etiqueta dominante | Pureza | N |
|---:|---|---:|---:|
| 0 | L-S2 | 0.409 | 491 |
| 1 | L-S1 | 0.552 | 2,629 |
| 2 | L-S1 | 0.381 | 1,335 |
| 3 | L-S1 | 0.470 | 2,570 |
| 4 | L-S1 | 0.383 | 770 |
| 5 | L-S1 | 0.428 | 981 |
| 6 | L-S2 | 0.316 | 1,666 |

Lectura por cluster:

- **C1** es el cluster mas grande de HuBERT, con 2,629 segmentos y etiqueta dominante `L-S1`.
- **C3** tambien es muy grande, con 2,570 segmentos, y vuelve a estar dominado por `L-S1`.
- **C0** y **C6** son los clusters dominados por `L-S2`, pero con purezas moderadas o bajas.
- Ningun cluster de HuBERT alcanza una pureza comparable al C4 de MFCC.
- Igual que en MFCC, las etiquetas minoritarias no aparecen como dominantes en el vocabulario final.

| Metrica | Valor |
|---|---:|
| Silhouette | 0.1351 |
| NMI | 0.0312 |
| ARI | 0.0255 |
| Pureza | 0.4415 |

Interpretacion de la prueba HuBERT:

- HuBERT mejora la **separacion interna** respecto a MFCC.
- La **pureza de 0.4415** queda ligeramente por debajo de MFCC.
- El **NMI de 0.0312** y el **ARI de 0.0255** son mas bajos que en MFCC, por lo que la relacion con las etiquetas reales es menor.
- El resultado sugiere que HuBERT aprende una organizacion acustica distinta, no necesariamente alineada con la taxonomia semantica del corpus.

## Comparacion MFCC vs HuBERT

![Comparacion MFCC vs HuBERT](results/figures/comparacion_mfcc_vs_hubert.png)

| Metrica | MFCC | HuBERT | Mejor |
|---|---:|---:|---|
| Silhouette | 0.0666 | 0.1351 | HuBERT |
| NMI | 0.0864 | 0.0312 | MFCC |
| ARI | 0.0599 | 0.0255 | MFCC |
| Pureza | 0.4584 | 0.4415 | MFCC |

La comparacion muestra una diferencia importante entre metricas internas y externas:

- **HuBERT gana en silhouette**, por lo que forma clusters algo mas compactos y separados internamente.
- **MFCC gana en NMI, ARI y pureza**, por lo que sus clusters se alinean mejor con las etiquetas reales.

La conclusion actual es que **MFCC produce el vocabulario mas interpretable segun las etiquetas disponibles**, aunque la separacion sigue siendo debil. El resultado tambien deja claro que el corpus es dificil para clustering directo: hay mucho desbalance, las clases minoritarias tienen poco peso y varias etiquetas de ladrido son acusticamente parecidas.

En terminos de portafolio, esta comparacion es el punto central del proyecto: no se trata solo de aplicar un modelo mas moderno, sino de comprobar si su representacion ayuda en la tarea concreta. Aqui el modelo profundo mejora una metrica geometrica, pero la representacion clasica conserva mejor la relacion con las etiquetas humanas.

## Discusion de resultados

Los resultados muestran una tension comun en aprendizaje no supervisado: los clusters descubiertos no siempre coinciden con las categorias que una persona definio manualmente. Esto puede ocurrir por varias razones:

- Las etiquetas semanticas pueden agrupar sonidos acusticamente diversos.
- Dos etiquetas distintas pueden sonar muy parecidas, especialmente dentro de la familia de ladridos.
- El desbalance hace que las clases grandes definan la estructura principal del espacio.
- Las clases pequenas pueden quedar absorbidas por clusters grandes si no tienen suficiente densidad propia.
- La clase `S` introduce una gran cantidad de segmentos de fondo, con mucha variabilidad temporal y acustica.

El resultado no debe leerse como fracaso del clustering, sino como una caracterizacion del problema. La conclusion util es que el corpus requiere estrategias especificas antes de esperar vocabularios semanticos limpios: filtrado de fondo, balanceo, clustering por familias o evaluacion separada de vocalizaciones reales.

## Que aporta este proyecto

Este trabajo demuestra un flujo completo de analisis de audio:

- Construccion de inventario del corpus.
- Analisis de distribucion por etiqueta, familia, duracion y sujeto.
- Visualizacion de formas de onda y espectrogramas.
- Extraccion de caracteristicas clasicas con MFCC.
- Uso de embeddings profundos con HuBERT.
- Clustering no supervisado para crear vocabularios acusticos.
- Evaluacion con metricas internas y externas.
- Interpretacion critica de resultados, incluyendo limitaciones del dataset.

La parte mas valiosa no es obtener una accuracy alta, porque no es un experimento supervisado, sino mostrar criterio experimental: comparar representaciones, detectar sesgos de datos, explicar metricas y proponer mejoras a partir de evidencia.

## Conclusiones

Este experimento construye una primera version de vocabulario acustico canino usando clustering no supervisado. Los resultados muestran que:

- El corpus esta fuertemente desbalanceado, con predominio de `S`, `L-S1` y `L-S2`.
- Las visualizaciones acusticas muestran diferencias entre familias vocales, pero esas diferencias no siempre se traducen en clusters semanticos limpios.
- MFCC ofrece una correspondencia ligeramente mejor con las etiquetas reales.
- HuBERT organiza mejor internamente el espacio, pero sus clusters no coinciden tan bien con las categorias manuales.
- Las etiquetas cubiertas por los vocabularios finales son principalmente `L-S1` y `L-S2`, lo que evidencia el efecto del desbalance.

Como siguiente paso, seria razonable repetir el experimento excluyendo fondo, balanceando clases o creando vocabularios por familia de vocalizacion para reducir la competencia entre clases muy mayoritarias y minoritarias.

Mejoras concretas para una siguiente iteracion:

- **Excluir `S` en una prueba separada** para centrarse solo en vocalizaciones reales.
- **Balancear clases** mediante submuestreo de `L-S1`/`L-S2` o sobremuestreo/aumento de clases minoritarias.
- **Agrupar por familias** primero, por ejemplo ladridos frente a chillidos frente a grunidos, y despues hacer clustering interno dentro de cada familia.
- **Probar mas valores de K** y comparar estabilidad de vocabularios, no solo metricas puntuales.
- **Evaluar por perro** para comprobar si los clusters capturan identidad individual en lugar de tipo de vocalizacion.
- **Anadir embeddings alternativos** como wav2vec 2.0, YAMNet o features de espectrograma aprendidas con CNN.
- **Revisar etiquetas minoritarias** para decidir si deben fusionarse, excluirse o tratarse como casos especiales.

## Estructura de resultados

```text
results/
|-- figures/
|   |-- 01_label_distribution.png
|   |-- 02_family_pie.png
|   |-- 03_duration_boxplot.png
|   |-- 04_heatmap_dog_label.png
|   |-- 05_waveform_gallery.png
|   |-- 06_spectrogram_gallery.png
|   |-- elbow_prueba_1_mfcc.png
|   |-- silhouette_prueba_1_mfcc.png
|   |-- tsne_prueba_1_mfcc.png
|   |-- confusion_prueba_1_mfcc.png
|   |-- vocab_prueba_1_mfcc.png
|   |-- elbow_prueba_2_hubert.png
|   |-- silhouette_prueba_2_hubert.png
|   |-- tsne_prueba_2_hubert.png
|   |-- confusion_prueba_2_hubert.png
|   |-- vocab_prueba_2_hubert.png
|   `-- comparacion_mfcc_vs_hubert.png
|-- tables/
|   |-- eda_per_label.csv
|   |-- eda_per_dog.csv
|   |-- eda_duration_stats.csv
|   |-- metrics_mfcc.csv
|   |-- vocab_mfcc.csv
|   |-- metrics_hubert.csv
|   |-- vocab_hubert.csv
|   |-- comparacion_final.csv
|   `-- comparacion_final.tex
`-- reports/
    |-- eda_summary.txt
    `-- comparacion_final.txt
```

## Como regenerar los resultados

```bash
python 01_eda.py
python 02_prueba_mfcc.py
python 03_prueba_hubert.py
python 04_comparacion.py
```
