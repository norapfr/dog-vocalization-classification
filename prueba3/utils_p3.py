"""
utils_p3.py  -  Utilidades de preprocesado para la Prueba 3
============================================================

Funciones:
    load_balanced_df        -> DataFrame balanceado por submuestreo
    split_by_family         -> dict {familia: sub-DataFrame}
    remap_labels            -> reindexar label_int dentro de cada familia
    family_label_names      -> nombres de etiquetas de una familia
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config_p3 import (
    EXCLUDE_LABELS_P3, MAX_SAMPLES_PER_CLASS, MIN_SAMPLES,
    FAMILIAS_K, RANDOM_STATE, LABEL_FAMILIES,
)


def load_balanced_df(df_full: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica las tres estrategias de preprocesado sobre el DataFrame completo:

    Paso 1 - Exclusion de etiquetas no deseadas
    --------------------------------------------
    Elimina las filas cuya etiqueta esta en EXCLUDE_LABELS_P3.
    Esto incluye 'S' (fondo) y clases con N muy bajo (L-H, L-O).

    Por que excluir L-H y L-O ademas de S?
    - L-H tiene 24 muestras y L-O tiene 7.
    - Con K-Means, una clase de 7 muestras en 768 dims nunca formara
      un cluster propio: quedara absorbida por el cluster mas cercano.
    - Incluirlas solo contamina las metricas externas sin aportar
      informacion al vocabulario.

    Paso 2 - Submuestreo (undersampling)
    -------------------------------------
    Para cada etiqueta, si tiene mas de MAX_SAMPLES_PER_CLASS muestras,
    muestreamos aleatoriamente ese numero (sin reemplazo).

    Por que submuestreo y no sobremuestreo (SMOTE, augmentation)?
    - Sobremuestreo en el espacio de features (MFCC, HuBERT) crea
      puntos interpolados artificiales que pueden distorsionar la
      geometria real del espacio acustico.
    - Submuestreo es mas conservador: los vectores que quedan son
      embeddings reales de audios reales.
    - La desventaja es que se "tira" informacion de las clases grandes,
      pero en clustering el objetivo es geometria, no cobertura.

    Paso 3 - Exclusion de clases con muy pocas muestras tras el balanceo
    ----------------------------------------------------------------------
    Si una clase tiene menos de MIN_SAMPLES tras el submuestreo, se excluye.
    (En la practica esto solo afecta a clases que ya tenian pocas muestras
    y no se habian excluido en el Paso 1.)

    Devuelve: DataFrame balanceado con reset_index.
    """
    # Paso 1: excluir etiquetas no deseadas
    df = df_full[~df_full["label"].isin(EXCLUDE_LABELS_P3)].copy()

    # Paso 2: submuestreo por clase
    if MAX_SAMPLES_PER_CLASS is not None:
        parts = []
        for lbl, grp in df.groupby("label"):
            if len(grp) > MAX_SAMPLES_PER_CLASS:
                parts.append(
                    grp.sample(n=MAX_SAMPLES_PER_CLASS, random_state=RANDOM_STATE)
                )
            else:
                parts.append(grp)
        df = pd.concat(parts, ignore_index=True)

    # Paso 3: excluir clases con menos de MIN_SAMPLES tras el balanceo
    counts = df["label"].value_counts()
    valid  = counts[counts >= MIN_SAMPLES].index
    df = df[df["label"].isin(valid)].reset_index(drop=True)

    return df


def split_by_family(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Divide el DataFrame en sub-DataFrames por familia de vocalizacion.

    Por que clustering jerarquico?
    --------------------------------
    El problema con las pruebas 1 y 2 es que ladridos (muy numerosos),
    chillidos (medios) y grunidos (pocos) compiten por los mismos K clusters.
    K-Means con K=7 sobre todo el corpus asigna todos los clusters a ladridos.

    La solucion es hacer clustering DENTRO de cada familia:
    - Primero separamos por familia (Ladridos / Chillidos / Grunidos).
    - Dentro de cada familia, hacemos clustering con K = num etiquetas activas.
    - Esto garantiza que Chillidos y Grunidos tengan sus propios clusters,
      independientemente de cuantos ladridos existan.

    Es el enfoque equivalente al "clustering jerarquico de arriba a abajo"
    (divisive hierarchical clustering), pero usando K-Means en cada nivel.

    Devuelve:
        {
          "Ladridos":  DataFrame de filas cuya familia es Ladridos,
          "Chillidos": DataFrame de filas cuya familia es Chillidos,
          "Grunidos":  DataFrame de filas cuya familia es Grunidos,
        }
    Solo incluye familias que tienen al menos 2 etiquetas activas en df.
    """
    result = {}
    for familia in FAMILIAS_K:
        sub = df[df["family"] == familia].reset_index(drop=True)
        n_labels = sub["label"].nunique()
        if n_labels >= 2:
            result[familia] = sub
        else:
            print(f"  [INFO] Familia '{familia}' tiene solo {n_labels} "
                  f"etiqueta activa -> se omite")
    return result


def remap_labels(df_family: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Reindexar label_int para que sean 0..N-1 dentro de la familia.

    Por que hace falta?
    Cuando hacemos clustering solo con las filas de "Ladridos", los label_int
    originales pueden ser 0,1,2,3,4,5,6,7. np.bincount necesita que los
    enteros sean contiguos desde 0 para contar por clase correctamente.
    Esta funcion crea una columna nueva 'label_int_local' con indices locales.

    Devuelve:
        df_family  : DataFrame con columna 'label_int_local' anadida
        label_names: lista ordenada de nombres de etiqueta para esta familia
    """
    # Etiquetas presentes en esta familia, ordenadas por label_int original
    labels_in_family = (
        df_family[["label", "label_int"]]
        .drop_duplicates()
        .sort_values("label_int")
    )
    # Mapeo: label_int original -> indice local 0..N-1
    mapping = {
        row["label_int"]: i
        for i, (_, row) in enumerate(labels_in_family.iterrows())
    }
    df_out = df_family.copy()
    df_out["label_int_local"] = df_out["label_int"].map(mapping)
    label_names = labels_in_family["label"].tolist()
    return df_out, label_names


def family_label_names(df_family: pd.DataFrame) -> list[str]:
    """
    Devuelve la lista de nombres de etiqueta de una familia,
    ordenada por label_int. Util para las figuras.
    """
    return (
        df_family[["label", "label_int"]]
        .drop_duplicates()
        .sort_values("label_int")["label"]
        .tolist()
    )
