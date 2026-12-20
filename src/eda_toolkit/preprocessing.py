"""Preparazione dati: missing, variabili categoriche, scaling.

Implementazione pandas-only (nessuna dipendenza da scikit-learn) dei passi del
flusso EDA: imputazione, one-hot encoding e feature scaling. I parametri di
scaling vengono restituiti a parte, per poterli applicare al test set senza
ricalcolarli: ricalcolarli sul test set e` data leakage.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .exceptions import InvalidInputError

SUPPORTED_IMPUTATION_STRATEGIES: tuple[str, ...] = ("mean", "median", "mode", "constant")
SUPPORTED_SCALING_METHODS: tuple[str, ...] = ("standard", "minmax", "robust")
# Oltre questa cardinalita` il one-hot esplode in colonne.
HIGH_CARDINALITY_THRESHOLD: int = 20


def impute_missing(
    dataframe: pd.DataFrame,
    strategy: str = "median",
    columns: list[str] | None = None,
    strategy_by_column: Mapping[str, str] | None = None,
    fill_value: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Riempie i valori mancanti e documenta cosa e` stato imputato.

    La scelta non e` neutra: la media sposta la distribuzione se ci sono
    outlier, la mediana e` piu` robusta, la moda serve alle categoriche. Se il
    missing e` informativo (null semantico, non nullita` pura) imputare cancella
    quell'informazione: valuta una colonna flag.

    Args:
        dataframe: DataFrame sorgente.
        strategy: Strategia di default ('mean', 'median', 'mode', 'constant').
        columns: Colonne da trattare; se None tutte quelle con missing.
        strategy_by_column: Override per singola colonna.
        fill_value: Valore da usare con strategia 'constant'.

    Returns:
        Tupla (DataFrame imputato, report con colonna/strategia/valore/conteggio).
    """
    strategy_normalized = strategy.strip().lower()
    if strategy_normalized not in SUPPORTED_IMPUTATION_STRATEGIES:
        raise InvalidInputError(
            f"Strategia non supportata: usa una tra {SUPPORTED_IMPUTATION_STRATEGIES}."
        )

    overrides = {name: value.strip().lower() for name, value in (strategy_by_column or {}).items()}
    for name, value in overrides.items():
        if name not in dataframe.columns:
            raise InvalidInputError(f"Colonna non trovata: {name}")
        if value not in SUPPORTED_IMPUTATION_STRATEGIES:
            raise InvalidInputError(f"Strategia non supportata per {name}: {value}")

    if columns is None:
        target_columns = [name for name in dataframe.columns if dataframe[name].isna().any()] or []
        target_columns = list(dict.fromkeys(target_columns + list(overrides)))
    else:
        for name in columns:
            if name not in dataframe.columns:
                raise InvalidInputError(f"Colonna non trovata: {name}")
        target_columns = list(columns)

    output = dataframe.copy()
    rows: list[dict[str, Any]] = []
    for column_name in target_columns:
        column_strategy = overrides.get(column_name, strategy_normalized)
        series = output[column_name]
        missing_count = int(series.isna().sum())

        if column_strategy in {"mean", "median"}:
            if not pd.api.types.is_numeric_dtype(series):
                raise InvalidInputError(
                    f"Strategia '{column_strategy}' richiede una colonna numerica: {column_name}"
                )
            imputed_value = (
                float(series.mean()) if column_strategy == "mean" else float(series.median())
            )
        elif column_strategy == "mode":
            mode_series = series.mode(dropna=True)
            if mode_series.empty:
                raise InvalidInputError(f"Colonna interamente mancante: {column_name}")
            imputed_value = mode_series.iloc[0]
        else:
            if fill_value is None:
                raise InvalidInputError("La strategia 'constant' richiede fill_value.")
            imputed_value = fill_value

        output[column_name] = series.fillna(imputed_value)
        rows.append(
            {
                "column_name": column_name,
                "strategy": column_strategy,
                "imputed_value": imputed_value,
                "missing_count": missing_count,
                "missing_pct": missing_count / len(dataframe) * 100 if len(dataframe) else np.nan,
            }
        )

    return output, pd.DataFrame(rows)


def one_hot_encode(
    dataframe: pd.DataFrame,
    columns: list[str] | None = None,
    drop_first: bool = True,
    max_cardinality: int | None = HIGH_CARDINALITY_THRESHOLD,
) -> pd.DataFrame:
    """
    Converte le variabili categoriche in colonne binarie.

    drop_first=True elimina una categoria di riferimento: serve nei modelli
    lineari, dove tenere tutte le colonne rende il design singolare (dummy trap).
    Per alberi e random forest puoi tenerle tutte.

    Args:
        dataframe: DataFrame sorgente.
        columns: Colonne categoriche; se None usa object/category/bool.
        drop_first: Elimina la prima categoria di ogni variabile.
        max_cardinality: Soglia oltre cui la colonna viene rifiutata; None disattiva.

    Returns:
        DataFrame con le colonne categoriche sostituite dalle dummy (int8).
    """
    if columns is None:
        try:
            target_columns = dataframe.select_dtypes(
                include=["object", "str", "category", "bool"]
            ).columns.tolist()
        except TypeError:
            # pandas < 3 non conosce il dtype 'str': la` le stringhe sono object.
            target_columns = dataframe.select_dtypes(
                include=["object", "category", "bool"]
            ).columns.tolist()
    else:
        for name in columns:
            if name not in dataframe.columns:
                raise InvalidInputError(f"Colonna non trovata: {name}")
        target_columns = list(columns)

    if not target_columns:
        return dataframe.copy()

    if max_cardinality is not None:
        for column_name in target_columns:
            cardinality = int(dataframe[column_name].nunique(dropna=True))
            if cardinality > max_cardinality:
                raise InvalidInputError(
                    f"Cardinalita` troppo alta per il one-hot ({column_name}: {cardinality} "
                    f"livelli > {max_cardinality}): valuta target/frequency encoding."
                )

    return pd.get_dummies(dataframe, columns=target_columns, drop_first=drop_first, dtype="int8")


def scale_numeric(
    dataframe: pd.DataFrame,
    columns: list[str] | None = None,
    method: str = "standard",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Riscala le colonne numeriche e restituisce i parametri usati.

    'standard' (media 0, SD 1) va con i metodi che assumono scala comparabile e
    distribuzioni ~normali; 'minmax' porta in [0, 1] ma e` sensibile agli
    outlier; 'robust' usa mediana e IQR e resiste agli outlier.

    Args:
        dataframe: DataFrame sorgente.
        columns: Colonne numeriche; se None tutte le numeriche.
        method: 'standard', 'minmax' o 'robust'.

    Returns:
        Tupla (DataFrame riscalato, parametri per riapplicare la trasformazione).
    """
    method_normalized = method.strip().lower()
    if method_normalized not in SUPPORTED_SCALING_METHODS:
        raise InvalidInputError(f"Metodo non supportato: usa {SUPPORTED_SCALING_METHODS}.")

    if columns is None:
        target_columns = dataframe.select_dtypes(include="number").columns.tolist()
        if not target_columns:
            raise InvalidInputError("Nessuna colonna numerica da riscalare.")
    else:
        for name in columns:
            if name not in dataframe.columns:
                raise InvalidInputError(f"Colonna non trovata: {name}")
            if not pd.api.types.is_numeric_dtype(dataframe[name]):
                raise InvalidInputError(f"Colonna non numerica: {name}")
        target_columns = list(columns)

    rows: list[dict[str, Any]] = []
    for column_name in target_columns:
        series = dataframe[column_name].astype(float)
        if method_normalized == "standard":
            center = float(series.mean())
            scale = float(series.std(ddof=1))
        elif method_normalized == "minmax":
            center = float(series.min())
            scale = float(series.max() - series.min())
        else:
            center = float(series.median())
            scale = float(series.quantile(0.75) - series.quantile(0.25))

        if scale == 0 or not np.isfinite(scale):
            # Colonna costante: riscalarla e` impossibile, la si lascia a zero.
            scale = 1.0
        rows.append(
            {
                "column_name": column_name,
                "method": method_normalized,
                "center": center,
                "scale": scale,
            }
        )

    parameters = pd.DataFrame(rows)
    return apply_scaling(dataframe, parameters), parameters


def apply_scaling(dataframe: pd.DataFrame, parameters: pd.DataFrame) -> pd.DataFrame:
    """
    Applica parametri di scaling gia` calcolati (es. dal training set).

    Args:
        dataframe: DataFrame da trasformare.
        parameters: Output di scale_numeric con column_name, center, scale.

    Returns:
        Copia del DataFrame con le colonne indicate riscalate.
    """
    required_columns = {"column_name", "center", "scale"}
    if not required_columns.issubset(parameters.columns):
        raise InvalidInputError(f"parameters deve contenere {sorted(required_columns)}.")

    output = dataframe.copy()
    for row in parameters.itertuples(index=False):
        column_name = row.column_name
        if column_name not in output.columns:
            raise InvalidInputError(f"Colonna non trovata: {column_name}")
        output[column_name] = (output[column_name].astype(float) - row.center) / row.scale
    return output
