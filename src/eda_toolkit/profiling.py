"""Funzioni di profilazione rapida per dataset pandas."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .exceptions import InvalidInputError


def summarize_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Restituisce un sommario colonne con missing, unicita` e tipo dato.

    Args:
        dataframe: DataFrame da analizzare.

    Returns:
        DataFrame ordinato per numero di missing desc.
    """
    if dataframe.empty and len(dataframe.columns) == 0:
        raise InvalidInputError("Il DataFrame non contiene colonne da analizzare.")

    output_rows: list[dict[str, Any]] = []
    n_rows: int = len(dataframe)

    for column_name in dataframe.columns:
        series = dataframe[column_name]
        missing_count = int(series.isna().sum())
        unique_count = int(series.nunique(dropna=True))
        output_rows.append(
            {
                "column_name": column_name,
                "missing_count": missing_count,
                "missing_pct": (missing_count / n_rows * 100) if n_rows else np.nan,
                "unique_count": unique_count,
                "unique_pct": (unique_count / n_rows * 100) if n_rows else np.nan,
                "dtype": str(series.dtype),
            }
        )

    summary = pd.DataFrame(output_rows)
    return summary.sort_values(by="missing_count", ascending=False).reset_index(drop=True)


def missing_report(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Restituisce un report sintetico dei missing per colonna.

    Args:
        dataframe: DataFrame da analizzare.

    Returns:
        DataFrame con missing_count e missing_pct.
    """
    if len(dataframe.columns) == 0:
        raise InvalidInputError("Il DataFrame non contiene colonne da analizzare.")

    row_count = len(dataframe)
    missing_count = dataframe.isna().sum()
    missing_pct = (missing_count / row_count * 100) if row_count else np.nan

    report = pd.DataFrame({"missing_count": missing_count, "missing_pct": missing_pct}).sort_values(
        by="missing_count", ascending=False
    )
    return report


def outlier_report_iqr(
    dataframe: pd.DataFrame, columns: list[str] | None = None, whisker: float = 1.5
) -> pd.DataFrame:
    """
    Identifica outlier numerici con metodo IQR.

    Args:
        dataframe: DataFrame con dati.
        columns: Colonne numeriche target; se None usa tutte le numeriche.
        whisker: Moltiplicatore IQR per i limiti.

    Returns:
        DataFrame con limiti e numero outlier per colonna.
    """
    if whisker <= 0:
        raise InvalidInputError("Il parametro whisker deve essere > 0.")

    selected_columns = (
        columns
        if columns is not None
        else dataframe.select_dtypes(include="number").columns.tolist()
    )

    if not selected_columns:
        raise InvalidInputError("Nessuna colonna numerica disponibile per outlier_report_iqr.")

    rows: list[dict[str, Any]] = []
    for column_name in selected_columns:
        if column_name not in dataframe.columns:
            raise InvalidInputError(f"Colonna non trovata: {column_name}")

        series = dataframe[column_name]
        if not pd.api.types.is_numeric_dtype(series):
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - whisker * iqr
        upper_bound = q3 + whisker * iqr
        outlier_mask = (series < lower_bound) | (series > upper_bound)

        rows.append(
            {
                "column_name": column_name,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "outlier_count": int(outlier_mask.sum()),
                "outlier_pct": float(outlier_mask.mean() * 100),
            }
        )

    return (
        pd.DataFrame(rows).sort_values(by="outlier_count", ascending=False).reset_index(drop=True)
    )
