"""Statistica descrittiva: centro, spread, forma e limiti di concentrazione.

Riferimenti: Ross cap. 2 (media/varianza/percentili, Chebyshev),
Freedman-Pisani-Purves cap. 3-5 (SD, standard units, regola empirica).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from .exceptions import InvalidInputError

# Soglia convenzionale sullo skew adjusted Fisher-Pearson oltre cui la
# distribuzione non e` piu` trattabile come simmetrica.
SKEW_SYMMETRY_THRESHOLD: float = 0.5

# Regola empirica per dati approssimativamente normali (FPP cap. 5).
EMPIRICAL_RULE_PCT: dict[float, float] = {1.0: 68.0, 2.0: 95.0, 3.0: 99.7}


def distribution_shape_label(skewness: float) -> str:
    """
    Traduce lo skew in un'etichetta di forma leggibile.

    Args:
        skewness: Coefficiente di asimmetria (adjusted Fisher-Pearson).

    Returns:
        'simmetrica', 'asimmetrica_destra', 'asimmetrica_sinistra' o 'indefinita'.
    """
    if skewness is None or not np.isfinite(skewness):
        return "indefinita"
    if abs(skewness) < SKEW_SYMMETRY_THRESHOLD:
        return "simmetrica"
    return "asimmetrica_destra" if skewness > 0 else "asimmetrica_sinistra"


def _resolve_numeric_columns(
    dataframe: pd.DataFrame, columns: list[str] | None, caller: str
) -> list[str]:
    """
    Seleziona e valida le colonne numeriche su cui lavorare.

    Args:
        dataframe: DataFrame sorgente.
        columns: Colonne richieste; None per tutte le numeriche.
        caller: Nome funzione chiamante, usato nei messaggi d'errore.

    Returns:
        Lista di nomi colonna numerici validati.
    """
    if columns is None:
        selected = dataframe.select_dtypes(include="number").columns.tolist()
        if not selected:
            raise InvalidInputError(f"Nessuna colonna numerica disponibile per {caller}.")
        return selected

    for column_name in columns:
        if column_name not in dataframe.columns:
            raise InvalidInputError(f"Colonna non trovata: {column_name}")
        if not pd.api.types.is_numeric_dtype(dataframe[column_name]):
            raise InvalidInputError(f"Colonna non numerica: {column_name}")
    if not columns:
        raise InvalidInputError(f"Nessuna colonna numerica disponibile per {caller}.")
    return list(columns)


def describe_distribution(
    dataframe: pd.DataFrame, columns: list[str] | None = None
) -> pd.DataFrame:
    """
    Riassume centro, spread e forma di ogni colonna numerica.

    Varianza e SD sono campionarie (denominatore n-1). Il confronto
    media/mediana e lo skew segnalano code lunghe; l'excess kurtosis segnala
    code piu` o meno pesanti della normale.

    Args:
        dataframe: DataFrame da analizzare.
        columns: Colonne numeriche target; se None usa tutte le numeriche.

    Returns:
        DataFrame con una riga per colonna analizzata.
    """
    selected_columns = _resolve_numeric_columns(dataframe, columns, "describe_distribution")

    rows: list[dict[str, Any]] = []
    for column_name in selected_columns:
        series = dataframe[column_name].dropna()
        n_valid = int(series.size)
        mean_value = float(series.mean()) if n_valid else np.nan
        std_value = float(series.std(ddof=1)) if n_valid > 1 else np.nan
        mode_series = series.mode(dropna=True)
        q1 = float(series.quantile(0.25)) if n_valid else np.nan
        q3 = float(series.quantile(0.75)) if n_valid else np.nan
        skewness = float(series.skew()) if n_valid > 2 else np.nan

        rows.append(
            {
                "column_name": column_name,
                "n": n_valid,
                "missing_count": int(dataframe[column_name].isna().sum()),
                "mean": mean_value,
                "median": float(series.median()) if n_valid else np.nan,
                "mode": float(mode_series.iloc[0]) if not mode_series.empty else np.nan,
                "std": std_value,
                "variance": float(series.var(ddof=1)) if n_valid > 1 else np.nan,
                "cv": (std_value / mean_value) if mean_value not in (0, np.nan) else np.nan,
                "min": float(series.min()) if n_valid else np.nan,
                "q1": q1,
                "q3": q3,
                "max": float(series.max()) if n_valid else np.nan,
                "iqr": q3 - q1 if n_valid else np.nan,
                "range": float(series.max() - series.min()) if n_valid else np.nan,
                "skewness": skewness,
                "excess_kurtosis": float(series.kurt()) if n_valid > 3 else np.nan,
                "shape": distribution_shape_label(skewness),
            }
        )

    return pd.DataFrame(rows)


def standard_units(series: pd.Series) -> pd.Series:
    """
    Converte una serie in standard units z = (x - media) / SD.

    Args:
        series: Serie numerica.

    Returns:
        Serie di z-score con media 0 e SD campionaria 1.
    """
    if not pd.api.types.is_numeric_dtype(series):
        raise InvalidInputError("standard_units richiede una serie numerica.")

    clean_series = series.dropna()
    if clean_series.size < 2:
        raise InvalidInputError("Servono almeno due osservazioni valide.")

    std_value = float(clean_series.std(ddof=1))
    if std_value == 0 or not np.isfinite(std_value):
        raise InvalidInputError("SD nulla: la serie e` costante, non standardizzabile.")

    return (series - float(clean_series.mean())) / std_value


def chebyshev_report(
    series: pd.Series, k_values: Iterable[float] = (1.0, 2.0, 3.0)
) -> pd.DataFrame:
    """
    Confronta la concentrazione osservata con Chebyshev e la regola empirica.

    Chebyshev vale per QUALSIASI distribuzione: almeno 1 - 1/k^2 dei dati cade
    entro k SD dalla media (informativo solo per k > 1). La regola empirica
    (68/95/99.7) vale solo se i dati sono approssimativamente normali: uno
    scostamento forte dice che la normalita` non regge.

    Args:
        series: Serie numerica.
        k_values: Numero di SD dalla media da verificare.

    Returns:
        DataFrame con k, limite di Chebyshev, riferimento empirico, osservato e flag.
    """
    if not pd.api.types.is_numeric_dtype(series):
        raise InvalidInputError("chebyshev_report richiede una serie numerica.")

    clean_series = series.dropna()
    if clean_series.size < 2:
        raise InvalidInputError("Servono almeno due osservazioni valide.")

    mean_value = float(clean_series.mean())
    std_value = float(clean_series.std(ddof=1))
    if std_value == 0 or not np.isfinite(std_value):
        raise InvalidInputError("SD nulla: la serie e` costante.")

    rows: list[dict[str, Any]] = []
    for k in k_values:
        k_float = float(k)
        if k_float <= 0:
            raise InvalidInputError("Tutti i valori di k devono essere > 0.")

        # Per k <= 1 il limite di Chebyshev e` vacuo (<= 0%): non informa.
        chebyshev_min_pct = (1.0 - 1.0 / k_float**2) * 100 if k_float > 1 else np.nan
        within_mask = (clean_series - mean_value).abs() <= k_float * std_value
        observed_pct = float(within_mask.mean() * 100)

        rows.append(
            {
                "k": k_float,
                "chebyshev_min_pct": chebyshev_min_pct,
                "empirical_rule_pct": EMPIRICAL_RULE_PCT.get(k_float, np.nan),
                "observed_pct": observed_pct,
                "chebyshev_respected": (
                    True if np.isnan(chebyshev_min_pct) else observed_pct >= chebyshev_min_pct
                ),
            }
        )

    return pd.DataFrame(rows)
