"""Diagnostica di normalita` e scelta della trasformazione.

La normalita` non e` un dettaglio estetico: decide se a valle sono legittimi
t-test/ANOVA/regressione (parametrici) o se serve passare ai non parametrici.
Riferimenti: Ross cap. 6-8, FPP cap. 5.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .descriptives import SKEW_SYMMETRY_THRESHOLD, _resolve_numeric_columns
from .exceptions import InvalidInputError

# Shapiro-Wilk perde affidabilita` (p troppo sensibile) su campioni grandi.
SHAPIRO_MAX_N: int = 5000
SHAPIRO_MIN_N: int = 3
# D'Agostino-Pearson combina skew e kurtosi: servono almeno 8 osservazioni.
DAGOSTINO_MIN_N: int = 8


def suggest_transform(series: pd.Series) -> str:
    """
    Suggerisce una trasformazione per avvicinare la serie alla simmetria.

    Args:
        series: Serie numerica.

    Returns:
        'none', 'log', 'sqrt' o 'yeo-johnson'.
    """
    if not pd.api.types.is_numeric_dtype(series):
        raise InvalidInputError("suggest_transform richiede una serie numerica.")

    clean_series = series.dropna()
    if clean_series.size < 3:
        raise InvalidInputError("Servono almeno tre osservazioni valide.")

    skewness = float(clean_series.skew())
    if not np.isfinite(skewness) or abs(skewness) < SKEW_SYMMETRY_THRESHOLD:
        return "none"

    minimum = float(clean_series.min())
    if skewness > 0:
        if minimum > 0:
            return "log"
        if minimum == 0:
            return "sqrt"
    # Skew sinistro o presenza di valori negativi: log/sqrt non sono definite.
    return "yeo-johnson"


def normality_report(
    dataframe: pd.DataFrame, columns: list[str] | None = None, alpha: float = 0.05
) -> pd.DataFrame:
    """
    Verifica la normalita` di ogni colonna numerica con tre strumenti.

    Shapiro-Wilk (potente su n piccolo), D'Agostino-Pearson K^2 (basato su skew
    e kurtosi) e Anderson-Darling (sensibile alle code; p interpolato, saturato
    dalle tavole a [0.01, 0.15]). H0 = i dati vengono da
    una normale: p <= alpha rifiuta la normalita`. Con n grande anche scostamenti
    irrilevanti diventano significativi: leggi sempre skew/kurtosi accanto ai p.

    Args:
        dataframe: DataFrame da analizzare.
        columns: Colonne numeriche target; se None usa tutte le numeriche.
        alpha: Livello di significativita` per il verdetto.

    Returns:
        DataFrame con statistiche, p-value, verdetto e raccomandazione operativa.
    """
    if alpha <= 0 or alpha >= 1:
        raise InvalidInputError("alpha deve essere compreso tra 0 e 1.")

    selected_columns = _resolve_numeric_columns(dataframe, columns, "normality_report")

    rows: list[dict[str, Any]] = []
    for column_name in selected_columns:
        series = dataframe[column_name].dropna()
        n_valid = int(series.size)
        values = series.to_numpy(dtype=float)

        shapiro_statistic = shapiro_p_value = np.nan
        if SHAPIRO_MIN_N <= n_valid <= SHAPIRO_MAX_N and series.nunique() > 1:
            shapiro_statistic, shapiro_p_value = stats.shapiro(values)

        dagostino_statistic = dagostino_p_value = np.nan
        if n_valid >= DAGOSTINO_MIN_N and series.nunique() > 1:
            dagostino_statistic, dagostino_p_value = stats.normaltest(values)

        anderson_statistic = anderson_p_value = np.nan
        if n_valid >= DAGOSTINO_MIN_N and series.nunique() > 1:
            # method='interpolate' restituisce direttamente il p-value: i
            # critical_values di scipy sono deprecati e spariscono in 1.19.
            anderson_result = stats.anderson(values, dist="norm", method="interpolate")
            anderson_statistic = float(anderson_result.statistic)
            anderson_p_value = float(anderson_result.pvalue)

        verdicts: list[bool] = []
        for p_value in (shapiro_p_value, dagostino_p_value, anderson_p_value):
            if np.isfinite(p_value):
                verdicts.append(p_value > alpha)

        looks_normal = bool(verdicts) and all(verdicts)
        if looks_normal:
            recommendation = "normalita` plausibile: test parametrici applicabili"
        elif not verdicts:
            recommendation = "campione troppo piccolo per testare la normalita`"
        else:
            transform = suggest_transform(series) if n_valid >= 3 else "none"
            recommendation = (
                f"normalita` rifiutata: prova trasformazione '{transform}' "
                "oppure test non parametrici"
            )

        rows.append(
            {
                "column_name": column_name,
                "n": n_valid,
                "skewness": float(series.skew()) if n_valid > 2 else np.nan,
                "excess_kurtosis": float(series.kurt()) if n_valid > 3 else np.nan,
                "shapiro_statistic": float(shapiro_statistic),
                "shapiro_p_value": float(shapiro_p_value),
                "dagostino_statistic": float(dagostino_statistic),
                "dagostino_p_value": float(dagostino_p_value),
                "anderson_statistic": anderson_statistic,
                "anderson_p_value": anderson_p_value,
                "looks_normal": looks_normal,
                "recommendation": recommendation,
            }
        )

    return pd.DataFrame(rows)


def qq_plot_points(series: pd.Series) -> pd.DataFrame:
    """
    Calcola i punti di un QQ-plot normale senza dipendenze esterne.

    Usa la posizione di plotting (i - 0.5) / n per i quantili teorici.

    Args:
        series: Serie numerica.

    Returns:
        DataFrame con theoretical_quantile e sample_quantile, ordinati.
    """
    if not pd.api.types.is_numeric_dtype(series):
        raise InvalidInputError("qq_plot_points richiede una serie numerica.")

    sample_quantiles = np.sort(series.dropna().to_numpy(dtype=float))
    n_valid = sample_quantiles.size
    if n_valid < 2:
        raise InvalidInputError("Servono almeno due osservazioni valide.")

    plotting_positions = (np.arange(1, n_valid + 1) - 0.5) / n_valid
    theoretical_quantiles = stats.norm.ppf(plotting_positions)

    return pd.DataFrame(
        {
            "theoretical_quantile": theoretical_quantiles,
            "sample_quantile": sample_quantiles,
        }
    )
