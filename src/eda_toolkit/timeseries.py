"""Serie temporali: feature per il forecasting supervisionato e diagnostica.

Il vincolo che governa tutto: al tempo t si possono usare solo informazioni
disponibili fino a t. Per questo lag e finestre mobili sono sempre spostati di
un passo: una media mobile che include il valore corrente e` leakage, e il
modello sembra bravo in backtest e crolla in produzione.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from .exceptions import InvalidInputError

SUPPORTED_CALENDAR_FEATURES: tuple[str, ...] = (
    "year",
    "quarter",
    "month",
    "day",
    "dayofweek",
    "weekofyear",
    "dayofyear",
    "is_weekend",
    "is_month_start",
    "is_month_end",
)
SUPPORTED_ROLLING_FUNCTIONS: tuple[str, ...] = ("mean", "std", "min", "max", "median", "sum")


def add_calendar_features(
    dataframe: pd.DataFrame,
    date_column: str,
    features: Iterable[str] = ("year", "month", "dayofweek", "is_weekend"),
) -> pd.DataFrame:
    """
    Estrae componenti di calendario dalla colonna data.

    Servono a dare al modello la stagionalita` che non puo` dedurre da solo
    (giorno della settimana, mese, fine mese).

    Args:
        dataframe: DataFrame sorgente.
        date_column: Colonna datetime (o convertibile).
        features: Componenti da estrarre.

    Returns:
        Copia del DataFrame con le nuove colonne '<date_column>_<feature>'.
    """
    if date_column not in dataframe.columns:
        raise InvalidInputError(f"Colonna non trovata: {date_column}")

    requested = list(features)
    unknown = [name for name in requested if name not in SUPPORTED_CALENDAR_FEATURES]
    if unknown:
        raise InvalidInputError(
            f"Feature di calendario non supportate: {unknown}. "
            f"Disponibili: {SUPPORTED_CALENDAR_FEATURES}"
        )

    output = dataframe.copy()
    dates = pd.to_datetime(output[date_column], errors="coerce")
    if dates.isna().all():
        raise InvalidInputError(f"Colonna non convertibile in datetime: {date_column}")

    accessor = dates.dt
    for feature_name in requested:
        if feature_name == "weekofyear":
            values = accessor.isocalendar().week.astype("Int64")
        elif feature_name == "is_weekend":
            values = accessor.dayofweek.isin([5, 6])
        else:
            values = getattr(accessor, feature_name)
        output[f"{date_column}_{feature_name}"] = values

    return output


def add_lag_features(
    dataframe: pd.DataFrame,
    value_column: str,
    lags: Sequence[int],
    group_column: str | None = None,
) -> pd.DataFrame:
    """
    Aggiunge i valori passati della serie come colonne (lag).

    Args:
        dataframe: DataFrame ordinato per tempo.
        value_column: Colonna della serie.
        lags: Passi indietro da estrarre (interi positivi).
        group_column: Se presente, i lag sono calcolati dentro ogni gruppo.

    Returns:
        Copia del DataFrame con colonne '<value_column>_lag<k>'.
    """
    if value_column not in dataframe.columns:
        raise InvalidInputError(f"Colonna non trovata: {value_column}")
    if group_column is not None and group_column not in dataframe.columns:
        raise InvalidInputError(f"Colonna non trovata: {group_column}")
    if not lags:
        raise InvalidInputError("Serve almeno un lag.")
    if any(int(lag) <= 0 for lag in lags):
        raise InvalidInputError("I lag devono essere interi positivi.")

    output = dataframe.copy()
    for lag in lags:
        lag_int = int(lag)
        if group_column is None:
            output[f"{value_column}_lag{lag_int}"] = output[value_column].shift(lag_int)
        else:
            output[f"{value_column}_lag{lag_int}"] = output.groupby(group_column)[
                value_column
            ].shift(lag_int)
    return output


def add_rolling_features(
    dataframe: pd.DataFrame,
    value_column: str,
    windows: Sequence[int],
    functions: Iterable[str] = ("mean", "std"),
    group_column: str | None = None,
) -> pd.DataFrame:
    """
    Aggiunge statistiche su finestra mobile, sfasate di un passo.

    La finestra si calcola sui valori fino a t-1 (shift(1) prima del rolling):
    include il valore corrente solo se si vuole fare leakage.

    Args:
        dataframe: DataFrame ordinato per tempo.
        value_column: Colonna della serie.
        windows: Ampiezze delle finestre (interi > 1).
        functions: Statistiche tra 'mean', 'std', 'min', 'max', 'median', 'sum'.
        group_column: Se presente, le finestre restano dentro ogni gruppo.

    Returns:
        Copia del DataFrame con colonne '<value_column>_roll<window>_<funzione>'.
    """
    if value_column not in dataframe.columns:
        raise InvalidInputError(f"Colonna non trovata: {value_column}")
    if group_column is not None and group_column not in dataframe.columns:
        raise InvalidInputError(f"Colonna non trovata: {group_column}")
    if not windows:
        raise InvalidInputError("Serve almeno una finestra.")
    if any(int(window) < 2 for window in windows):
        raise InvalidInputError("Le finestre devono essere interi >= 2.")

    requested_functions = list(functions)
    unknown = [name for name in requested_functions if name not in SUPPORTED_ROLLING_FUNCTIONS]
    if unknown:
        raise InvalidInputError(
            f"Funzioni non supportate: {unknown}. Disponibili: {SUPPORTED_ROLLING_FUNCTIONS}"
        )

    output = dataframe.copy()
    if group_column is None:
        shifted = output[value_column].shift(1)
    else:
        shifted = output.groupby(group_column)[value_column].shift(1)

    for window in windows:
        window_int = int(window)
        if group_column is None:
            roller = shifted.rolling(window=window_int, min_periods=window_int)
        else:
            roller = shifted.groupby(output[group_column]).rolling(
                window=window_int, min_periods=window_int
            )

        for function_name in requested_functions:
            values = getattr(roller, function_name)()
            if group_column is not None:
                values = values.reset_index(level=0, drop=True)
            output[f"{value_column}_roll{window_int}_{function_name}"] = values

    return output


def autocorrelation(series: pd.Series, max_lag: int = 20) -> pd.DataFrame:
    """
    Funzione di autocorrelazione con banda di non significativita`.

    Un lag con |acf| oltre 1.96/sqrt(n) porta segnale utile come feature; la
    stagionalita` si legge come picco periodico.

    Args:
        series: Serie temporale ordinata nel tempo.
        max_lag: Numero massimo di lag da calcolare.

    Returns:
        DataFrame con lag, acf, confidence_bound e significant.
    """
    if not pd.api.types.is_numeric_dtype(series):
        raise InvalidInputError("autocorrelation richiede una serie numerica.")
    if max_lag < 1:
        raise InvalidInputError("max_lag deve essere almeno 1.")

    values = series.dropna().to_numpy(dtype=float)
    n = values.size
    if n <= max_lag + 1:
        raise InvalidInputError("Servono piu` osservazioni valide di max_lag + 1.")

    centered = values - values.mean()
    denominator = float((centered**2).sum())
    if denominator == 0:
        raise InvalidInputError("Serie costante: autocorrelazione non definita.")

    confidence_bound = 1.96 / np.sqrt(n)
    rows = []
    for lag in range(1, max_lag + 1):
        numerator = float((centered[lag:] * centered[:-lag]).sum())
        acf_value = numerator / denominator
        rows.append(
            {
                "lag": lag,
                "acf": acf_value,
                "confidence_bound": confidence_bound,
                "significant": abs(acf_value) > confidence_bound,
            }
        )
    return pd.DataFrame(rows)


def moving_average_decomposition(series: pd.Series, period: int) -> pd.DataFrame:
    """
    Decompone la serie in trend, stagionalita` e residuo (modello additivo).

    Trend = media mobile centrata di ampiezza period; stagionalita` = media dei
    valori detrendizzati per posizione nel ciclo, centrata a somma zero;
    residuo = quel che resta. Senza dipendenze da statsmodels.

    Args:
        series: Serie temporale ordinata nel tempo.
        period: Lunghezza del ciclo stagionale (12 per mesi, 7 per giorni).

    Returns:
        DataFrame con observed, trend, seasonal e residual, stesso indice della serie.
    """
    if not pd.api.types.is_numeric_dtype(series):
        raise InvalidInputError("moving_average_decomposition richiede una serie numerica.")
    if period < 2:
        raise InvalidInputError("period deve essere almeno 2.")
    if series.dropna().size < 2 * period:
        raise InvalidInputError("Servono almeno due cicli completi di osservazioni.")

    observed = series.astype(float)
    # Con period pari la media mobile semplice e` sfasata di mezzo passo: la si
    # centra con una seconda media a due termini.
    trend = observed.rolling(window=period, center=True, min_periods=period).mean()
    if period % 2 == 0:
        trend = trend.rolling(window=2, center=True, min_periods=2).mean().shift(-1)

    detrended = observed - trend
    cycle_position = np.arange(len(observed)) % period
    seasonal_means = detrended.groupby(cycle_position).transform("mean")
    # Vincolo di identificazione: la stagionalita` somma a zero sul ciclo.
    seasonal = seasonal_means - detrended.groupby(cycle_position).mean().mean()

    return pd.DataFrame(
        {
            "observed": observed,
            "trend": trend,
            "seasonal": seasonal,
            "residual": observed - trend - seasonal,
        },
        index=series.index,
    )
