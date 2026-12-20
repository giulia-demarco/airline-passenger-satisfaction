"""Regressione lineare (semplice e multipla) con diagnostica e intervalli.

Un R^2 alto non dice che il modello e` giusto: lo dicono i residui. Qui il fit
arriva sempre accompagnato da inferenza sui coefficienti, analisi dei residui
(normalita`, omoschedasticita`, autocorrelazione) e distinzione tra intervallo
per la MEDIA della risposta e intervallo di PREDIZIONE di una singola risposta.
Riferimenti: Ross cap. 9, FPP cap. 10-12.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .descriptives import _resolve_numeric_columns
from .exceptions import InvalidInputError

# Quota attesa di residui standardizzati entro +-2 se il modello regge.
EXPECTED_WITHIN_TWO_SD_PCT: float = 95.0
MIN_WITHIN_TWO_SD_PCT: float = 90.0
# Durbin-Watson: 2 = nessuna autocorrelazione, <1.5 positiva, >2.5 negativa.
DURBIN_WATSON_LOW: float = 1.5
DURBIN_WATSON_HIGH: float = 2.5


@dataclass(frozen=True)
class RegressionResult:
    """
    Esito di una regressione OLS con tutto il necessario per l'inferenza.

    Attributes:
        target: Nome della variabile dipendente.
        feature_names: Nomi delle esplicative, nell'ordine del design.
        n: Numero di osservazioni usate.
        intercept: Stima dell'intercetta.
        coefficients: Stima dei coefficienti per esplicativa.
        standard_errors: SE di intercetta e coefficienti.
        t_statistics: Statistiche t per H0: beta = 0.
        p_values: P-value bilaterali dei coefficienti.
        conf_int_lower: Estremo inferiore dell'intervallo dei coefficienti.
        conf_int_upper: Estremo superiore dell'intervallo dei coefficienti.
        confidence: Livello di confidenza degli intervalli.
        r_squared: Quota di varianza spiegata.
        adjusted_r_squared: R^2 corretto per il numero di esplicative.
        residual_standard_error: Stima di sigma (radice di SSR/(n-k-1)).
        f_statistic: F del modello complessivo.
        f_p_value: P-value della F.
        fitted_values: Valori predetti sui dati di stima.
        residuals: Residui osservato - predetto.
        xtx_inverse: Inversa di X'X, usata per gli intervalli di predizione.
        feature_ranges: Min/max di ogni esplicativa, per rilevare extrapolazione.
    """

    target: str
    feature_names: tuple[str, ...]
    n: int
    intercept: float
    coefficients: dict[str, float]
    standard_errors: dict[str, float]
    t_statistics: dict[str, float]
    p_values: dict[str, float]
    conf_int_lower: dict[str, float]
    conf_int_upper: dict[str, float]
    confidence: float
    r_squared: float
    adjusted_r_squared: float
    residual_standard_error: float
    f_statistic: float
    f_p_value: float
    fitted_values: np.ndarray = field(repr=False)
    residuals: np.ndarray = field(repr=False)
    xtx_inverse: np.ndarray = field(repr=False)
    feature_ranges: dict[str, tuple[float, float]] = field(repr=False, default_factory=dict)

    @property
    def degrees_of_freedom(self) -> int:
        """Gradi di liberta` residui: n - (numero parametri)."""
        return self.n - len(self.feature_names) - 1

    def coefficients_frame(self) -> pd.DataFrame:
        """
        Restituisce la tabella dei coefficienti in formato leggibile.

        Returns:
            DataFrame con term, coefficient, std_error, t, p_value, CI e significativita`.
        """
        terms = ["intercept", *self.feature_names]
        rows: list[dict[str, Any]] = []
        for term in terms:
            estimate = self.intercept if term == "intercept" else self.coefficients[term]
            rows.append(
                {
                    "term": term,
                    "coefficient": estimate,
                    "std_error": self.standard_errors[term],
                    "t_statistic": self.t_statistics[term],
                    "p_value": self.p_values[term],
                    "conf_int_lower": self.conf_int_lower[term],
                    "conf_int_upper": self.conf_int_upper[term],
                    "significant": self.conf_int_lower[term] * self.conf_int_upper[term] > 0,
                }
            )
        return pd.DataFrame(rows)

    def __str__(self) -> str:
        terms = " + ".join(f"{self.coefficients[name]:.4f}*{name}" for name in self.feature_names)
        return (
            f"RegressionResult({self.target} = {self.intercept:.4f} + {terms}; "
            f"n={self.n}, R2={self.r_squared:.4f}, "
            f"adj_R2={self.adjusted_r_squared:.4f}, sigma={self.residual_standard_error:.4f})"
        )


def fit_linear_regression(
    dataframe: pd.DataFrame,
    target: str,
    features: list[str] | None = None,
    confidence: float = 0.95,
) -> RegressionResult:
    """
    Stima una regressione OLS con inferenza completa sui coefficienti.

    Args:
        dataframe: DataFrame con target ed esplicative.
        target: Nome della variabile dipendente.
        features: Esplicative; se None usa tutte le numeriche tranne il target.
        confidence: Livello di confidenza per gli intervalli dei coefficienti.

    Returns:
        RegressionResult con stime, SE, t, p, intervalli, R^2 e residui.
    """
    if confidence <= 0 or confidence >= 1:
        raise InvalidInputError("confidence deve essere compreso tra 0 e 1.")
    if target not in dataframe.columns:
        raise InvalidInputError(f"Colonna target non trovata: {target}")
    if not pd.api.types.is_numeric_dtype(dataframe[target]):
        raise InvalidInputError(f"Il target deve essere numerico: {target}")

    if features is None:
        numeric_columns = _resolve_numeric_columns(dataframe, None, "fit_linear_regression")
        features = [name for name in numeric_columns if name != target]
    features = _resolve_numeric_columns(dataframe, features, "fit_linear_regression")
    if target in features:
        raise InvalidInputError("Il target non puo` essere anche esplicativa.")

    clean_frame = dataframe[[target, *features]].dropna()
    n = len(clean_frame)
    n_parameters = len(features) + 1
    if n <= n_parameters:
        raise InvalidInputError("Servono piu` osservazioni valide che parametri da stimare.")

    y_values = clean_frame[target].to_numpy(dtype=float)
    design = np.column_stack([np.ones(n), clean_frame[features].to_numpy(dtype=float)])

    xtx = design.T @ design
    if np.linalg.matrix_rank(xtx) < n_parameters:
        raise InvalidInputError(
            "Design matrix singolare: esplicative collineari (controlla variance_inflation_factors)."
        )
    xtx_inverse = np.linalg.inv(xtx)
    beta = xtx_inverse @ design.T @ y_values

    fitted_values = design @ beta
    residuals = y_values - fitted_values
    degrees_of_freedom = n - n_parameters
    residual_sum_squares = float(residuals @ residuals)
    total_sum_squares = float(((y_values - y_values.mean()) ** 2).sum())

    sigma_squared = residual_sum_squares / degrees_of_freedom
    residual_standard_error = float(np.sqrt(sigma_squared))
    standard_errors_array = np.sqrt(np.diag(xtx_inverse) * sigma_squared)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_statistics_array = beta / standard_errors_array
    p_values_array = 2 * stats.t.sf(np.abs(t_statistics_array), df=degrees_of_freedom)
    critical_value = float(stats.t.ppf(1.0 - (1.0 - confidence) / 2, df=degrees_of_freedom))

    r_squared = 1.0 - residual_sum_squares / total_sum_squares if total_sum_squares > 0 else np.nan
    adjusted_r_squared = (
        1.0 - (1.0 - r_squared) * (n - 1) / degrees_of_freedom if np.isfinite(r_squared) else np.nan
    )
    if len(features) > 0 and residual_sum_squares > 0:
        f_statistic = float(
            ((total_sum_squares - residual_sum_squares) / len(features)) / sigma_squared
        )
        f_p_value = float(stats.f.sf(f_statistic, len(features), degrees_of_freedom))
    else:
        f_statistic = f_p_value = float("nan")

    terms = ["intercept", *features]
    return RegressionResult(
        target=target,
        feature_names=tuple(features),
        n=n,
        intercept=float(beta[0]),
        coefficients={name: float(value) for name, value in zip(features, beta[1:], strict=True)},
        standard_errors=dict(zip(terms, standard_errors_array.astype(float), strict=True)),
        t_statistics=dict(zip(terms, t_statistics_array.astype(float), strict=True)),
        p_values=dict(zip(terms, p_values_array.astype(float), strict=True)),
        conf_int_lower=dict(
            zip(terms, (beta - critical_value * standard_errors_array).astype(float), strict=True)
        ),
        conf_int_upper=dict(
            zip(terms, (beta + critical_value * standard_errors_array).astype(float), strict=True)
        ),
        confidence=confidence,
        r_squared=float(r_squared),
        adjusted_r_squared=float(adjusted_r_squared),
        residual_standard_error=residual_standard_error,
        f_statistic=f_statistic,
        f_p_value=f_p_value,
        fitted_values=fitted_values,
        residuals=residuals,
        xtx_inverse=xtx_inverse,
        feature_ranges={
            name: (float(clean_frame[name].min()), float(clean_frame[name].max()))
            for name in features
        },
    )


def durbin_watson(residuals: np.ndarray) -> float:
    """
    Statistica di Durbin-Watson per autocorrelazione dei residui.

    Args:
        residuals: Residui nell'ordine di raccolta dei dati.

    Returns:
        Valore in [0, 4]: ~2 nessuna autocorrelazione, <1.5 positiva.
    """
    residual_array = np.asarray(residuals, dtype=float)
    if residual_array.size < 3:
        raise InvalidInputError("Servono almeno tre residui.")
    differences = np.diff(residual_array)
    denominator = float((residual_array**2).sum())
    return float((differences**2).sum() / denominator) if denominator > 0 else float("nan")


def breusch_pagan_test(result: RegressionResult, dataframe: pd.DataFrame) -> tuple[float, float]:
    """
    Test LM di Breusch-Pagan per eteroschedasticita`.

    Regredisce i residui al quadrato sulle esplicative: se la varianza dipende
    dalle x, l'R^2 ausiliario e` significativo e le SE dei coefficienti sono
    sbagliate. LM = n * R^2_aux ~ chi^2 con k gradi di liberta`.

    Args:
        result: Risultato della regressione da diagnosticare.
        dataframe: DataFrame originale (serve il design pulito).

    Returns:
        Tupla (statistica LM, p-value).
    """
    clean_frame = dataframe[[result.target, *result.feature_names]].dropna()
    squared_residuals = result.residuals**2
    design = np.column_stack(
        [np.ones(len(clean_frame)), clean_frame[list(result.feature_names)].to_numpy(dtype=float)]
    )

    coefficients, *_ = np.linalg.lstsq(design, squared_residuals, rcond=None)
    predicted = design @ coefficients
    total_sum_squares = float(((squared_residuals - squared_residuals.mean()) ** 2).sum())
    if total_sum_squares <= 0:
        return float("nan"), float("nan")

    residual_sum_squares = float(((squared_residuals - predicted) ** 2).sum())
    auxiliary_r_squared = 1.0 - residual_sum_squares / total_sum_squares
    lm_statistic = float(result.n * auxiliary_r_squared)
    p_value = float(stats.chi2.sf(lm_statistic, df=len(result.feature_names)))
    return lm_statistic, p_value


def regression_diagnostics(
    result: RegressionResult, dataframe: pd.DataFrame, alpha: float = 0.05
) -> pd.DataFrame:
    """
    Verifica le quattro assunzioni della regressione sui residui.

    Controlla normalita` (Shapiro), omoschedasticita` (Breusch-Pagan),
    indipendenza (Durbin-Watson) e concentrazione dei residui standardizzati
    entro +-2. Ogni riga porta valore, soglia e verdetto.

    Args:
        result: Risultato della regressione.
        dataframe: DataFrame originale usato per la stima.
        alpha: Livello di significativita` dei test diagnostici.

    Returns:
        DataFrame con check, statistic, p_value, verdict e note.
    """
    if alpha <= 0 or alpha >= 1:
        raise InvalidInputError("alpha deve essere compreso tra 0 e 1.")

    standardized_residuals = result.residuals / result.residual_standard_error
    within_two_pct = float((np.abs(standardized_residuals) <= 2).mean() * 100)

    rows: list[dict[str, Any]] = []

    if 3 <= result.n <= 5000:
        shapiro_result = stats.shapiro(result.residuals)
        shapiro_statistic = float(shapiro_result.statistic)
        shapiro_p_value = float(shapiro_result.pvalue)
    else:
        shapiro_statistic = shapiro_p_value = float("nan")
    rows.append(
        {
            "check": "normalita_residui",
            "statistic": shapiro_statistic,
            "p_value": shapiro_p_value,
            "verdict": (
                "ok" if not np.isfinite(shapiro_p_value) or shapiro_p_value > alpha else "violata"
            ),
            "note": "shapiro-wilk sui residui; p<=alpha => errori non normali",
        }
    )

    lm_statistic, lm_p_value = breusch_pagan_test(result, dataframe)
    rows.append(
        {
            "check": "omoschedasticita",
            "statistic": lm_statistic,
            "p_value": lm_p_value,
            "verdict": "ok" if not np.isfinite(lm_p_value) or lm_p_value > alpha else "violata",
            "note": "breusch-pagan; violata => SE inaffidabili, considera WLS o log(y)",
        }
    )

    durbin_watson_statistic = durbin_watson(result.residuals)
    rows.append(
        {
            "check": "indipendenza_residui",
            "statistic": durbin_watson_statistic,
            "p_value": float("nan"),
            "verdict": (
                "ok"
                if DURBIN_WATSON_LOW <= durbin_watson_statistic <= DURBIN_WATSON_HIGH
                else "violata"
            ),
            "note": f"durbin-watson atteso in [{DURBIN_WATSON_LOW}, {DURBIN_WATSON_HIGH}]",
        }
    )

    rows.append(
        {
            "check": "residui_entro_2sd",
            "statistic": within_two_pct,
            "p_value": float("nan"),
            "verdict": "ok" if within_two_pct >= MIN_WITHIN_TWO_SD_PCT else "violata",
            "note": f"atteso ~{EXPECTED_WITHIN_TWO_SD_PCT}% se gli errori sono normali",
        }
    )

    return pd.DataFrame(rows)


def predict_with_interval(
    result: RegressionResult,
    new_data: pd.DataFrame,
    confidence: float = 0.95,
    kind: str = "prediction",
) -> pd.DataFrame:
    """
    Predice con intervallo per la media della risposta o per una singola risposta.

    L'intervallo di PREDIZIONE (kind='prediction') e` piu` largo perche` include
    la variabilita` del singolo caso oltre all'incertezza sui coefficienti;
    quello per la MEDIA (kind='mean') copre solo il valore atteso.

    Args:
        result: Risultato della regressione.
        new_data: DataFrame con le esplicative del modello.
        confidence: Livello di confidenza.
        kind: 'prediction' o 'mean'.

    Returns:
        DataFrame con predicted, lower, upper, standard_error e flag extrapolazione.
    """
    if confidence <= 0 or confidence >= 1:
        raise InvalidInputError("confidence deve essere compreso tra 0 e 1.")
    kind_normalized = kind.strip().lower()
    if kind_normalized not in {"prediction", "mean"}:
        raise InvalidInputError("kind deve essere 'prediction' o 'mean'.")

    missing_features = [name for name in result.feature_names if name not in new_data.columns]
    if missing_features:
        raise InvalidInputError(f"Colonne mancanti in new_data: {missing_features}")

    feature_matrix = new_data[list(result.feature_names)].to_numpy(dtype=float)
    if np.isnan(feature_matrix).any():
        raise InvalidInputError("new_data contiene NaN nelle esplicative.")

    design = np.column_stack([np.ones(len(new_data)), feature_matrix])
    beta = np.array([result.intercept, *[result.coefficients[n] for n in result.feature_names]])
    predicted = design @ beta

    leverage = np.einsum("ij,jk,ik->i", design, result.xtx_inverse, design)
    variance_multiplier = leverage + (1.0 if kind_normalized == "prediction" else 0.0)
    standard_error = result.residual_standard_error * np.sqrt(variance_multiplier)
    critical_value = float(stats.t.ppf(1.0 - (1.0 - confidence) / 2, df=result.degrees_of_freedom))

    extrapolation_flags = np.zeros(len(new_data), dtype=bool)
    for index, name in enumerate(result.feature_names):
        minimum, maximum = result.feature_ranges[name]
        column = feature_matrix[:, index]
        extrapolation_flags |= (column < minimum) | (column > maximum)

    return pd.DataFrame(
        {
            "predicted": predicted,
            "lower": predicted - critical_value * standard_error,
            "upper": predicted + critical_value * standard_error,
            "standard_error": standard_error,
            "interval_kind": kind_normalized,
            "extrapolation": extrapolation_flags,
        },
        index=new_data.index,
    )
