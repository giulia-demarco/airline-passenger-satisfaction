"""Correlazione con le sue trappole: non-linearita`, outlier, multicollinearita`.

r misura solo l'associazione LINEARE, e` sensibile agli outlier e non implica
causazione (FPP cap. 8-9). Qui ogni coefficiente viene accompagnato dalle
diagnostiche che dicono se e` credibile.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .descriptives import _resolve_numeric_columns
from .exceptions import InvalidInputError
from .stats_tests import adjust_p_values, describe_correlation_strength

SUPPORTED_METHODS: tuple[str, ...] = ("pearson", "spearman", "kendall")

# Scarto minimo tra |spearman| e |pearson| che fa sospettare una relazione
# monotona ma non lineare.
LINEARITY_GAP_THRESHOLD: float = 0.10
# Variazione di r ottenibile togliendo UNA sola osservazione: sopra questa
# soglia il coefficiente e` guidato da pochi punti.
INFLUENCE_THRESHOLD: float = 0.10
# Sotto n = 30 la CLT non copre e r e` molto instabile.
SMALL_SAMPLE_N: int = 30
# VIF > 10 (R^2 > 0.9 sulle altre esplicative) = multicollinearita` grave.
VIF_SEVERE_THRESHOLD: float = 10.0


def correlation_matrix(
    dataframe: pd.DataFrame, columns: list[str] | None = None, method: str = "pearson"
) -> pd.DataFrame:
    """
    Calcola la matrice di correlazione sulle colonne numeriche.

    Args:
        dataframe: DataFrame sorgente.
        columns: Colonne numeriche target; se None usa tutte le numeriche.
        method: 'pearson' (lineare), 'spearman' (monotona su ranghi) o 'kendall'.

    Returns:
        DataFrame quadrato con i coefficienti.
    """
    method_normalized = method.strip().lower()
    if method_normalized not in SUPPORTED_METHODS:
        raise InvalidInputError(f"Metodo non supportato: usa uno tra {SUPPORTED_METHODS}.")

    selected_columns = _resolve_numeric_columns(dataframe, columns, "correlation_matrix")
    if len(selected_columns) < 2:
        raise InvalidInputError("Servono almeno due colonne numeriche.")

    return dataframe[selected_columns].corr(method=method_normalized)


def max_leave_one_out_delta(x_values: np.ndarray, y_values: np.ndarray) -> float:
    """
    Misura quanto r cambia al massimo togliendo una singola osservazione.

    Ricalcola r in O(1) per punto aggiornando le somme, quindi e` lineare in n.

    Args:
        x_values: Valori della prima variabile (senza NaN).
        y_values: Valori della seconda variabile (senza NaN).

    Returns:
        Massima variazione assoluta di r; NaN se non calcolabile.
    """
    n = x_values.size
    if n < 4:
        return float("nan")

    sum_x = x_values.sum()
    sum_y = y_values.sum()
    sum_xx = (x_values**2).sum()
    sum_yy = (y_values**2).sum()
    sum_xy = (x_values * y_values).sum()

    def pearson_from_sums(
        count: int, s_x: float, s_y: float, s_xx: float, s_yy: float, s_xy: float
    ) -> float:
        numerator = count * s_xy - s_x * s_y
        denominator = np.sqrt((count * s_xx - s_x**2) * (count * s_yy - s_y**2))
        return numerator / denominator if denominator > 0 else float("nan")

    full_r = pearson_from_sums(n, sum_x, sum_y, sum_xx, sum_yy, sum_xy)
    if not np.isfinite(full_r):
        return float("nan")

    reduced_r = np.array(
        [
            pearson_from_sums(
                n - 1,
                sum_x - x_values[i],
                sum_y - y_values[i],
                sum_xx - x_values[i] ** 2,
                sum_yy - y_values[i] ** 2,
                sum_xy - x_values[i] * y_values[i],
            )
            for i in range(n)
        ]
    )
    deltas = np.abs(reduced_r - full_r)
    return float(np.nanmax(deltas)) if np.isfinite(deltas).any() else float("nan")


def correlation_report(
    dataframe: pd.DataFrame,
    columns: list[str] | None = None,
    method: str = "pearson",
    alpha: float = 0.05,
    adjust_method: str | None = "holm",
    min_abs_correlation: float = 0.0,
) -> pd.DataFrame:
    """
    Report a coppie con coefficiente, significativita` e diagnostiche di fiducia.

    Ogni riga porta: r col metodo scelto, p-value (corretto per confronti
    multipli, perche` scandagliare k colonne vuol dire k(k-1)/2 test), il
    confronto con Spearman (gap = sospetto di non-linearita`) e l'influenza del
    singolo punto (delta r leave-one-out).

    Args:
        dataframe: DataFrame sorgente.
        columns: Colonne numeriche target; se None usa tutte le numeriche.
        method: 'pearson', 'spearman' o 'kendall'.
        alpha: Livello di significativita`.
        adjust_method: Correzione multipla ('bonferroni', 'holm', 'fdr_bh') o None.
        min_abs_correlation: Filtra le coppie con |r| sotto questa soglia.

    Returns:
        DataFrame ordinato per |r| decrescente.
    """
    method_normalized = method.strip().lower()
    if method_normalized not in SUPPORTED_METHODS:
        raise InvalidInputError(f"Metodo non supportato: usa uno tra {SUPPORTED_METHODS}.")
    if alpha <= 0 or alpha >= 1:
        raise InvalidInputError("alpha deve essere compreso tra 0 e 1.")

    selected_columns = _resolve_numeric_columns(dataframe, columns, "correlation_report")
    if len(selected_columns) < 2:
        raise InvalidInputError("Servono almeno due colonne numeriche.")

    correlation_function = {
        "pearson": stats.pearsonr,
        "spearman": stats.spearmanr,
        "kendall": stats.kendalltau,
    }[method_normalized]

    rows: list[dict[str, Any]] = []
    for x_column, y_column in combinations(selected_columns, 2):
        pair = dataframe[[x_column, y_column]].dropna()
        n_valid = int(len(pair))
        if n_valid < 3:
            continue

        x_values = pair[x_column].to_numpy(dtype=float)
        y_values = pair[y_column].to_numpy(dtype=float)
        if np.std(x_values) == 0 or np.std(y_values) == 0:
            continue

        correlation, p_value = correlation_function(x_values, y_values)
        pearson_r = float(stats.pearsonr(x_values, y_values)[0])
        spearman_r = float(stats.spearmanr(x_values, y_values)[0])
        linearity_gap = abs(spearman_r) - abs(pearson_r)
        influence = max_leave_one_out_delta(x_values, y_values)

        warnings: list[str] = []
        if n_valid < SMALL_SAMPLE_N:
            warnings.append("n_piccolo")
        if linearity_gap >= LINEARITY_GAP_THRESHOLD:
            warnings.append("possibile_non_linearita")
        if np.isfinite(influence) and influence >= INFLUENCE_THRESHOLD:
            warnings.append("outlier_influente")

        rows.append(
            {
                "x_column": x_column,
                "y_column": y_column,
                "n": n_valid,
                "method": method_normalized,
                "correlation": float(correlation),
                "abs_correlation": abs(float(correlation)),
                "strength": describe_correlation_strength(float(correlation)),
                "p_value": float(p_value),
                "pearson_r": pearson_r,
                "spearman_r": spearman_r,
                "linearity_gap": float(linearity_gap),
                "max_leave_one_out_delta": influence,
                "warnings": ";".join(warnings),
            }
        )

    report = pd.DataFrame(rows)
    if report.empty:
        return report

    if adjust_method is None:
        report["p_value_adjusted"] = report["p_value"]
    else:
        report["p_value_adjusted"] = adjust_p_values(
            report["p_value"].to_numpy(), method=adjust_method
        )
    report["adjust_method"] = adjust_method if adjust_method is not None else "none"
    report["reject_null"] = report["p_value_adjusted"] <= alpha

    report = report[report["abs_correlation"] >= min_abs_correlation]
    return report.sort_values(by="abs_correlation", ascending=False).reset_index(drop=True)


def variance_inflation_factors(
    dataframe: pd.DataFrame, columns: list[str] | None = None
) -> pd.DataFrame:
    """
    Calcola il VIF di ogni esplicativa: 1 / (1 - R^2 sulle altre).

    Serve prima di una regressione multipla: VIF alto significa che il
    coefficiente di quella variabile e` instabile perche` l'informazione e` gia`
    portata dalle altre.

    Args:
        dataframe: DataFrame con le sole esplicative candidate.
        columns: Colonne numeriche target; se None usa tutte le numeriche.

    Returns:
        DataFrame con column_name, r_squared, vif e severity.
    """
    selected_columns = _resolve_numeric_columns(dataframe, columns, "variance_inflation_factors")
    if len(selected_columns) < 2:
        raise InvalidInputError("Il VIF richiede almeno due colonne numeriche.")

    clean_frame = dataframe[selected_columns].dropna()
    if len(clean_frame) <= len(selected_columns):
        raise InvalidInputError("Servono piu` righe valide che colonne per stimare il VIF.")

    rows: list[dict[str, Any]] = []
    for column_name in selected_columns:
        target = clean_frame[column_name].to_numpy(dtype=float)
        other_columns = [name for name in selected_columns if name != column_name]
        design = clean_frame[other_columns].to_numpy(dtype=float)
        design_with_intercept = np.column_stack([np.ones(len(design)), design])

        coefficients, *_ = np.linalg.lstsq(design_with_intercept, target, rcond=None)
        predicted = design_with_intercept @ coefficients
        total_sum_squares = float(((target - target.mean()) ** 2).sum())
        residual_sum_squares = float(((target - predicted) ** 2).sum())

        if total_sum_squares == 0:
            r_squared = float("nan")
            vif = float("nan")
        else:
            r_squared = 1.0 - residual_sum_squares / total_sum_squares
            vif = float("inf") if r_squared >= 1.0 else 1.0 / (1.0 - r_squared)

        rows.append(
            {
                "column_name": column_name,
                "r_squared": r_squared,
                "vif": vif,
                "severity": (
                    "grave"
                    if np.isfinite(vif) and vif > VIF_SEVERE_THRESHOLD
                    else ("critica" if not np.isfinite(vif) else "accettabile")
                ),
            }
        )

    return pd.DataFrame(rows).sort_values(by="vif", ascending=False).reset_index(drop=True)
