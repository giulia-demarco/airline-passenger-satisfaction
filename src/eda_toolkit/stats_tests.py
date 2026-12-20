"""Test statistici helper per EDA."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from .exceptions import InvalidInputError


@dataclass(frozen=True)
class ChiSquareResult:
    """
    Risultato del test chi-quadro di indipendenza.

    Attributes:
        statistic: Valore statistica chi-quadro.
        p_value: P-value del test.
        dof: Gradi di liberta`.
        expected: Frequenze attese.
        used_yates_correction: Flag utilizzo correzione di Yates.
        low_expected_ratio: Quota celle con frequenza attesa < 5.
        reject_null: True se si rifiuta H0 a livello alpha.
    """

    statistic: float
    p_value: float
    dof: int
    expected: np.ndarray
    used_yates_correction: bool
    low_expected_ratio: float
    reject_null: bool

    def __str__(self) -> str:
        return (
            "ChiSquareResult("
            f"statistic={self.statistic:.4f}, p_value={self.p_value:.6f}, "
            f"dof={self.dof}, yates={self.used_yates_correction}, "
            f"low_expected_ratio={self.low_expected_ratio:.2%}, reject_null={self.reject_null})"
        )


def run_chi_square_independence(
    dataframe: pd.DataFrame,
    x_column: str,
    y_column: str,
    alpha: float = 0.05,
    low_expected_threshold: float = 0.20,
) -> ChiSquareResult:
    """
    Esegue test chi-quadro con gestione automatica correzione di Yates su tabelle 2x2.

    Nota pratica: per assunzioni robuste, frequenze attese basse dovrebbero essere limitate.

    Args:
        dataframe: DataFrame input.
        x_column: Prima variabile categorica.
        y_column: Seconda variabile categorica.
        alpha: Livello significativita`.
        low_expected_threshold: Soglia warning per celle attese < 5.

    Returns:
        Oggetto ChiSquareResult.
    """
    if x_column not in dataframe.columns or y_column not in dataframe.columns:
        raise InvalidInputError("Almeno una colonna non e` presente nel DataFrame.")
    if alpha <= 0 or alpha >= 1:
        raise InvalidInputError("alpha deve essere compreso tra 0 e 1.")

    contingency = pd.crosstab(dataframe[x_column], dataframe[y_column], dropna=False)
    if contingency.empty:
        raise InvalidInputError("Tabella di contingenza vuota.")

    use_yates = contingency.shape == (2, 2)
    statistic, p_value, dof, expected = chi2_contingency(contingency.values, correction=use_yates)
    low_expected_ratio = float((expected < 5).sum() / expected.size)
    reject_null = bool(p_value <= alpha)

    if low_expected_ratio > low_expected_threshold:
        # Non blocca il test, ma segnala che l'interpretazione deve essere prudente.
        pass

    return ChiSquareResult(
        statistic=float(statistic),
        p_value=float(p_value),
        dof=int(dof),
        expected=expected,
        used_yates_correction=use_yates,
        low_expected_ratio=low_expected_ratio,
        reject_null=reject_null,
    )


def describe_correlation_strength(correlation: float) -> str:
    """
    Interpreta la forza della correlazione in base al valore assoluto.

    Args:
        correlation: Coefficiente di correlazione.

    Returns:
        Etichetta di forza ('none', 'weak', 'moderate', 'strong').
    """
    abs_corr = abs(correlation)
    if abs_corr < 0.25:
        return "none"
    if abs_corr < 0.50:
        return "weak"
    if abs_corr < 0.75:
        return "moderate"
    return "strong"


def adjust_p_values(p_values: list[float] | np.ndarray, method: str = "bonferroni") -> np.ndarray:
    """
    Corregge una lista di p-value per confronti multipli.

    Metodi supportati:
        - bonferroni: controllo FWER conservativo
        - holm: controllo FWER, meno conservativo di Bonferroni
        - fdr_bh: Benjamini-Hochberg per controllo FDR

    Args:
        p_values: Lista/array dei p-value non corretti.
        method: Metodo di correzione ('bonferroni', 'holm', 'fdr_bh').

    Returns:
        Array numpy con p-value corretti nello stesso ordine di input.
    """
    p_values_array = np.asarray(p_values, dtype=float)
    if p_values_array.size == 0:
        raise InvalidInputError("p_values non puo` essere vuoto.")
    if np.any((p_values_array < 0) | (p_values_array > 1)):
        raise InvalidInputError("Tutti i p-value devono essere compresi tra 0 e 1.")

    method_normalized = method.strip().lower()
    m = p_values_array.size

    if method_normalized == "bonferroni":
        return np.minimum(p_values_array * m, 1.0)

    order = np.argsort(p_values_array)
    p_sorted = p_values_array[order]

    if method_normalized == "holm":
        factors = np.arange(m, 0, -1, dtype=float)
        adjusted_sorted = p_sorted * factors
        adjusted_sorted = np.maximum.accumulate(adjusted_sorted)
        adjusted_sorted = np.minimum(adjusted_sorted, 1.0)

        adjusted = np.empty_like(adjusted_sorted)
        adjusted[order] = adjusted_sorted
        return adjusted

    if method_normalized in {"fdr_bh", "bh", "benjamini-hochberg"}:
        ranks = np.arange(1, m + 1, dtype=float)
        adjusted_sorted = p_sorted * m / ranks
        adjusted_sorted = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
        adjusted_sorted = np.minimum(adjusted_sorted, 1.0)

        adjusted = np.empty_like(adjusted_sorted)
        adjusted[order] = adjusted_sorted
        return adjusted

    raise InvalidInputError("Metodo non supportato. Usa 'bonferroni', 'holm' o 'fdr_bh'.")


def multiple_testing_report(
    p_values: list[float] | np.ndarray,
    alpha: float = 0.05,
    method: str = "bonferroni",
) -> pd.DataFrame:
    """
    Crea report con p-value raw/corretti e decisione di rifiuto H0.

    Args:
        p_values: Lista/array p-value raw.
        alpha: Soglia di significativita`.
        method: Metodo di correzione multipla.

    Returns:
        DataFrame con colonne: test_id, p_value, p_value_adjusted, reject_null.
    """
    if alpha <= 0 or alpha >= 1:
        raise InvalidInputError("alpha deve essere compreso tra 0 e 1.")

    p_values_array = np.asarray(p_values, dtype=float)
    p_adjusted = adjust_p_values(p_values_array, method=method)
    reject_mask = p_adjusted <= alpha

    return pd.DataFrame(
        {
            "test_id": np.arange(1, len(p_values_array) + 1),
            "p_value": p_values_array,
            "p_value_adjusted": p_adjusted,
            "reject_null": reject_mask,
            "method": method,
            "alpha": alpha,
        }
    )


def suggest_multiple_testing_method(
    prioritize: str = "fwer", dependence_assumed: bool = False
) -> str:
    """
    Suggerisce una correzione multipla in base all'obiettivo statistico.

    Args:
        prioritize: 'fwer' (ridurre falsi positivi) o 'fdr' (massimizzare potenza).
        dependence_assumed: True se i test sono fortemente dipendenti.

    Returns:
        Metodo consigliato tra 'holm', 'bonferroni', 'fdr_bh'.
    """
    prioritize_normalized = prioritize.strip().lower()
    if prioritize_normalized not in {"fwer", "fdr"}:
        raise InvalidInputError("prioritize deve essere 'fwer' oppure 'fdr'.")

    if prioritize_normalized == "fwer":
        return "holm" if not dependence_assumed else "bonferroni"
    return "fdr_bh"
