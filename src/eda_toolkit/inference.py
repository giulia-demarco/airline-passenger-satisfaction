"""Inferenza: dal campione alla popolazione (stime, SE, intervalli, sample size).

Impianto: la SE dice di quanto la stima balla, l'intervallo la accompagna con
la sua incertezza. Interpretazione frequentista: e` la PROCEDURA che copre il
parametro nel 95% dei campioni, non "il parametro sta qui col 95% di probabilita`".
Riferimenti: Ross cap. 6-7, FPP parti V-VI.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .exceptions import InvalidInputError

# Sotto n = 30 la CLT non e` garantita: serve la normalita` dei dati.
CLT_MIN_N: int = 30
# Regola per l'approssimazione normale della binomiale.
NORMAL_APPROX_MIN_SUCCESSES: float = 10.0


@dataclass(frozen=True)
class EstimateInterval:
    """
    Stima puntuale con intervallo di confidenza.

    Attributes:
        estimate: Stima puntuale del parametro.
        lower: Estremo inferiore dell'intervallo.
        upper: Estremo superiore dell'intervallo.
        standard_error: Errore standard della stima.
        margin_of_error: Semiampiezza dell'intervallo.
        confidence: Livello di confidenza (es. 0.95).
        n: Numerosita` usata.
        method: Metodo/distribuzione impiegata.
        warnings: Assunzioni a rischio, separate da ';'.
    """

    estimate: float
    lower: float
    upper: float
    standard_error: float
    margin_of_error: float
    confidence: float
    n: int
    method: str
    warnings: str = ""

    def __str__(self) -> str:
        warning_text = f", warnings={self.warnings}" if self.warnings else ""
        return (
            f"EstimateInterval(estimate={self.estimate:.4f}, "
            f"ci{self.confidence:.0%}=[{self.lower:.4f}, {self.upper:.4f}], "
            f"se={self.standard_error:.4f}, n={self.n}, method={self.method}{warning_text})"
        )


def _validate_confidence(confidence: float) -> None:
    """
    Verifica che il livello di confidenza sia una probabilita` valida.

    Args:
        confidence: Livello di confidenza atteso in (0, 1).
    """
    if confidence <= 0 or confidence >= 1:
        raise InvalidInputError("confidence deve essere compreso tra 0 e 1.")


def _clean_values(values: Sequence[float] | np.ndarray | pd.Series, caller: str) -> np.ndarray:
    """
    Converte l'input in array float senza NaN.

    Args:
        values: Dati numerici in qualunque forma sequenziale.
        caller: Nome funzione chiamante per i messaggi d'errore.

    Returns:
        Array numpy dei valori validi.
    """
    array = np.asarray(pd.Series(values).dropna(), dtype=float)
    if array.size < 2:
        raise InvalidInputError(f"{caller}: servono almeno due osservazioni valide.")
    return array


def standard_error_mean(values: Sequence[float] | np.ndarray | pd.Series) -> float:
    """
    Calcola la SE della media campionaria: s / sqrt(n).

    Args:
        values: Dati numerici.

    Returns:
        Errore standard della media.
    """
    array = _clean_values(values, "standard_error_mean")
    return float(array.std(ddof=1) / math.sqrt(array.size))


def standard_error_proportion(proportion: float, n: int) -> float:
    """
    Calcola la SE di una proporzione: sqrt(p*(1-p)/n) (box 0-1 di FPP).

    Args:
        proportion: Proporzione campionaria in [0, 1].
        n: Numerosita` campionaria.

    Returns:
        Errore standard della proporzione.
    """
    if not 0.0 <= proportion <= 1.0:
        raise InvalidInputError("proportion deve essere compreso tra 0 e 1.")
    if n <= 0:
        raise InvalidInputError("n deve essere positivo.")
    return float(math.sqrt(proportion * (1.0 - proportion) / n))


def confidence_interval_mean(
    values: Sequence[float] | np.ndarray | pd.Series,
    confidence: float = 0.95,
    population_sigma: float | None = None,
) -> EstimateInterval:
    """
    Intervallo di confidenza per la media.

    Con sigma ignota usa t di Student con n-1 gradi di liberta`; con sigma nota
    usa la normale. Segnala il rischio quando n < 30 (serve normalita` dei dati).

    Args:
        values: Dati numerici del campione.
        confidence: Livello di confidenza.
        population_sigma: SD della popolazione se nota.

    Returns:
        EstimateInterval con stima, intervallo e SE.
    """
    _validate_confidence(confidence)
    array = _clean_values(values, "confidence_interval_mean")
    n = array.size
    mean_value = float(array.mean())
    alpha = 1.0 - confidence

    warnings: list[str] = []
    if population_sigma is not None:
        if population_sigma <= 0:
            raise InvalidInputError("population_sigma deve essere positivo.")
        standard_error = float(population_sigma / math.sqrt(n))
        critical_value = float(stats.norm.ppf(1.0 - alpha / 2))
        method = "z (sigma nota)"
    else:
        standard_error = float(array.std(ddof=1) / math.sqrt(n))
        critical_value = float(stats.t.ppf(1.0 - alpha / 2, df=n - 1))
        method = f"t (df={n - 1})"
    if n < CLT_MIN_N:
        warnings.append("n_piccolo_richiede_normalita")

    margin = critical_value * standard_error
    return EstimateInterval(
        estimate=mean_value,
        lower=mean_value - margin,
        upper=mean_value + margin,
        standard_error=standard_error,
        margin_of_error=margin,
        confidence=confidence,
        n=n,
        method=method,
        warnings=";".join(warnings),
    )


def confidence_interval_proportion(
    successes: int, n: int, confidence: float = 0.95, method: str = "wilson"
) -> EstimateInterval:
    """
    Intervallo di confidenza per una proporzione.

    'wilson' e` preferibile: resta dentro [0, 1] e regge anche con p vicino a 0/1
    o n piccolo. 'wald' e` la formula da manuale p +- z*sqrt(pq/n), valida solo
    se n*p*(1-p) >= 10.

    Args:
        successes: Numero di successi osservati.
        n: Numerosita` campionaria.
        confidence: Livello di confidenza.
        method: 'wilson' o 'wald'.

    Returns:
        EstimateInterval con la proporzione e il suo intervallo.
    """
    _validate_confidence(confidence)
    if n <= 0:
        raise InvalidInputError("n deve essere positivo.")
    if successes < 0 or successes > n:
        raise InvalidInputError("successes deve essere compreso tra 0 e n.")

    method_normalized = method.strip().lower()
    if method_normalized not in {"wilson", "wald"}:
        raise InvalidInputError("Metodo non supportato: usa 'wilson' o 'wald'.")

    proportion = successes / n
    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2))
    standard_error = standard_error_proportion(proportion, n)

    warnings: list[str] = []
    if n * proportion * (1.0 - proportion) < NORMAL_APPROX_MIN_SUCCESSES:
        warnings.append("approssimazione_normale_debole")

    if method_normalized == "wald":
        margin = z * standard_error
        lower, upper = proportion - margin, proportion + margin
    else:
        denominator = 1.0 + z**2 / n
        center = (proportion + z**2 / (2 * n)) / denominator
        half_width = (
            z * math.sqrt(proportion * (1.0 - proportion) / n + z**2 / (4 * n**2)) / denominator
        )
        lower, upper = center - half_width, center + half_width
        margin = half_width

    return EstimateInterval(
        estimate=proportion,
        lower=max(0.0, float(lower)),
        upper=min(1.0, float(upper)),
        standard_error=standard_error,
        margin_of_error=float(margin),
        confidence=confidence,
        n=n,
        method=method_normalized,
        warnings=";".join(warnings),
    )


def confidence_interval_difference_means(
    first_values: Sequence[float] | np.ndarray | pd.Series,
    second_values: Sequence[float] | np.ndarray | pd.Series,
    confidence: float = 0.95,
    equal_variance: bool = False,
) -> EstimateInterval:
    """
    Intervallo di confidenza per la differenza tra due medie.

    Default Welch (varianze diverse, df di Welch-Satterthwaite): non assume
    l'uguaglianza delle varianze, che raramente e` verificabile. Con
    equal_variance=True usa la SD pooled e df = n1 + n2 - 2.

    Args:
        first_values: Dati del primo gruppo.
        second_values: Dati del secondo gruppo.
        confidence: Livello di confidenza.
        equal_variance: True per t pooled, False per Welch.

    Returns:
        EstimateInterval sulla differenza (primo - secondo).
    """
    _validate_confidence(confidence)
    first = _clean_values(first_values, "confidence_interval_difference_means")
    second = _clean_values(second_values, "confidence_interval_difference_means")

    n1, n2 = first.size, second.size
    var1, var2 = float(first.var(ddof=1)), float(second.var(ddof=1))
    difference = float(first.mean() - second.mean())

    if equal_variance:
        pooled_variance = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
        standard_error = math.sqrt(pooled_variance * (1 / n1 + 1 / n2))
        degrees_of_freedom = n1 + n2 - 2
        method = f"t pooled (df={degrees_of_freedom})"
    else:
        standard_error = math.sqrt(var1 / n1 + var2 / n2)
        # Welch-Satterthwaite: df frazionari, piu` prudenti del pooled.
        numerator = (var1 / n1 + var2 / n2) ** 2
        denominator = (var1 / n1) ** 2 / (n1 - 1) + (var2 / n2) ** 2 / (n2 - 1)
        degrees_of_freedom = numerator / denominator if denominator > 0 else n1 + n2 - 2
        method = f"t welch (df={degrees_of_freedom:.1f})"

    critical_value = float(stats.t.ppf(1.0 - (1.0 - confidence) / 2, df=degrees_of_freedom))
    margin = critical_value * standard_error

    warnings: list[str] = []
    if min(n1, n2) < CLT_MIN_N:
        warnings.append("n_piccolo_richiede_normalita")

    return EstimateInterval(
        estimate=difference,
        lower=difference - margin,
        upper=difference + margin,
        standard_error=float(standard_error),
        margin_of_error=float(margin),
        confidence=confidence,
        n=n1 + n2,
        method=method,
        warnings=";".join(warnings),
    )


def bootstrap_confidence_interval(
    values: Sequence[float] | np.ndarray | pd.Series,
    statistic: Callable[[np.ndarray], float] = np.mean,
    confidence: float = 0.95,
    n_resamples: int = 5000,
    random_state: int | None = None,
) -> EstimateInterval:
    """
    Intervallo percentile via bootstrap, senza assunzioni di forma.

    Utile quando la statistica non ha una distribuzione campionaria nota
    (mediana, IQR, quantili) o quando i dati non sono normali. Non salva da
    campioni troppo piccoli: il bootstrap ricicla i dati, non li crea.

    Args:
        values: Dati numerici del campione.
        statistic: Funzione da applicare a ogni ricampionamento.
        confidence: Livello di confidenza.
        n_resamples: Numero di ricampionamenti con reinserimento.
        random_state: Seed per riproducibilita`.

    Returns:
        EstimateInterval con la statistica osservata e i percentili bootstrap.
    """
    _validate_confidence(confidence)
    if n_resamples < 100:
        raise InvalidInputError("n_resamples deve essere almeno 100.")

    array = _clean_values(values, "bootstrap_confidence_interval")
    n = array.size
    generator = np.random.default_rng(random_state)
    resample_indexes = generator.integers(0, n, size=(n_resamples, n))
    bootstrap_statistics = np.array([statistic(array[index]) for index in resample_indexes])

    alpha = 1.0 - confidence
    lower = float(np.percentile(bootstrap_statistics, alpha / 2 * 100))
    upper = float(np.percentile(bootstrap_statistics, (1.0 - alpha / 2) * 100))
    observed = float(statistic(array))

    warnings: list[str] = []
    if n < CLT_MIN_N:
        warnings.append("n_piccolo_bootstrap_instabile")

    return EstimateInterval(
        estimate=observed,
        lower=lower,
        upper=upper,
        standard_error=float(bootstrap_statistics.std(ddof=1)),
        margin_of_error=float((upper - lower) / 2),
        confidence=confidence,
        n=n,
        method=f"bootstrap percentile ({n_resamples} resamples)",
        warnings=";".join(warnings),
    )


def required_sample_size_mean(
    margin_of_error: float, population_sigma: float, confidence: float = 0.95
) -> int:
    """
    Numerosita` per stimare una media con un margine d'errore dato.

    Formula: n = (z_{alpha/2} * sigma / d)^2, arrotondata per eccesso.

    Args:
        margin_of_error: Semiampiezza desiderata dell'intervallo.
        population_sigma: SD attesa della popolazione (da pilota o letteratura).
        confidence: Livello di confidenza.

    Returns:
        Numerosita` campionaria minima.
    """
    _validate_confidence(confidence)
    if margin_of_error <= 0:
        raise InvalidInputError("margin_of_error deve essere positivo.")
    if population_sigma <= 0:
        raise InvalidInputError("population_sigma deve essere positivo.")

    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2))
    return int(math.ceil((z * population_sigma / margin_of_error) ** 2))


def required_sample_size_proportion(
    margin_of_error: float, expected_proportion: float = 0.5, confidence: float = 0.95
) -> int:
    """
    Numerosita` per stimare una proporzione con un margine d'errore dato.

    Formula: n = z^2 * p * (1-p) / d^2. Con p ignota usa 0.5 (caso peggiore).

    Args:
        margin_of_error: Semiampiezza desiderata dell'intervallo.
        expected_proportion: Proporzione attesa.
        confidence: Livello di confidenza.

    Returns:
        Numerosita` campionaria minima.
    """
    _validate_confidence(confidence)
    if margin_of_error <= 0 or margin_of_error >= 1:
        raise InvalidInputError("margin_of_error deve essere compreso tra 0 e 1.")
    if not 0.0 < expected_proportion < 1.0:
        raise InvalidInputError("expected_proportion deve essere compreso tra 0 e 1.")

    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2))
    return int(
        math.ceil(z**2 * expected_proportion * (1.0 - expected_proportion) / margin_of_error**2)
    )


def required_sample_size_two_means(
    expected_difference: float,
    population_sigma: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """
    Numerosita` PER GRUPPO per rilevare una differenza tra due medie.

    Formula: n = 2 * (z_{alpha/2} + z_beta)^2 * sigma^2 / delta^2. Fissare la
    potenza a priori evita lo studio sottodimensionato, dove "non significativo"
    non dice nulla.

    Args:
        expected_difference: Differenza minima che si vuole rilevare.
        population_sigma: SD attesa (comune ai due gruppi).
        alpha: Probabilita` di errore di I tipo.
        power: Potenza desiderata (1 - beta).

    Returns:
        Numerosita` minima per ciascun gruppo.
    """
    if alpha <= 0 or alpha >= 1:
        raise InvalidInputError("alpha deve essere compreso tra 0 e 1.")
    if power <= 0 or power >= 1:
        raise InvalidInputError("power deve essere compreso tra 0 e 1.")
    if expected_difference == 0:
        raise InvalidInputError("expected_difference non puo` essere zero.")
    if population_sigma <= 0:
        raise InvalidInputError("population_sigma deve essere positivo.")

    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2))
    z_beta = float(stats.norm.ppf(power))
    n_per_group = 2 * (z_alpha + z_beta) ** 2 * population_sigma**2 / expected_difference**2
    return int(math.ceil(n_per_group))
