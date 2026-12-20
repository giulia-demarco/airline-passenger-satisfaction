"""Validazione di un'analisi: i quattro tranelli e come misurarli.

FPP cap. 29 in forma eseguibile: significativita` non e` importanza, testare
molte ipotesi fabbrica p piccoli, il p-value vale quanto il meccanismo di caso
che lo genera, e un test non dice la causa. Queste funzioni servono a fermare
la conclusione sbagliata prima che finisca in un report.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .exceptions import InvalidInputError

# Sotto questo |d| l'effetto e` convenzionalmente trascurabile (Cohen).
DEFAULT_MINIMUM_RELEVANT_EFFECT: float = 0.20
# Potenza minima accettabile per interpretare un "non significativo".
ADEQUATE_POWER: float = 0.80


SUPPORTED_DESIGNS: tuple[str, ...] = ("two_groups", "paired")


def _validate_design(design: str) -> str:
    """
    Normalizza e valida il disegno dello studio.

    Args:
        design: 'two_groups' (gruppi indipendenti) o 'paired' (misure appaiate).

    Returns:
        Il disegno normalizzato.
    """
    design_normalized = design.strip().lower()
    if design_normalized not in SUPPORTED_DESIGNS:
        raise InvalidInputError(f"design deve essere uno tra {SUPPORTED_DESIGNS}.")
    return design_normalized


@dataclass(frozen=True)
class SignificanceVerdict:
    """
    Lettura congiunta di p-value, effect size e potenza.

    Attributes:
        p_value: P-value osservato.
        effect_size: Dimensione dell'effetto (standardizzata, es. d di Cohen).
        alpha: Soglia di significativita`.
        n: Numerosita` per gruppo usata per la potenza.
        statistically_significant: True se p <= alpha.
        practically_relevant: True se |effect_size| >= soglia di rilevanza.
        achieved_power: Potenza stimata a posteriori per quell'effetto.
        verdict: Codice sintetico dell'esito.
        message: Spiegazione in italiano.
    """

    p_value: float
    effect_size: float
    alpha: float
    n: int | None
    statistically_significant: bool
    practically_relevant: bool
    achieved_power: float
    verdict: str
    message: str

    def __str__(self) -> str:
        return f"SignificanceVerdict({self.verdict}: {self.message})"


def expected_false_positives(n_tests: int, alpha: float = 0.05) -> float:
    """
    Numero di risultati "significativi" attesi per puro caso.

    Se fai n test tutti su ipotesi nulle vere, ne aspetti alpha * n sotto soglia:
    e` la misura del data snooping.

    Args:
        n_tests: Numero di test eseguiti (o di ipotesi scandagliate).
        alpha: Soglia di significativita` usata.

    Returns:
        Attesa dei falsi positivi.
    """
    if n_tests < 1:
        raise InvalidInputError("n_tests deve essere almeno 1.")
    if alpha <= 0 or alpha >= 1:
        raise InvalidInputError("alpha deve essere compreso tra 0 e 1.")
    return float(n_tests * alpha)


def achieved_power_two_means(n_per_group: int, effect_size: float, alpha: float = 0.05) -> float:
    """
    Potenza a posteriori di un confronto tra due medie.

    Approssimazione normale: power = P(Z > z_{alpha/2} - d*sqrt(n/2)).
    Serve a interpretare un "non significativo": con potenza bassa il test non
    era in grado di vedere l'effetto, quindi non prova l'assenza.

    Args:
        n_per_group: Numerosita` per gruppo.
        effect_size: Effetto standardizzato atteso o osservato (d di Cohen).
        alpha: Probabilita` di errore di I tipo.

    Returns:
        Potenza stimata in [0, 1].
    """
    if n_per_group < 2:
        raise InvalidInputError("n_per_group deve essere almeno 2.")
    if alpha <= 0 or alpha >= 1:
        raise InvalidInputError("alpha deve essere compreso tra 0 e 1.")

    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2))
    noncentrality = abs(effect_size) * math.sqrt(n_per_group / 2.0)
    return float(stats.norm.sf(z_alpha - noncentrality) + stats.norm.cdf(-z_alpha - noncentrality))


def achieved_power_paired(n_pairs: int, effect_size: float, alpha: float = 0.05) -> float:
    """
    Potenza a posteriori di un confronto APPAIATO (before/after, stessi fold).

    Nel disegno appaiato conta la variabilita` delle DIFFERENZE, quindi
    l'effetto e` d_z = media(differenze) / SD(differenze) e la non centralita`
    e` d_z*sqrt(n), non d*sqrt(n/2) come tra gruppi indipendenti: appaiare i
    dati elimina la variabilita` tra soggetti e alza la potenza a parita` di n.

    Args:
        n_pairs: Numero di coppie (es. numero di fold).
        effect_size: Effetto standardizzato sulle differenze (d_z di Cohen).
        alpha: Probabilita` di errore di I tipo.

    Returns:
        Potenza stimata in [0, 1].
    """
    if n_pairs < 2:
        raise InvalidInputError("n_pairs deve essere almeno 2.")
    if alpha <= 0 or alpha >= 1:
        raise InvalidInputError("alpha deve essere compreso tra 0 e 1.")

    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2))
    noncentrality = abs(effect_size) * math.sqrt(n_pairs)
    return float(stats.norm.sf(z_alpha - noncentrality) + stats.norm.cdf(-z_alpha - noncentrality))


def paired_effect_size(
    first_values: Sequence[float] | np.ndarray | pd.Series,
    second_values: Sequence[float] | np.ndarray | pd.Series,
) -> float:
    """
    Calcola d_z: media delle differenze diviso la loro SD.

    E` l'effetto giusto da passare a achieved_power_paired e a
    practical_significance_report(design='paired').

    Args:
        first_values: Prima misurazione (es. score per fold del modello A).
        second_values: Seconda misurazione appaiata (modello B sugli stessi fold).

    Returns:
        d_z; NaN se le differenze sono costanti.
    """
    first = np.asarray(pd.Series(first_values).dropna(), dtype=float)
    second = np.asarray(pd.Series(second_values).dropna(), dtype=float)
    if first.size != second.size:
        raise InvalidInputError("I due vettori appaiati devono avere la stessa lunghezza.")
    if first.size < 2:
        raise InvalidInputError("Servono almeno due coppie.")

    differences = first - second
    standard_deviation = float(differences.std(ddof=1))
    if standard_deviation == 0 or not np.isfinite(standard_deviation):
        return float("nan")
    return float(differences.mean() / standard_deviation)


def minimum_detectable_effect(
    n_per_group: int,
    alpha: float = 0.05,
    power: float = ADEQUATE_POWER,
    design: str = "two_groups",
) -> float:
    """
    Effetto standardizzato piu` piccolo che quel campione puo` rilevare.

    Due gruppi indipendenti: d = (z_{alpha/2} + z_beta) * sqrt(2/n).
    Disegno appaiato: d_z = (z_{alpha/2} + z_beta) / sqrt(n). Da guardare PRIMA
    di raccogliere i dati: se l'MDE e` piu` grande dell'effetto atteso, lo
    studio nasce sottodimensionato.

    Args:
        n_per_group: Numerosita` per gruppo, o numero di coppie se design='paired'.
        alpha: Probabilita` di errore di I tipo.
        power: Potenza desiderata.
        design: 'two_groups' o 'paired'.

    Returns:
        Effetto minimo rilevabile (d di Cohen, o d_z se appaiato).
    """
    design_normalized = _validate_design(design)
    if n_per_group < 2:
        raise InvalidInputError("n_per_group deve essere almeno 2.")
    if alpha <= 0 or alpha >= 1:
        raise InvalidInputError("alpha deve essere compreso tra 0 e 1.")
    if power <= 0 or power >= 1:
        raise InvalidInputError("power deve essere compreso tra 0 e 1.")

    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2))
    z_beta = float(stats.norm.ppf(power))
    if design_normalized == "paired":
        return float((z_alpha + z_beta) / math.sqrt(n_per_group))
    return float((z_alpha + z_beta) * math.sqrt(2.0 / n_per_group))


def practical_significance_report(
    p_value: float,
    effect_size: float,
    n_per_group: int | None = None,
    alpha: float = 0.05,
    minimum_relevant_effect: float = DEFAULT_MINIMUM_RELEVANT_EFFECT,
    design: str = "two_groups",
) -> SignificanceVerdict:
    """
    Incrocia significativita` statistica, rilevanza pratica e potenza.

    I quattro esiti: effetto reale e rilevante; significativo ma trascurabile
    (tipico con n enorme); non significativo con potenza adeguata (evidenza
    debole di assenza); non significativo con potenza insufficiente (non si
    conclude nulla).

    Args:
        p_value: P-value del test.
        effect_size: Effetto standardizzato osservato.
        n_per_group: Numerosita` per gruppo, per stimare la potenza.
        alpha: Soglia di significativita`.
        minimum_relevant_effect: |effetto| minimo che conta nel dominio.
        design: 'two_groups' (effect_size = d) o 'paired' (effect_size = d_z).

    Returns:
        SignificanceVerdict con codice ed interpretazione.
    """
    if not 0.0 <= p_value <= 1.0:
        raise InvalidInputError("p_value deve essere compreso tra 0 e 1.")
    if alpha <= 0 or alpha >= 1:
        raise InvalidInputError("alpha deve essere compreso tra 0 e 1.")
    if minimum_relevant_effect < 0:
        raise InvalidInputError("minimum_relevant_effect non puo` essere negativo.")
    design_normalized = _validate_design(design)

    significant = p_value <= alpha
    relevant = abs(effect_size) >= minimum_relevant_effect
    power_function = (
        achieved_power_paired if design_normalized == "paired" else achieved_power_two_means
    )
    power = (
        power_function(n_per_group, effect_size, alpha=alpha)
        if n_per_group is not None
        else float("nan")
    )

    if significant and relevant:
        verdict = "significativo_e_rilevante"
        message = (
            f"effetto {effect_size:.3f} oltre la soglia di rilevanza "
            f"{minimum_relevant_effect}: conclusione difendibile"
        )
    elif significant and not relevant:
        verdict = "significativo_ma_irrilevante"
        message = (
            f"p={p_value:.4f} ma effetto {effect_size:.3f} sotto la soglia "
            f"{minimum_relevant_effect}: con n grande anche differenze inutili "
            "diventano significative"
        )
    elif np.isfinite(power) and power < ADEQUATE_POWER:
        verdict = "non_significativo_potenza_insufficiente"
        message = (
            f"p={p_value:.4f} con potenza stimata {power:.2f} < {ADEQUATE_POWER}: "
            "il test non era in grado di rilevare l'effetto, non si conclude nulla"
        )
    else:
        verdict = "non_significativo"
        message = (
            f"p={p_value:.4f} con potenza adeguata: i dati non sono incoerenti con H0, "
            "il che non dimostra H0"
        )

    return SignificanceVerdict(
        p_value=p_value,
        effect_size=effect_size,
        alpha=alpha,
        n=n_per_group,
        statistically_significant=significant,
        practically_relevant=relevant,
        achieved_power=power,
        verdict=verdict,
        message=message,
    )


def analysis_checklist() -> pd.DataFrame:
    """
    Checklist di review di un'analisi statistica, in forma tabellare.

    Sei aree, dalla piu` a monte (disegno) alla piu` a valle (robustezza):
    servono a controllare un notebook prima di consegnarlo.

    Returns:
        DataFrame con area, question e why.
    """
    items: list[dict[str, Any]] = [
        {
            "area": "disegno",
            "question": "Esperimento randomizzato o dati osservativi? Esiste un vero meccanismo di caso?",
            "why": "senza randomizzazione o campione casuale il p-value non ha basi",
        },
        {
            "area": "assunzioni",
            "question": "Normalita`, varianza costante, indipendenza e numerosita` sono verificate?",
            "why": "un test applicato fuori dalle sue assunzioni restituisce un numero, non evidenza",
        },
        {
            "area": "scelta_test",
            "question": "Il test combacia con tipo di dato, numero di gruppi e disegno appaiato?",
            "why": "usare il test sbagliato distorce alpha e potenza",
        },
        {
            "area": "errore_standard",
            "question": "La SE e` quella giusta per media/proporzione/differenza?",
            "why": "SE sbagliata implica intervallo e p sbagliati anche con il test giusto",
        },
        {
            "area": "interpretazione",
            "question": "Effect size riportato accanto al p? Quanti test sono stati provati?",
            "why": "significativita` non e` importanza e il data snooping fabbrica falsi positivi",
        },
        {
            "area": "robustezza",
            "question": "Outlier trattati con criterio? Il risultato tiene su dati freschi?",
            "why": "un risultato pescato nei dati va replicato prima di essere creduto",
        },
    ]
    return pd.DataFrame(items)
