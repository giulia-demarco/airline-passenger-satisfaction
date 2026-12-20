"""Test d'ipotesi con scelta guidata del test e effect size obbligatorio.

Tre principi, presi dai manuali:
1. il test si scegle DAL DATO e dal disegno, non dall'abitudine (test-picker);
2. un p-value senza effect size non dice se la differenza conta (FPP cap. 29);
3. le assunzioni si verificano prima, non si sperano.
Riferimenti: Ross cap. 8, 10, 12; FPP parti VIII-IX.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .exceptions import InvalidInputError
from .stats_tests import adjust_p_values

# Oltre questa numerosita` la CLT rende il t-test robusto alla non-normalita`,
# purche` l'asimmetria non sia estrema.
CLT_MIN_N: int = 30
MAX_TOLERATED_SKEW: float = 1.0
SHAPIRO_MAX_N: int = 5000

# Soglie convenzionali di Cohen per |d|.
COHEN_D_THRESHOLDS: tuple[tuple[float, str], ...] = (
    (0.2, "trascurabile"),
    (0.5, "piccolo"),
    (0.8, "medio"),
)


@dataclass(frozen=True)
class TestResult:
    """
    Esito di un test d'ipotesi con la sua dimensione dell'effetto.

    Attributes:
        test_name: Nome del test effettivamente eseguito.
        statistic: Statistica test.
        p_value: P-value del test.
        alpha: Livello di significativita` usato.
        reject_null: True se p <= alpha.
        n: Numerosita` totale coinvolta.
        effect_size_name: Nome della misura di effetto.
        effect_size: Valore della misura di effetto.
        effect_size_label: Lettura qualitativa dell'effetto.
        assumptions: Esito dei check di assunzione, separati da ';'.
        interpretation: Sintesi in italiano di cosa si puo` concludere.
    """

    test_name: str
    statistic: float
    p_value: float
    alpha: float
    reject_null: bool
    n: int
    effect_size_name: str
    effect_size: float
    effect_size_label: str
    assumptions: str
    interpretation: str

    def __str__(self) -> str:
        return (
            f"TestResult({self.test_name}: statistic={self.statistic:.4f}, "
            f"p={self.p_value:.6f}, reject_null={self.reject_null}, "
            f"{self.effect_size_name}={self.effect_size:.4f} [{self.effect_size_label}])"
        )


def _clean(values: Sequence[float] | np.ndarray | pd.Series, caller: str) -> np.ndarray:
    """
    Converte in array float senza NaN, con controllo di numerosita`.

    Args:
        values: Dati numerici.
        caller: Nome funzione chiamante per i messaggi d'errore.

    Returns:
        Array numpy dei valori validi.
    """
    array = np.asarray(pd.Series(values).dropna(), dtype=float)
    if array.size < 3:
        raise InvalidInputError(f"{caller}: servono almeno tre osservazioni valide per gruppo.")
    return array


def label_effect_size(value: float, thresholds: tuple[tuple[float, str], ...]) -> str:
    """
    Traduce una misura di effetto in etichetta qualitativa.

    Args:
        value: Valore (anche negativo) della misura.
        thresholds: Coppie (soglia, etichetta) in ordine crescente.

    Returns:
        Etichetta qualitativa; 'grande' oltre l'ultima soglia.
    """
    magnitude = abs(value)
    if not np.isfinite(magnitude):
        return "indefinito"
    for threshold, label in thresholds:
        if magnitude < threshold:
            return label
    return "grande"


def cohens_d(
    first_values: Sequence[float] | np.ndarray | pd.Series,
    second_values: Sequence[float] | np.ndarray | pd.Series,
) -> float:
    """
    Differenza tra medie in unita` di SD pooled (d di Cohen).

    Args:
        first_values: Dati del primo gruppo.
        second_values: Dati del secondo gruppo.

    Returns:
        Valore di d; segno positivo se il primo gruppo ha media maggiore.
    """
    first = _clean(first_values, "cohens_d")
    second = _clean(second_values, "cohens_d")
    n1, n2 = first.size, second.size
    pooled_variance = ((n1 - 1) * first.var(ddof=1) + (n2 - 1) * second.var(ddof=1)) / (n1 + n2 - 2)
    if pooled_variance <= 0:
        return float("nan")
    return float((first.mean() - second.mean()) / np.sqrt(pooled_variance))


def rank_biserial_correlation(
    first_values: Sequence[float] | np.ndarray | pd.Series,
    second_values: Sequence[float] | np.ndarray | pd.Series,
) -> float:
    """
    Effect size non parametrico associato a Mann-Whitney: r = 2U/(n1*n2) - 1.

    Args:
        first_values: Dati del primo gruppo.
        second_values: Dati del secondo gruppo.

    Returns:
        Correlazione rank-biserial in [-1, 1].
    """
    first = _clean(first_values, "rank_biserial_correlation")
    second = _clean(second_values, "rank_biserial_correlation")
    u_statistic = float(stats.mannwhitneyu(first, second, alternative="two-sided").statistic)
    return float(2.0 * u_statistic / (first.size * second.size) - 1.0)


def eta_squared(groups: Sequence[np.ndarray]) -> float:
    """
    Quota di varianza spiegata dal fattore (SS_between / SS_total).

    Args:
        groups: Lista di array, uno per gruppo.

    Returns:
        Eta quadro in [0, 1].
    """
    all_values = np.concatenate(groups)
    grand_mean = all_values.mean()
    ss_between = float(sum(group.size * (group.mean() - grand_mean) ** 2 for group in groups))
    ss_total = float(((all_values - grand_mean) ** 2).sum())
    return ss_between / ss_total if ss_total > 0 else float("nan")


def epsilon_squared(groups: Sequence[np.ndarray], kruskal_statistic: float) -> float:
    """
    Effect size per Kruskal-Wallis: (H - k + 1) / (n - k).

    Args:
        groups: Lista di array, uno per gruppo.
        kruskal_statistic: Statistica H del test.

    Returns:
        Epsilon quadro (puo` essere leggermente negativo, si tronca a 0).
    """
    n_total = sum(group.size for group in groups)
    k = len(groups)
    if n_total <= k:
        return float("nan")
    return max(0.0, float((kruskal_statistic - k + 1) / (n_total - k)))


def cramers_v(contingency_table: pd.DataFrame | np.ndarray) -> float:
    """
    Effect size per il chi-quadro su tabella di contingenza.

    V = sqrt(chi2 / (n * min(r-1, c-1))): normalizza il chi-quadro, che da solo
    cresce con n e non dice nulla sulla forza dell'associazione.

    Args:
        contingency_table: Tabella di frequenze osservate.

    Returns:
        V di Cramer in [0, 1].
    """
    table = np.asarray(contingency_table, dtype=float)
    if table.ndim != 2 or min(table.shape) < 2:
        raise InvalidInputError("Serve una tabella di contingenza almeno 2x2.")

    chi2_statistic = float(stats.chi2_contingency(table, correction=False)[0])
    n_total = table.sum()
    minimum_dimension = min(table.shape) - 1
    if n_total <= 0 or minimum_dimension <= 0:
        return float("nan")
    return float(np.sqrt(chi2_statistic / (n_total * minimum_dimension)))


def _looks_normal(array: np.ndarray, alpha: float = 0.05) -> bool:
    """
    Verifica se la normalita` e` sostenibile per un test parametrico.

    Accetta la normalita` se Shapiro-Wilk non la rifiuta, oppure se il campione
    e` abbastanza grande (CLT) e l'asimmetria non e` estrema: con n grande
    Shapiro rifiuta anche scostamenti irrilevanti.

    Args:
        array: Dati del gruppo.
        alpha: Livello del test di normalita`.

    Returns:
        True se il t-test/ANOVA e` difendibile.
    """
    if array.size < 3 or np.unique(array).size < 3:
        return False
    if array.size <= SHAPIRO_MAX_N:
        p_value = float(stats.shapiro(array).pvalue)
        if p_value > alpha:
            return True
    return bool(
        array.size >= CLT_MIN_N and abs(float(pd.Series(array).skew())) < MAX_TOLERATED_SKEW
    )


def suggest_test(
    n_groups: int,
    data_type: str = "quantitative",
    paired: bool = False,
    normal: bool = True,
    equal_variance: bool = True,
) -> str:
    """
    Traduce l'albero decisionale del test-picker in una raccomandazione.

    Args:
        n_groups: Numero di gruppi da confrontare (1, 2 o piu`).
        data_type: 'quantitative' o 'categorical'.
        paired: True se le osservazioni sono appaiate (stessi soggetti).
        normal: True se la normalita` e` sostenibile.
        equal_variance: True se le varianze sono comparabili.

    Returns:
        Nome del test consigliato.
    """
    data_type_normalized = data_type.strip().lower()
    if data_type_normalized not in {"quantitative", "categorical"}:
        raise InvalidInputError("data_type deve essere 'quantitative' o 'categorical'.")
    if n_groups < 1:
        raise InvalidInputError("n_groups deve essere almeno 1.")

    if data_type_normalized == "categorical":
        return "chi-quadro di indipendenza" if n_groups >= 2 else "test binomiale esatto"

    if n_groups == 1:
        return "t-test a un campione" if normal else "wilcoxon signed-rank"
    if n_groups == 2:
        if paired:
            return "paired t-test" if normal else "wilcoxon signed-rank"
        if not normal:
            return "mann-whitney"
        return "t-test pooled" if equal_variance else "welch t-test"
    if not normal:
        return "kruskal-wallis"
    return "anova one-way" if equal_variance else "welch anova"


def one_sample_location_test(
    values: Sequence[float] | np.ndarray | pd.Series,
    null_value: float,
    alpha: float = 0.05,
    force_test: str | None = None,
) -> TestResult:
    """
    Verifica se il centro di un campione differisce da un valore atteso.

    Sceglie t-test (normalita` sostenibile) o Wilcoxon signed-rank (altrimenti).

    Args:
        values: Dati del campione.
        null_value: Valore di H0 (mu0 o mediana attesa).
        alpha: Livello di significativita`.
        force_test: 't' o 'wilcoxon' per imporre il test.

    Returns:
        TestResult con p-value, effect size e interpretazione.
    """
    if alpha <= 0 or alpha >= 1:
        raise InvalidInputError("alpha deve essere compreso tra 0 e 1.")

    array = _clean(values, "one_sample_location_test")
    normal_ok = _looks_normal(array)
    chosen = force_test.strip().lower() if force_test else ("t" if normal_ok else "wilcoxon")
    if chosen not in {"t", "wilcoxon"}:
        raise InvalidInputError("force_test deve essere 't' o 'wilcoxon'.")

    if chosen == "t":
        result = stats.ttest_1samp(array, popmean=null_value)
        test_name = f"t-test a un campione (df={array.size - 1})"
        effect_size_name = "cohen_d"
        standard_deviation = float(array.std(ddof=1))
        effect_size = (
            float((array.mean() - null_value) / standard_deviation)
            if standard_deviation > 0
            else float("nan")
        )
    else:
        differences = array - null_value
        result = stats.wilcoxon(differences)
        test_name = "wilcoxon signed-rank"
        effect_size_name = "matched_pairs_rank_biserial"
        n_nonzero = int((differences != 0).sum())
        max_statistic = n_nonzero * (n_nonzero + 1) / 2
        effect_size = (
            float(2.0 * float(result.statistic) / max_statistic - 1.0)
            if max_statistic > 0
            else float("nan")
        )

    p_value = float(result.pvalue)
    reject_null = p_value <= alpha
    assumptions = f"normalita`={'ok' if normal_ok else 'rifiutata'}"
    label = label_effect_size(effect_size, COHEN_D_THRESHOLDS)
    interpretation = (
        f"differenza da {null_value} {'significativa' if reject_null else 'non significativa'} "
        f"(p={p_value:.4f}); effetto {label}"
    )

    return TestResult(
        test_name=test_name,
        statistic=float(result.statistic),
        p_value=p_value,
        alpha=alpha,
        reject_null=reject_null,
        n=array.size,
        effect_size_name=effect_size_name,
        effect_size=effect_size,
        effect_size_label=label,
        assumptions=assumptions,
        interpretation=interpretation,
    )


def compare_two_groups(
    first_values: Sequence[float] | np.ndarray | pd.Series,
    second_values: Sequence[float] | np.ndarray | pd.Series,
    paired: bool = False,
    alpha: float = 0.05,
    force_test: str | None = None,
) -> TestResult:
    """
    Confronta due gruppi scegliendo il test in base ad assunzioni e disegno.

    Normalita` (Shapiro/CLT) e omogeneita` delle varianze (Levene) decidono tra
    t pooled, Welch, Mann-Whitney, paired t e Wilcoxon. Il default per dati
    indipendenti e normali e` Welch, piu` prudente del pooled.

    Args:
        first_values: Dati del primo gruppo.
        second_values: Dati del secondo gruppo.
        paired: True se i due campioni sono appaiati.
        alpha: Livello di significativita`.
        force_test: Nome del test da imporre (vedi suggest_test).

    Returns:
        TestResult con test scelto, p-value, effect size e interpretazione.
    """
    if alpha <= 0 or alpha >= 1:
        raise InvalidInputError("alpha deve essere compreso tra 0 e 1.")

    first = _clean(first_values, "compare_two_groups")
    second = _clean(second_values, "compare_two_groups")
    if paired and first.size != second.size:
        raise InvalidInputError("Dati appaiati: i due gruppi devono avere la stessa lunghezza.")

    if paired:
        normal_ok = _looks_normal(first - second)
        equal_variance = True
        levene_p_value = float("nan")
    else:
        normal_ok = _looks_normal(first) and _looks_normal(second)
        levene_p_value = float(stats.levene(first, second, center="median").pvalue)
        equal_variance = levene_p_value > alpha

    chosen = (
        force_test.strip().lower()
        if force_test
        else suggest_test(
            n_groups=2, paired=paired, normal=normal_ok, equal_variance=equal_variance
        )
    )

    if chosen == "paired t-test":
        result = stats.ttest_rel(first, second)
        differences = first - second
        standard_deviation = float(differences.std(ddof=1))
        effect_size_name = "cohen_d_paired"
        effect_size = (
            float(differences.mean() / standard_deviation)
            if standard_deviation > 0
            else float("nan")
        )
    elif chosen == "wilcoxon signed-rank":
        result = stats.wilcoxon(first, second)
        effect_size_name = "matched_pairs_rank_biserial"
        differences = first - second
        n_nonzero = int((differences != 0).sum())
        max_statistic = n_nonzero * (n_nonzero + 1) / 2
        effect_size = (
            float(2.0 * float(result.statistic) / max_statistic - 1.0)
            if max_statistic > 0
            else float("nan")
        )
    elif chosen == "mann-whitney":
        result = stats.mannwhitneyu(first, second, alternative="two-sided")
        effect_size_name = "rank_biserial"
        effect_size = float(2.0 * float(result.statistic) / (first.size * second.size) - 1.0)
    elif chosen in {"t-test pooled", "welch t-test"}:
        result = stats.ttest_ind(first, second, equal_var=(chosen == "t-test pooled"))
        effect_size_name = "cohen_d"
        effect_size = cohens_d(first, second)
    else:
        raise InvalidInputError(f"Test non supportato per due gruppi: {chosen}")

    p_value = float(result.pvalue)
    reject_null = p_value <= alpha
    label = label_effect_size(effect_size, COHEN_D_THRESHOLDS)
    assumptions = (
        f"normalita`={'ok' if normal_ok else 'rifiutata'};"
        f"levene_p={levene_p_value:.4f};varianze_uguali={equal_variance}"
    )
    interpretation = (
        f"differenza {'significativa' if reject_null else 'non significativa'} "
        f"(p={p_value:.4f}); effetto {label} ({effect_size_name}={effect_size:.3f})"
    )

    return TestResult(
        test_name=chosen,
        statistic=float(result.statistic),
        p_value=p_value,
        alpha=alpha,
        reject_null=reject_null,
        n=first.size + second.size,
        effect_size_name=effect_size_name,
        effect_size=effect_size,
        effect_size_label=label,
        assumptions=assumptions,
        interpretation=interpretation,
    )


def _as_group_arrays(
    groups: Mapping[str, Sequence[float]] | Sequence[Sequence[float]], caller: str
) -> dict[str, np.ndarray]:
    """
    Normalizza gruppi passati come dizionario o come lista di sequenze.

    Args:
        groups: Gruppi da confrontare.
        caller: Nome funzione chiamante per i messaggi d'errore.

    Returns:
        Dizionario nome_gruppo -> array dei valori validi.
    """
    if isinstance(groups, Mapping):
        items = list(groups.items())
    else:
        items = [(f"gruppo_{index + 1}", values) for index, values in enumerate(groups)]

    if len(items) < 3:
        raise InvalidInputError(
            f"{caller}: servono almeno tre gruppi (per due usa compare_two_groups)."
        )

    return {str(name): _clean(values, caller) for name, values in items}


def compare_multiple_groups(
    groups: Mapping[str, Sequence[float]] | Sequence[Sequence[float]], alpha: float = 0.05
) -> TestResult:
    """
    Confronta tre o piu` gruppi con ANOVA one-way o Kruskal-Wallis.

    ANOVA richiede normalita` e varianze comparabili (Levene); altrimenti si usa
    Kruskal-Wallis sui ranghi. Un esito significativo dice "almeno due gruppi
    differiscono", non quali: per questo serve posthoc_pairwise.

    Args:
        groups: Dizionario nome -> valori, oppure lista di sequenze.
        alpha: Livello di significativita`.

    Returns:
        TestResult con il test scelto e l'effect size corrispondente.
    """
    if alpha <= 0 or alpha >= 1:
        raise InvalidInputError("alpha deve essere compreso tra 0 e 1.")

    group_map = _as_group_arrays(groups, "compare_multiple_groups")
    arrays = list(group_map.values())

    normal_ok = all(_looks_normal(array) for array in arrays)
    levene_p_value = float(stats.levene(*arrays, center="median").pvalue)
    equal_variance = levene_p_value > alpha

    chosen = suggest_test(n_groups=len(arrays), normal=normal_ok, equal_variance=equal_variance)
    if chosen == "anova one-way":
        result = stats.f_oneway(*arrays)
        effect_size_name = "eta_squared"
        effect_size = eta_squared(arrays)
    elif chosen == "welch anova":
        # scipy non espone la Welch ANOVA: Kruskal-Wallis e` il ripiego robusto
        # alla disuguaglianza delle varianze senza assumere normalita`.
        result = stats.kruskal(*arrays)
        chosen = "kruskal-wallis (varianze disomogenee)"
        effect_size_name = "epsilon_squared"
        effect_size = epsilon_squared(arrays, float(result.statistic))
    else:
        result = stats.kruskal(*arrays)
        effect_size_name = "epsilon_squared"
        effect_size = epsilon_squared(arrays, float(result.statistic))

    p_value = float(result.pvalue)
    reject_null = p_value <= alpha
    label = label_effect_size(
        effect_size, ((0.01, "trascurabile"), (0.06, "piccolo"), (0.14, "medio"))
    )
    interpretation = (
        f"{'almeno due gruppi differiscono' if reject_null else 'nessuna differenza rilevata'} "
        f"(p={p_value:.4f}); {effect_size_name}={effect_size:.3f} ({label})"
        + ("; usa posthoc_pairwise per capire quali" if reject_null else "")
    )

    return TestResult(
        test_name=chosen,
        statistic=float(result.statistic),
        p_value=p_value,
        alpha=alpha,
        reject_null=reject_null,
        n=int(sum(array.size for array in arrays)),
        effect_size_name=effect_size_name,
        effect_size=effect_size,
        effect_size_label=label,
        assumptions=(
            f"normalita`={'ok' if normal_ok else 'rifiutata'};"
            f"levene_p={levene_p_value:.4f};varianze_uguali={equal_variance}"
        ),
        interpretation=interpretation,
    )


def posthoc_pairwise(
    groups: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    alpha: float = 0.05,
    adjust_method: str = "holm",
) -> pd.DataFrame:
    """
    Confronti a coppie dopo un test globale significativo, con p corretti.

    Senza correzione, k gruppi generano k(k-1)/2 test e i falsi positivi
    crescono: la correzione multipla e` parte del metodo, non un extra.

    Args:
        groups: Dizionario nome -> valori, oppure lista di sequenze.
        alpha: Livello di significativita` sui p corretti.
        adjust_method: 'bonferroni', 'holm' o 'fdr_bh'.

    Returns:
        DataFrame con una riga per coppia, p raw/corretto, effect size e decisione.
    """
    group_map = _as_group_arrays(groups, "posthoc_pairwise")

    rows: list[dict[str, Any]] = []
    for (first_name, first_array), (second_name, second_array) in combinations(
        group_map.items(), 2
    ):
        result = compare_two_groups(first_array, second_array, alpha=alpha)
        rows.append(
            {
                "group_a": first_name,
                "group_b": second_name,
                "test_name": result.test_name,
                "statistic": result.statistic,
                "p_value": result.p_value,
                "effect_size_name": result.effect_size_name,
                "effect_size": result.effect_size,
                "effect_size_label": result.effect_size_label,
            }
        )

    report = pd.DataFrame(rows)
    report["p_value_adjusted"] = adjust_p_values(report["p_value"].to_numpy(), method=adjust_method)
    report["adjust_method"] = adjust_method
    report["reject_null"] = report["p_value_adjusted"] <= alpha
    return report.sort_values(by="p_value_adjusted").reset_index(drop=True)
