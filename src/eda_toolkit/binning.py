"""Utility per binning di variabili numeriche."""

from __future__ import annotations

import pandas as pd

from .exceptions import InvalidInputError


def add_binned_column(
    dataframe: pd.DataFrame,
    source_column: str,
    target_column: str,
    bins: list[float],
    labels: list[str] | None = None,
    include_lowest: bool = True,
) -> pd.DataFrame:
    """
    Crea una nuova colonna categoriale con pd.cut.

    Args:
        dataframe: DataFrame sorgente.
        source_column: Colonna numerica da suddividere in classi.
        target_column: Nome della nuova colonna.
        bins: Lista bordi classi.
        labels: Etichette classi opzionali.
        include_lowest: Include il limite inferiore nel primo intervallo.

    Returns:
        Copia del DataFrame con colonna target aggiunta.
    """
    if source_column not in dataframe.columns:
        raise InvalidInputError(f"Colonna non trovata: {source_column}")
    if len(bins) < 2:
        raise InvalidInputError("La lista bins deve contenere almeno due bordi.")

    output_dataframe = dataframe.copy()
    output_dataframe[target_column] = pd.cut(
        x=output_dataframe[source_column],
        bins=bins,
        labels=labels,
        include_lowest=include_lowest,
    )
    return output_dataframe
