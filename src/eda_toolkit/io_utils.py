"""Funzioni I/O per caricamento dataset multipli."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .exceptions import InvalidInputError


def detect_file_encoding(file_path: str | Path, fallback_encoding: str = "utf-8") -> str:
    """
    Rileva encoding di un file con chardet (se disponibile).

    Args:
        file_path: Path file da leggere.
        fallback_encoding: Encoding usato se detection non disponibile.

    Returns:
        Nome encoding rilevato o fallback.
    """
    file_path_obj = Path(file_path)
    if not file_path_obj.exists():
        raise InvalidInputError(f"File non trovato: {file_path_obj}")

    try:
        import chardet  # type: ignore
    except ImportError:
        return fallback_encoding

    with file_path_obj.open("rb") as file_buffer:
        result = chardet.detect(file_buffer.read())
    return result.get("encoding") or fallback_encoding


def load_csv_folder(
    folder_path: str | Path,
    excluded_prefixes: tuple[str, ...] = ("._",),
    fallback_encoding: str = "utf-8",
) -> dict[str, pd.DataFrame]:
    """
    Carica tutti i CSV presenti in una directory in un dizionario.

    Args:
        folder_path: Directory con file csv.
        excluded_prefixes: Prefissi file da escludere.
        fallback_encoding: Encoding fallback.

    Returns:
        Dizionario {nome_file: dataframe}.
    """
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        raise InvalidInputError(f"Directory non valida: {folder}")

    datasets: dict[str, pd.DataFrame] = {}
    for csv_path in sorted(folder.glob("*.csv")):
        if csv_path.name.startswith(excluded_prefixes):
            continue

        encoding_name = detect_file_encoding(csv_path, fallback_encoding=fallback_encoding)
        dataframe = pd.read_csv(csv_path, encoding=encoding_name)
        datasets[csv_path.stem] = dataframe

    return datasets
