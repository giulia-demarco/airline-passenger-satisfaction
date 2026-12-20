"""Eccezioni custom per la libreria EDA."""


class EdaToolkitError(Exception):
    """Eccezione base per errori della libreria EDA toolkit."""


class InvalidInputError(EdaToolkitError):
    """Eccezione sollevata quando un input non rispetta i vincoli richiesti."""
