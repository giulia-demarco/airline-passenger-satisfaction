"""Utility di plotting standardizzati per EDA."""

from __future__ import annotations

from collections.abc import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .exceptions import InvalidInputError
from .normality import qq_plot_points
from .regression import RegressionResult, fit_linear_regression, predict_with_interval
from .timeseries import autocorrelation


def set_plot_theme() -> None:
    """
    Applica tema grafico coerente per tutte le visualizzazioni.

    Returns:
        None.
    """
    sns.set_theme(style="whitegrid", palette="colorblind")
    plt.rcParams["figure.figsize"] = (12, 6)
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["legend.fontsize"] = 10


def plot_box_and_histogram(
    dataframe: pd.DataFrame, column_name: str, bins: int = 30
) -> tuple[plt.Figure, np.ndarray]:
    """
    Crea figura con boxplot e istogramma+kde per una variabile.

    Args:
        dataframe: DataFrame sorgente.
        column_name: Colonna numerica target.
        bins: Numero classi per istogramma.

    Returns:
        Tuple (figure, axes).
    """
    if column_name not in dataframe.columns:
        raise InvalidInputError(f"Colonna non trovata: {column_name}")

    set_plot_theme()
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.boxplot(data=dataframe, x=column_name, ax=axes[0])
    axes[0].set_title(f"{column_name} - boxplot")
    axes[0].set_xlabel(column_name)

    sns.histplot(data=dataframe, x=column_name, bins=bins, kde=True, ax=axes[1])
    axes[1].set_title(f"{column_name} - histogram")
    axes[1].set_xlabel(column_name)
    axes[1].set_ylabel("frequenza")

    figure.tight_layout()
    return figure, axes


def plot_categorical_count_grid(
    dataframe: pd.DataFrame,
    columns: Iterable[str],
    ncols: int = 2,
    figsize_scale: tuple[float, float] = (6.5, 4.5),
) -> tuple[plt.Figure, np.ndarray]:
    """
    Crea griglia countplot per variabili categoriali.

    Args:
        dataframe: DataFrame sorgente.
        columns: Colonne categoriali da plottare.
        ncols: Numero colonne griglia.
        figsize_scale: Fattori scala figura (width, height).

    Returns:
        Tuple (figure, axes).
    """
    columns_list = list(columns)
    if not columns_list:
        raise InvalidInputError("Specificare almeno una colonna da plottare.")
    if ncols <= 0:
        raise InvalidInputError("ncols deve essere > 0.")

    for column_name in columns_list:
        if column_name not in dataframe.columns:
            raise InvalidInputError(f"Colonna non trovata: {column_name}")

    set_plot_theme()
    nrows = int(np.ceil(len(columns_list) / ncols))
    figure, axes = plt.subplots(
        nrows, ncols, figsize=(figsize_scale[0] * ncols, figsize_scale[1] * nrows)
    )
    axes_array = np.atleast_1d(axes).reshape(nrows, ncols)
    flat_axes = axes_array.flat

    for column_name, axis in zip(columns_list, flat_axes, strict=False):
        sns.countplot(data=dataframe, x=column_name, ax=axis)
        axis.set_title(f"countplot: {column_name}")
        axis.tick_params(axis="x", rotation=30)

    for axis in flat_axes:
        if not axis.has_data():
            axis.axis("off")

    figure.tight_layout()
    return figure, axes_array


def plot_correlation_heatmap(
    dataframe: pd.DataFrame,
    columns: list[str] | None = None,
    method: str = "pearson",
    mask_upper_triangle: bool = True,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Crea heatmap correlazione con opzione maschera triangolare.

    Args:
        dataframe: DataFrame con colonne numeriche.
        columns: Sottoinsieme colonne; se None usa tutte le numeriche.
        method: Metodo correlazione (pearson, spearman, kendall).
        mask_upper_triangle: Se True nasconde triangolo superiore.

    Returns:
        Tuple (figure, axis).
    """
    numeric_df = dataframe.select_dtypes(include="number")
    if columns is not None:
        missing_columns = [
            column_name for column_name in columns if column_name not in dataframe.columns
        ]
        if missing_columns:
            raise InvalidInputError(f"Colonne non trovate: {missing_columns}")
        numeric_df = dataframe[columns].select_dtypes(include="number")

    if numeric_df.shape[1] < 2:
        raise InvalidInputError("Servono almeno due colonne numeriche per la correlazione.")

    corr_matrix = numeric_df.corr(method=method)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool)) if mask_upper_triangle else None

    set_plot_theme()
    figure, axis = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cmap="vlag",
        mask=mask,
        ax=axis,
    )
    axis.set_title(f"correlation heatmap ({method})")
    figure.tight_layout()
    return figure, axis


def plot_qq(series: pd.Series, title: str | None = None) -> tuple[plt.Figure, plt.Axes]:
    """
    Crea un QQ-plot normale con retta di riferimento media/SD.

    I punti che si allontanano dalla retta alle estremita` indicano code piu`
    pesanti (o piu` leggere) della normale: e` la lettura che l'istogramma non
    da`.

    Args:
        series: Serie numerica.
        title: Titolo alternativo del grafico.

    Returns:
        Tuple (figure, axis).
    """
    points = qq_plot_points(series)
    clean_series = series.dropna()
    mean_value = float(clean_series.mean())
    std_value = float(clean_series.std(ddof=1))

    set_plot_theme()
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(points["theoretical_quantile"], points["sample_quantile"], s=18, alpha=0.75)
    axis.plot(
        points["theoretical_quantile"],
        mean_value + std_value * points["theoretical_quantile"],
        color="crimson",
        linewidth=1.5,
        label="riferimento normale",
    )
    axis.set_title(title or f"QQ-plot normale: {series.name or 'serie'}")
    axis.set_xlabel("quantili teorici (z)")
    axis.set_ylabel("quantili osservati")
    axis.legend()
    figure.tight_layout()
    return figure, axis


def plot_scatter_with_fit(
    dataframe: pd.DataFrame,
    x_column: str,
    y_column: str,
    confidence: float = 0.95,
    n_grid_points: int = 100,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Scatter con retta OLS, banda per la media e banda di predizione.

    Le due bande rispondono a domande diverse: quella interna copre la MEDIA
    della risposta a quel valore di x, quella esterna copre una SINGOLA
    osservazione futura.

    Args:
        dataframe: DataFrame sorgente.
        x_column: Esplicativa.
        y_column: Variabile dipendente.
        confidence: Livello di confidenza delle bande.
        n_grid_points: Punti della griglia su cui disegnare le bande.

    Returns:
        Tuple (figure, axis).
    """
    for column_name in (x_column, y_column):
        if column_name not in dataframe.columns:
            raise InvalidInputError(f"Colonna non trovata: {column_name}")
    if n_grid_points < 10:
        raise InvalidInputError("n_grid_points deve essere almeno 10.")

    result = fit_linear_regression(dataframe, target=y_column, features=[x_column])
    minimum, maximum = result.feature_ranges[x_column]
    grid = pd.DataFrame({x_column: np.linspace(minimum, maximum, n_grid_points)})
    mean_band = predict_with_interval(result, grid, confidence=confidence, kind="mean")
    prediction_band = predict_with_interval(result, grid, confidence=confidence, kind="prediction")

    set_plot_theme()
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.scatter(dataframe[x_column], dataframe[y_column], s=20, alpha=0.6, label="osservazioni")
    axis.plot(grid[x_column], mean_band["predicted"], color="crimson", label="retta OLS")
    axis.fill_between(
        grid[x_column],
        mean_band["lower"],
        mean_band["upper"],
        color="crimson",
        alpha=0.25,
        label=f"CI media {confidence:.0%}",
    )
    axis.fill_between(
        grid[x_column],
        prediction_band["lower"],
        prediction_band["upper"],
        color="steelblue",
        alpha=0.12,
        label=f"intervallo di predizione {confidence:.0%}",
    )
    axis.set_title(
        f"{y_column} ~ {x_column} (R2={result.r_squared:.3f}, "
        f"beta={result.coefficients[x_column]:.3f})"
    )
    axis.set_xlabel(x_column)
    axis.set_ylabel(y_column)
    axis.legend()
    figure.tight_layout()
    return figure, axis


def plot_residual_diagnostics(result: RegressionResult) -> tuple[plt.Figure, np.ndarray]:
    """
    Crea i quattro grafici standard di diagnostica dei residui.

    Residui vs predetti (pattern = modello mal specificato), QQ-plot dei residui
    (normalita`), istogramma e scale-location (ventaglio = eteroschedasticita`).

    Args:
        result: Risultato di fit_linear_regression.

    Returns:
        Tuple (figure, matrice di axes 2x2).
    """
    residuals = np.asarray(result.residuals, dtype=float)
    fitted = np.asarray(result.fitted_values, dtype=float)
    standardized = residuals / result.residual_standard_error

    set_plot_theme()
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))

    axes[0, 0].scatter(fitted, residuals, s=18, alpha=0.7)
    axes[0, 0].axhline(0.0, color="crimson", linewidth=1.2)
    axes[0, 0].set_title("residui vs predetti")
    axes[0, 0].set_xlabel("valori predetti")
    axes[0, 0].set_ylabel("residui")

    residual_points = qq_plot_points(pd.Series(standardized))
    axes[0, 1].scatter(
        residual_points["theoretical_quantile"], residual_points["sample_quantile"], s=18, alpha=0.7
    )
    axes[0, 1].plot(
        residual_points["theoretical_quantile"],
        residual_points["theoretical_quantile"],
        color="crimson",
        linewidth=1.2,
    )
    axes[0, 1].set_title("QQ-plot residui standardizzati")
    axes[0, 1].set_xlabel("quantili teorici (z)")
    axes[0, 1].set_ylabel("quantili osservati")

    sns.histplot(standardized, bins=30, kde=True, ax=axes[1, 0])
    axes[1, 0].set_title("distribuzione residui standardizzati")
    axes[1, 0].set_xlabel("residuo standardizzato")

    axes[1, 1].scatter(fitted, np.sqrt(np.abs(standardized)), s=18, alpha=0.7)
    axes[1, 1].set_title("scale-location (ventaglio = eteroschedasticita`)")
    axes[1, 1].set_xlabel("valori predetti")
    axes[1, 1].set_ylabel("sqrt(|residuo standardizzato|)")

    figure.suptitle(
        f"diagnostica residui: {result.target} (n={result.n}, R2={result.r_squared:.3f})"
    )
    figure.tight_layout()
    return figure, axes


def plot_autocorrelation(series: pd.Series, max_lag: int = 20) -> tuple[plt.Figure, plt.Axes]:
    """
    Crea il correlogramma con la banda di non significativita`.

    Args:
        series: Serie temporale ordinata nel tempo.
        max_lag: Numero massimo di lag da mostrare.

    Returns:
        Tuple (figure, axis).
    """
    report = autocorrelation(series, max_lag=max_lag)
    bound = float(report["confidence_bound"].iloc[0])

    set_plot_theme()
    figure, axis = plt.subplots(figsize=(11, 5))
    axis.bar(report["lag"], report["acf"], width=0.35, color="steelblue")
    axis.axhline(0.0, color="black", linewidth=1.0)
    axis.axhline(bound, color="crimson", linestyle="--", linewidth=1.0, label="banda 95%")
    axis.axhline(-bound, color="crimson", linestyle="--", linewidth=1.0)
    axis.set_title(f"autocorrelazione: {series.name or 'serie'}")
    axis.set_xlabel("lag")
    axis.set_ylabel("acf")
    axis.legend()
    figure.tight_layout()
    return figure, axis
