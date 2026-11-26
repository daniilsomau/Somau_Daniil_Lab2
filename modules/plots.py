import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from modules.config import TARGET


def plot_target_distribution(df: pd.DataFrame, target: str = TARGET) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.histplot(df[target], bins=50, kde=True, ax=axes[0])
    axes[0].set_title("Распределение аренды (rent_rub)")
    axes[0].set_xlabel("Аренда, руб./мес.")
    axes[0].set_ylabel("")

    sns.histplot(
        np.log1p(df[target]),
        bins=50,
        kde=True,
        ax=axes[1],
        color="#008761",
    )
    axes[1].set_title("Логарифм аренды log1p(rent_rub)")
    axes[1].set_xlabel("log1p(rent_rub)")
    axes[1].set_ylabel("")

    fig.supylabel("Число квартир")
    plt.tight_layout()
    plt.show()


def plot_price_per_sqm_drivers(
    df: pd.DataFrame,
    price_col: str = "price_per_sqm",
    era_bins: list[int] | None = None,
) -> None:
    if era_bins is None:
        era_bins = [1919, 1955, 1975, 1995, 2010, 2026]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    order_dist = (
        df.groupby("district", observed=False)[price_col]
        .median()
        .sort_values(ascending=False)
        .index
    )
    sns.boxplot(
        data=df,
        x=price_col,
        y="district",
        order=order_dist,
        showfliers=False,
        ax=axes[0],
    )
    axes[0].set_title("Цена за м² по районам")
    axes[0].set_xlabel("Цена за м², руб.")
    axes[0].set_ylabel("")

    order_ren = (
        df.groupby("renovation", observed=False)[price_col]
        .median()
        .sort_values(ascending=False)
        .index
    )
    sns.boxplot(
        data=df,
        x=price_col,
        y="renovation",
        order=order_ren,
        showfliers=False,
        ax=axes[1],
    )
    axes[1].set_title("Цена за м² по состоянию ремонта")
    axes[1].set_xlabel("Цена за м², руб.")
    axes[1].set_ylabel("")

    era = pd.cut(df["year_built"], bins=era_bins)
    sns.boxplot(
        x=era.astype(str),
        y=df[price_col],
        showfliers=False,
        ax=axes[2],
    )
    axes[2].set_title("U-кривая цены за м² по году постройки")
    axes[2].set_xlabel("Эпоха постройки")
    axes[2].set_ylabel("Цена за м², руб.")
    axes[2].tick_params(axis="x", rotation=25)

    plt.tight_layout()
    plt.show()


def plot_corr_heatmap(
    corr_mat: pd.DataFrame,
    title: str = "Корреляции (Спирмен): топ-14 признаков с таргетом",
    figsize: tuple[int, int] = (10, 8),
) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


def plot_correlations_bar(
    corr_df: pd.DataFrame, title: str = "Корреляция признаков с rent_rub"
) -> None:
    plot_df = corr_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    y_pos = np.arange(len(plot_df))
    h = 0.25
    ax.barh(y_pos - h, plot_df["pearson_rent"], height=h, label="Pearson")
    ax.barh(y_pos, plot_df["spearman_rent"], height=h, label="Spearman")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["feature"])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Коэффициент корреляции")
    ax.legend()
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()


def segment_report(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    return (
        df.groupby(group_col, observed=False)
        .agg(
            count=("abs_err", "size"),
            MAE=("abs_err", "mean"),
            RMSE=("sq_err", lambda s: float(np.sqrt(np.mean(s)))),
            MdAPE_pct=("pct_err", "median"),
            Bias=("res", "mean"),
        )
        .round(2)
    )


def plot_residuals(diag: pd.DataFrame, model_name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(diag["res"], bins=60, edgecolor="black", alpha=0.8)
    axes[0].axvline(0, color="red", linestyle="--", linewidth=1.2, label="0")
    axes[0].axvline(
        diag["res"].mean(),
        color="orange",
        linestyle="--",
        linewidth=1.2,
        label=f"Mean: {diag['res'].mean():.0f}",
    )
    axes[0].set_title(f"Гистограмма остатков ({model_name})")
    axes[0].set_xlabel("Остаток (y_val - y_pred), руб.")
    axes[0].set_ylabel("Количество объектов")
    axes[0].legend()

    axes[1].scatter(diag["y_pred"], diag["res"], alpha=0.35, s=14)
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1.2)
    axes[1].set_title(f"Остатки vs Прогноз ({model_name})")
    axes[1].set_xlabel("Предсказанная цена, руб.")
    axes[1].set_ylabel("Остаток, руб.")
    plt.tight_layout()
    plt.show()
