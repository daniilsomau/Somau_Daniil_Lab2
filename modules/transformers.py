from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.validation import check_is_fitted

from .config import (
    BIN_COLS,
    BINARY_YES_NO_MAP,
    DTYPES,
    FURNITURE_MAP,
    HOUSE_TYPE_MAP,
    ORDINAL_MAPS,
    PARKING_MAP,
    RENOVATION_MAP,
    ROOMS_MAP,
)


def quick_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["balcony"] = df["balcony"].astype("Int64")
    df["photos_count"] = df["photos_count"].astype("Int64")
    df["house_type"] = (
        df["house_type"]
        .astype("string")
        .str.strip()
        .str.lower()
        .replace(HOUSE_TYPE_MAP)
    )
    df["total_area"] = np.where(
        df["total_area"] <= 250, df["total_area"], df["total_area"] / 10
    )
    df["distance_to_center_km"] = np.where(
        df["distance_to_center_km"] <= 30,
        df["distance_to_center_km"],
        df["distance_to_center_km"] / 1000,
    )

    if "floor" in df.columns and "floors_total" in df.columns:
        valid = (
            df["floor"].notna() & df["floors_total"].notna() & (df["floors_total"] > 0)
        )
        swap_cond = (
            valid & (df["floor"] > df["floors_total"]) & (df["floors_total"] < 15)
        )

        floor_vals = df.loc[swap_cond, "floor"].copy()
        total_vals = df.loc[swap_cond, "floors_total"].copy()
        df.loc[swap_cond, "floor"] = total_vals
        df.loc[swap_cond, "floors_total"] = floor_vals

        still_bad = valid & (df["floor"] > df["floors_total"])
        df.loc[still_bad, "floor"] = df.loc[still_bad, "floors_total"]

    if "living_area" in df.columns and "total_area" in df.columns:
        df.loc[df["living_area"] > df["total_area"], "living_area"] = np.nan

    if "kitchen_area" in df.columns:
        zero_kitchen = df["kitchen_area"] == 0
        if "rooms" in df.columns:
            not_studio = (
                df["rooms"].astype("string").str.strip().str.lower() != "студия"
            )
            df.loc[zero_kitchen & not_studio, "kitchen_area"] = np.nan
        else:
            df.loc[zero_kitchen, "kitchen_area"] = np.nan

    return df


def make_quick_clean():
    return FunctionTransformer(quick_clean)


def load_raw_df(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="cp1251", sep="\t")


def load_rent_df(path: Path, dtypes: dict | None = DTYPES) -> pd.DataFrame:
    return pd.read_csv(
        path,
        encoding="cp1251",
        sep="\t",
        dtype=dtypes,
        parse_dates=["publication_date"],
        date_format="%m/%d/%Y",
    )


def encode_binary_series(
    s: pd.Series,
    mapping: dict[str, int] | None = None,
) -> pd.Series:
    active_map = BINARY_YES_NO_MAP if mapping is None else mapping
    mapped = s.astype("string").str.strip().str.lower().map(active_map)
    return pd.to_numeric(mapped, errors="coerce")


def build_correlation_matrix(
    df: pd.DataFrame,
    num_cols: list[str],
    bin_cols: list[str] | None = None,
    ordinal_maps: dict[str, dict[str, int]] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    active_ord_maps = ORDINAL_MAPS if ordinal_maps is None else ordinal_maps
    target_bin_cols = list(BIN_COLS if bin_cols is None else bin_cols)

    work = df.copy()
    ord_cols: list[str] = []

    for src_col, mapping in active_ord_maps.items():
        if src_col in work.columns:
            dst_col = "rooms_num" if src_col == "rooms" else f"{src_col}_ord"
            encoded = (
                work[src_col].astype("string").str.strip().str.lower().map(mapping)
            )
            work[dst_col] = pd.to_numeric(encoded, errors="coerce")
            ord_cols.append(dst_col)

    valid_bin_cols = list(
        dict.fromkeys([c for c in target_bin_cols if c in work.columns])
    )
    filtered_num_cols = [
        c for c in num_cols if c in work.columns and c not in valid_bin_cols
    ]

    num_df = work[filtered_num_cols].apply(pd.to_numeric, errors="coerce")
    ord_df = work[ord_cols].apply(pd.to_numeric, errors="coerce")
    bin_df = work[valid_bin_cols].apply(encode_binary_series)

    feats = pd.concat([num_df, ord_df, bin_df], axis=1)
    feats = feats.loc[:, ~feats.columns.duplicated()]
    return feats, filtered_num_cols


class PerSqmRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, regressor, area_col="total_area", cleaner=None, use_log=False):
        self.regressor = regressor
        self.area_col = area_col
        self.cleaner = cleaner
        self.use_log = use_log

    def _get_area(self, X, is_fit=False):
        df = pd.DataFrame(X).copy()
        if self.cleaner is not None:
            if is_fit:
                self.cleaner_ = clone(self.cleaner)
                df = self.cleaner_.fit_transform(df)
            else:
                check_is_fitted(self, "cleaner_")
                df = self.cleaner_.transform(df)
        area = pd.to_numeric(df[self.area_col], errors="coerce").to_numpy(dtype=float)
        if np.any(~np.isfinite(area)) or np.any(area <= 0):
            raise ValueError(
                f"Некорректные значения площади в колонке '{self.area_col}'."
            )
        return area

    def fit(self, X, y):
        area = self._get_area(X, is_fit=True)
        y_arr = np.asarray(y, dtype=float)
        y_per_sqm = y_arr / area
        target = np.log(y_per_sqm) if self.use_log else y_per_sqm
        self.regressor_ = clone(self.regressor).fit(X, target)
        return self

    def predict(self, X):
        check_is_fitted(self, "regressor_")
        area = self._get_area(X, is_fit=False)
        pred_per_sqm = self.regressor_.predict(X)
        if self.use_log:
            pred_per_sqm = np.exp(pred_per_sqm)
        return pred_per_sqm * area


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain, ordinal, ratio, date, and log1p features for rent_v25."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()

        rooms_str = df["rooms"].astype("string").str.strip().str.lower()
        df["rooms_num"] = rooms_str.map(ROOMS_MAP).fillna(1).astype(float)
        df["is_studio"] = (rooms_str == "студия").astype(int)

        df["house_age"] = 2026.0 - pd.to_numeric(df["year_built"], errors="coerce")
        df["floor_ratio"] = df["floor"] / df["floors_total"].replace(0, np.nan)
        df["is_first_floor"] = (df["floor"] == 1).astype(int)
        df["is_last_floor"] = (df["floor"] == df["floors_total"]).astype(int)

        df["living_ratio"] = df["living_area"] / df["total_area"].replace(0, np.nan)
        df["kitchen_ratio"] = df["kitchen_area"] / df["total_area"].replace(0, np.nan)
        df["other_area"] = (
            df["total_area"]
            - df["living_area"].fillna(0)
            - df["kitchen_area"].fillna(0)
        ).clip(lower=0)
        df["area_per_room"] = df["total_area"] / df["rooms_num"].replace(0, np.nan)

        df["renovation_ord"] = pd.to_numeric(
            df["renovation"]
            .astype("string")
            .str.strip()
            .str.lower()
            .map(RENOVATION_MAP),
            errors="coerce",
        )
        df["furniture_ord"] = pd.to_numeric(
            df["furniture"].astype("string").str.strip().str.lower().map(FURNITURE_MAP),
            errors="coerce",
        )
        df["parking_ord"] = pd.to_numeric(
            df["parking"].astype("string").str.strip().str.lower().map(PARKING_MAP),
            errors="coerce",
        )

        elevator_num = encode_binary_series(df["elevator"]).fillna(0)
        appliances_num = encode_binary_series(df["appliances"]).fillna(0)

        df["comfort_score"] = (
            elevator_num
            + appliances_num
            + (pd.to_numeric(df["balcony"], errors="coerce").fillna(0) > 0).astype(int)
            + (df["parking_ord"].fillna(0) > 0).astype(int)
            + (df["renovation_ord"].fillna(1) >= 2).astype(int)
        )

        df["log_total_area"] = np.log1p(df["total_area"].clip(lower=0))
        df["log_dist_center"] = np.log1p(df["distance_to_center_km"].clip(lower=0))
        df["log_metro_dist"] = np.log1p(df["metro_distance_m"].clip(lower=0))
        df["log_desc_len"] = np.log1p(df["description_length"].clip(lower=0))
        df["log_resp_time"] = np.log1p(df["response_time_hours"].clip(lower=0))

        pub_dt = pd.to_datetime(
            df["publication_date"], errors="coerce", format="%m/%d/%Y"
        )
        if pub_dt.isna().all():
            pub_dt = pd.to_datetime(df["publication_date"], errors="coerce")
        df["pub_dayofweek"] = pub_dt.dt.dayofweek.fillna(0).astype(int)
        df["is_weekend"] = (df["pub_dayofweek"] >= 5).astype(int)
        df["pub_month"] = pub_dt.dt.month.fillna(9).astype(int)

        yb = pd.to_numeric(df["year_built"], errors="coerce")
        era = pd.cut(
            yb,
            bins=[1900, 1955, 1975, 1995, 2010, 2030],
            labels=["pre_1955", "1956_1975", "1976_1995", "1996_2010", "2011_plus"],
        )
        df["era_group"] = era.astype("string").fillna("unknown")

        return df
