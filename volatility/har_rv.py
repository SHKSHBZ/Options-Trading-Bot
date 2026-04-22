"""HAR-RV model (Corsi, 2009).

Model:
    RV_{t+1}^(d) = c + β_d · RV_t^(d) + β_w · RV_t^(w) + β_m · RV_t^(m) + ε_{t+1}

Estimated via OLS. Variance transform is configurable:
    - "var"  : regress RV directly (default; faithful to Corsi 2009)
    - "log"  : regress log(RV) — more Gaussian residuals, handles heavy tails
    - "sqrt" : regress √RV (= realized vol) — stabilizes variance, common alternative

Standard errors are plain OLS; RV series has residual autocorrelation so for
inference use HAC/Newey-West externally. Point forecasts are consistent
regardless of which transform is used (`predict()` always returns forecast
on the native variance scale).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from volatility.realized import har_features


Transform = Literal["var", "log", "sqrt"]


@dataclass
class HARRVFit:
    coef: np.ndarray          # [c, β_d, β_w, β_m]
    se: np.ndarray            # plain OLS standard errors
    tstats: np.ndarray
    r_squared: float
    n_obs: int
    residual_std: float
    transform: Transform

    def summary(self) -> pd.DataFrame:
        names = ["const", "beta_d", "beta_w", "beta_m"]
        return pd.DataFrame(
            {"coef": self.coef, "se": self.se, "t": self.tstats},
            index=names,
        )


class HARRVModel:
    """Fit-predict HAR-RV with configurable variance transform."""

    def __init__(self, transform: Transform = "var", w: int = 5, m: int = 22):
        if transform not in ("var", "log", "sqrt"):
            raise ValueError(f"unknown transform: {transform}")
        self.transform = transform
        self.w = w
        self.m = m
        self._fit: HARRVFit | None = None

    # ------------------------------------------------------------------
    # Transforms
    # ------------------------------------------------------------------
    def _forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.transform == "var":
            return x
        if self.transform == "log":
            return np.log(np.clip(x, 1e-12, None))
        return np.sqrt(np.clip(x, 0.0, None))  # sqrt

    def _inverse(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        if self.transform == "var":
            return z
        if self.transform == "log":
            return np.exp(z)
        return np.clip(z, 0.0, None) ** 2  # sqrt → square back

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    def fit(self, rv_d: pd.Series) -> HARRVFit:
        feats = har_features(rv_d, w=self.w, m=self.m)
        df = feats.as_frame().dropna()
        if len(df) < 30:
            raise ValueError(
                f"not enough observations after alignment: {len(df)} (need ≥30)"
            )

        # Target = next-day RV^(d). Align: X_t predicts y_t = RV_{t+1}^(d).
        y_next = feats.rv_d.shift(-1).reindex(df.index).dropna()
        df = df.loc[y_next.index]

        y = self._forward(y_next.values)
        X = np.column_stack([
            np.ones(len(df)),
            self._forward(df["rv_d"].values),
            self._forward(df["rv_w"].values),
            self._forward(df["rv_m"].values),
        ])

        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        residuals = y - X @ coef
        n, k = X.shape
        dof = n - k
        rss = float(residuals @ residuals)
        sigma2 = rss / dof if dof > 0 else float("nan")

        xtx_inv = np.linalg.inv(X.T @ X)
        var_coef = sigma2 * np.diag(xtx_inv)
        se = np.sqrt(np.clip(var_coef, 0.0, None))
        tstats = coef / np.where(se > 0, se, np.nan)

        tss = float(((y - y.mean()) ** 2).sum())
        r_sq = 1.0 - rss / tss if tss > 0 else 0.0

        self._fit = HARRVFit(
            coef=coef, se=se, tstats=tstats,
            r_squared=float(r_sq), n_obs=n,
            residual_std=float(np.sqrt(sigma2)) if np.isfinite(sigma2) else float("nan"),
            transform=self.transform,
        )
        return self._fit

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------
    def predict_next_day(self, rv_d_history: pd.Series) -> float:
        """One-step-ahead forecast of RV^(d) from the latest history available.

        Returns variance on the native (untransformed) scale.
        """
        if self._fit is None:
            raise RuntimeError("model not fit")
        feats = har_features(rv_d_history, w=self.w, m=self.m).as_frame().dropna()
        if feats.empty:
            raise ValueError("not enough history to build HAR features")
        last = feats.iloc[-1]
        x = np.array([
            1.0,
            self._forward(last["rv_d"]),
            self._forward(last["rv_w"]),
            self._forward(last["rv_m"]),
        ])
        y_hat_transformed = float(x @ self._fit.coef)
        y_hat_variance = float(self._inverse(np.array([y_hat_transformed]))[0])
        return max(y_hat_variance, 0.0)

    def predict_next_day_annualized_vol(self, rv_d_history: pd.Series) -> float:
        """Same as predict_next_day, but returned as annualized volatility."""
        rv_hat = self.predict_next_day(rv_d_history)
        from volatility.realized import annualized_vol_from_variance
        return float(annualized_vol_from_variance(rv_hat))

    @property
    def fitted(self) -> HARRVFit:
        if self._fit is None:
            raise RuntimeError("model not fit")
        return self._fit
