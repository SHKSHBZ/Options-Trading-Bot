"""Walk-forward optimization framework.

Rolling-window protocol:
    window_i = (train_start_i, train_end_i, test_start_i, test_end_i)
    train_end_i   = train_start_i + train_window
    test_start_i  = train_end_i + purge
    test_end_i    = test_start_i + test_window
    train_start_{i+1} = train_start_i + step_window

For each window:
    best_params = argmax_{θ ∈ grid} metric( strategy_factory(θ).run(train_data) )
    oos_result  = strategy_factory(best_params).run(test_data)
    record (window, best_params, in-sample metric, oos metric, oos equity)

Final aggregation:
    OOS equity curve = concatenated test-period equity across windows
    Summary metric   = metric(OOS equity)

Caveats (documented so callers don't fool themselves):
  1. Grid search still overfits in-sample. Keep the grid coarse and small.
  2. Each OOS fold must have a statistically meaningful number of trades;
     fewer than ~30 trades/fold → don't trust the metric.
  3. Use `purge` days between train and test if your strategy has overlapping
     holdings across the boundary, else the OOS set bleeds info from train.
  4. Re-run with `step_window < test_window` to get fold overlap and reduce
     boundary artefacts (at the cost of non-independent folds).
"""
from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, Protocol

import pandas as pd


log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Contracts
# ---------------------------------------------------------------------------
class StrategyRun(Protocol):
    """The contract a `strategy_factory(params)` must satisfy."""
    def run(self, data: pd.DataFrame) -> "StrategyRunResult": ...


@dataclass
class StrategyRunResult:
    equity: pd.Series           # indexed by timestamp
    trade_pnls: pd.Series       # one entry per closed trade
    extras: dict = field(default_factory=dict)


StrategyFactory = Callable[[dict], StrategyRun]
Metric = Callable[[StrategyRunResult], float]


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Window:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def generate_windows(
    data_index: pd.DatetimeIndex,
    train_window: pd.DateOffset | pd.Timedelta,
    test_window: pd.DateOffset | pd.Timedelta,
    step_window: pd.DateOffset | pd.Timedelta | None = None,
    purge: pd.DateOffset | pd.Timedelta | None = None,
) -> Iterator[Window]:
    if len(data_index) == 0:
        return
    step_window = step_window or test_window
    purge = purge or pd.Timedelta(0)

    start = data_index.min()
    hard_end = data_index.max()
    cur = start
    while True:
        train_start = cur
        train_end = train_start + train_window
        test_start = train_end + purge
        test_end = test_start + test_window
        if test_end > hard_end:
            return
        yield Window(
            train_start=pd.Timestamp(train_start),
            train_end=pd.Timestamp(train_end),
            test_start=pd.Timestamp(test_start),
            test_end=pd.Timestamp(test_end),
        )
        cur = cur + step_window


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
@dataclass
class WindowResult:
    window: Window
    best_params: dict
    in_sample_metric: float
    oos_metric: float
    oos_equity: pd.Series
    oos_trade_pnls: pd.Series


@dataclass
class WalkForwardResult:
    windows: list[WindowResult]

    @property
    def oos_equity(self) -> pd.Series:
        if not self.windows:
            return pd.Series(dtype=float)
        # Stitch: rebase each segment to start from the prior segment's end.
        segments: list[pd.Series] = []
        running = 1.0
        for w in self.windows:
            eq = w.oos_equity.dropna().astype(float)
            if eq.empty:
                continue
            normalized = eq / eq.iloc[0]
            segments.append(normalized * running)
            running = float(segments[-1].iloc[-1])
        if not segments:
            return pd.Series(dtype=float)
        stitched = pd.concat(segments).sort_index()
        return stitched[~stitched.index.duplicated(keep="first")]

    @property
    def oos_trade_pnls(self) -> pd.Series:
        if not self.windows:
            return pd.Series(dtype=float)
        return pd.concat([w.oos_trade_pnls for w in self.windows]).sort_index()

    def summary(self) -> dict:
        from optimization.metrics import summarize
        if not self.windows:
            return {}
        return summarize(self.oos_equity, self.oos_trade_pnls)


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------
class WalkForwardOptimizer:
    def __init__(
        self,
        train_window: pd.DateOffset | pd.Timedelta,
        test_window: pd.DateOffset | pd.Timedelta,
        step_window: pd.DateOffset | pd.Timedelta | None = None,
        purge: pd.DateOffset | pd.Timedelta | None = None,
    ):
        self.train_window = train_window
        self.test_window = test_window
        self.step_window = step_window or test_window
        self.purge = purge or pd.Timedelta(0)

    # ------------------------------------------------------------------
    def run(
        self,
        data: pd.DataFrame,
        strategy_factory: StrategyFactory,
        param_grid: dict,
        metric: Metric,
    ) -> WalkForwardResult:
        windows = list(generate_windows(
            data.index, self.train_window, self.test_window,
            step_window=self.step_window, purge=self.purge,
        ))
        if not windows:
            raise ValueError("No valid walk-forward windows: check window sizes vs data span.")

        grid_points = list(_expand_grid(param_grid))
        log.info("walk-forward: %d windows, %d grid points", len(windows), len(grid_points))

        window_results: list[WindowResult] = []
        for i, w in enumerate(windows):
            train_data = data.loc[w.train_start:w.train_end]
            test_data = data.loc[w.test_start:w.test_end]
            if train_data.empty or test_data.empty:
                log.warning("window %d: empty train/test, skipping", i)
                continue

            best_params, best_is_metric = _grid_search(
                train_data, strategy_factory, grid_points, metric,
            )
            oos_run = strategy_factory(best_params).run(test_data)
            oos_metric_val = metric(oos_run)
            log.info(
                "window %d: train [%s..%s] test [%s..%s] best=%s IS=%.4f OOS=%.4f",
                i, w.train_start.date(), w.train_end.date(),
                w.test_start.date(), w.test_end.date(),
                best_params, best_is_metric, oos_metric_val,
            )
            window_results.append(WindowResult(
                window=w,
                best_params=best_params,
                in_sample_metric=float(best_is_metric),
                oos_metric=float(oos_metric_val),
                oos_equity=oos_run.equity,
                oos_trade_pnls=oos_run.trade_pnls,
            ))
        return WalkForwardResult(windows=window_results)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _expand_grid(param_grid: dict) -> Iterable[dict]:
    if not param_grid:
        yield {}
        return
    keys = list(param_grid.keys())
    values = [param_grid[k] for k in keys]
    for combo in itertools.product(*values):
        yield dict(zip(keys, combo))


def _grid_search(
    train_data: pd.DataFrame,
    factory: StrategyFactory,
    grid: list[dict],
    metric: Metric,
) -> tuple[dict, float]:
    best_score = float("-inf")
    best_params = grid[0] if grid else {}
    for params in grid:
        try:
            result = factory(params).run(train_data)
            score = metric(result)
        except Exception as exc:
            log.warning("grid point %s failed: %s", params, exc)
            continue
        if score > best_score:
            best_score = score
            best_params = params
    return best_params, best_score
