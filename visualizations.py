import logging

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _extract_equity_curve(cerebro):
    """Extract equity curve from the bt.observers.Value observer attached to strategy 0."""
    try:
        strat = cerebro.runstrats[0][0]
        for obs in strat.observers:
            if obs.__class__.__name__.lower() == "value":
                line = obs.lines[0]
                return [float(v) for v in line.array if v is not None]
    except Exception as exc:  # pragma: no cover - best-effort extraction
        logging.warning("Equity curve extraction failed: %s", exc)
    return []


def generate_backtest_report(cerebro, metrics, filename="backtest_report.html"):
    equity = _extract_equity_curve(cerebro)

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Equity Curve", "Drawdown", "Performance Metrics", ""),
        specs=[[{"rowspan": 2}, {}], [None, {"type": "table"}]],
        vertical_spacing=0.15,
    )

    if equity:
        peak = 0.0
        drawdown_pct = []
        for v in equity:
            peak = max(peak, v)
            drawdown_pct.append(0.0 if peak <= 0 else 100.0 * (v - peak) / peak)

        fig.add_trace(go.Scatter(y=equity, mode="lines", name="Portfolio Value"), row=1, col=1)
        fig.add_trace(go.Scatter(y=drawdown_pct, mode="lines", name="Drawdown (%)",
                                 fill="tozeroy", line=dict(color="red")), row=1, col=2)

    fig.add_trace(go.Table(
        header=dict(values=["Metric", "Value"]),
        cells=dict(values=[
            [k.replace("_", " ").title() for k in metrics],
            [f"{v:.2f}" if isinstance(v, (int, float)) else str(v) for v in metrics.values()],
        ]),
    ), row=2, col=2)

    fig.update_layout(title_text="Backtest Performance Report", height=800, showlegend=False)
    fig.write_html(filename)
