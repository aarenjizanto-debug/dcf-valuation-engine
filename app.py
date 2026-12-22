"""Streamlit front end for the three-statement DCF engine.

This file only collects inputs and presents results. All calculations live in ``src``.
Run with ``streamlit run app.py``.
"""

from __future__ import annotations

import inspect
from dataclasses import replace
from functools import partial
from html import escape
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_fetcher import (
    SAMPLE_TICKER, CompanyData, DataFetchError, fetch_live, load_sample,
    sample_fallback,
)
from src.dcf import DCFInputs, diagnostics, historical_ufcf
from src.excel_exporter import MAX_PEERS, SYMBOLS, export_to_bytes
from src.sensitivity import (
    SCENARIOS, ModelInputs, Scenario, ValuationRun, default_inputs, run_valid_scenarios,
    scenario_table, wacc_growth_grid, wacc_multiple_grid,
)
from src.statements import (
    BALANCE_LINES, CASH_FLOW_LINES, FORECAST_YEARS, INCOME_LINES, SCHEDULE_LINES,
    ForecastAssumptions, linear_path,
)

SURFACE, GRID, INK, MUTED = "#131a26", "#263044", "#e8ecf2", "#9aa6b8"
BLUE, ORANGE, AQUA, NEUTRAL = "#338ced", "#e76624", "#00a888", "#5b687c"
FONT = '"Source Sans", "Source Sans Pro", sans-serif'  # the font Streamlit serves
RED_GREEN = [[0.0, "#a8323a"], [0.5, "#38414f"], [1.0, "#0b7d2b"]]

CSS = f"""
<style>
.block-container {{padding-top: 2.6rem; max-width: 1500px;}}
.head h1 {{font-size: 1.65rem; margin: 0; padding: 0; font-weight: 650;}}
.head p {{color: {MUTED}; margin: .2rem 0 1rem; font-size: .9rem;}}
.cardbox {{container-type: inline-size; margin: .4rem 0 .6rem;}}
.cards {{display: grid; grid-template-columns: repeat(2, 1fr); gap: .75rem;}}
@container (min-width: 480px) {{.cards {{grid-template-columns: repeat(3, 1fr);}}}}
@container (min-width: 900px) {{.cards {{grid-template-columns: repeat(6, 1fr);}}}}
.card {{background: {SURFACE}; border: 1px solid {GRID}; border-radius: 6px;
  padding: .8rem .95rem;}}
.card .k {{color: {MUTED}; font-size: .78rem;}}
.card .v {{font-size: 1.35rem; font-weight: 650; line-height: 1.5;
  font-variant-numeric: tabular-nums;}}
.card .n {{font-size: .78rem; color: {MUTED};}}
.up {{color: #3ecf5a !important;}} .down {{color: #ff7b7c !important;}}
.badge {{display: inline-block; border-radius: 4px; padding: .12rem .5rem; font-size: .78rem;
  font-weight: 650; border: 1px solid;}}
.badge.ok {{color: #3ecf5a; background: #0f2a18; border-color: #1c5c30;}}
.badge.bad {{color: #ff7b7c; background: #331619; border-color: #7a2b30;}}
.wrap {{overflow-x: auto; margin: .3rem 0 1.5rem; border: 1px solid {GRID}; border-radius: 6px;}}
table.fin {{border-collapse: collapse; width: 100%; margin: 0; font-size: .84rem;
  background: {SURFACE}; font-variant-numeric: tabular-nums;}}
table.fin th, table.fin td {{padding: .32rem .7rem; text-align: right; white-space: nowrap;
  border: 0;}}
table.fin th {{color: {MUTED}; font-weight: 600; border-bottom: 1px solid {GRID};}}
table.fin th:first-child, table.fin td:first-child {{text-align: left; position: sticky; left: 0;
  background: {SURFACE};}}
table.fin tr.subtotal td {{font-weight: 650; border-top: 1px solid #46536b;}}
table.fin tr.total td {{font-weight: 700; border-top: 1px solid #8592a8;
  border-bottom: 3px double #8592a8;}}
table.fin .first-proj {{border-left: 1px dashed #46536b;}}
table.fin.text th, table.fin.text td {{text-align: left; white-space: normal;}}
</style>
"""


# --------------------------------------------------------------------------- #
# Formatting and generic display helpers
# --------------------------------------------------------------------------- #
def number(value: float, digits: int = 1) -> str:
    """Accounting format: parentheses for negatives, dash for zero or missing."""
    if value is None or not np.isfinite(value) or abs(value) < 0.5 * 10**-digits:
        return "–"
    text = f"{abs(value):,.{digits}f}"
    return f"({text})" if value < 0 else text


def percent(value: float, digits: int = 1) -> str:
    """Percentage with parentheses for negatives."""
    if value is None or not np.isfinite(value):
        return "–"
    text = f"{abs(value) * 100:,.{digits}f}%"
    return f"({text})" if value < 0 else text


def money(value: float, symbol: str, digits: int | None = None) -> str:
    """Currency amount with parentheses for negatives. Large prices need no decimals."""
    if digits is None:
        digits = 0 if abs(value) >= 10_000 else 2
    text = f"{symbol}{abs(value):,.{digits}f}"
    return f"({text})" if value < 0 else text


def compact(value: float, symbol: str) -> str:
    """Short currency amount for a value in millions."""
    divisor, unit, digits = next(
        (row for row in ((1e6, "tn", 2), (1e3, "bn", 1)) if abs(value) >= row[0]), (1.0, "mm", 0))
    return money(value / divisor, symbol, digits) + unit


def chart_unit(values: Iterable[float]) -> tuple[float, str]:
    """Divisor and unit that keep chart labels short, for values in millions."""
    largest = max((abs(value) for value in values if np.isfinite(value)), default=0.0)
    if largest >= 1e8:
        return 1e6, "tn"
    return (1e3, "bn") if largest >= 1e5 else (1.0, "mm")


def amount_digits(run: ValuationRun) -> int:
    """Decimal places for amounts in millions: none once revenue reaches 100 billion."""
    return 0 if run.model.income.loc["revenue"].max() >= 1e5 else 1


def signed(value: float) -> str:
    """Percentage with an explicit sign."""
    return f"{value * 100:+,.1f}%" if np.isfinite(value) else "–"


def stretch(function: Callable[..., Any]) -> dict[str, Any]:
    """Full-width argument for the installed Streamlit version."""
    if "width" in inspect.signature(function).parameters:
        return {"width": "stretch"}
    return {"use_container_width": True}


def show_chart(figure: go.Figure, key: str) -> None:
    """Render a Plotly figure at full width."""
    st.plotly_chart(figure, key=key, theme=None, config={"displayModeBar": False},
                    **stretch(st.plotly_chart))


def html_table(
    headers: Iterable[str], rows: Iterable[tuple[str, list[str], str]],
    first_projection: int | None = None, kind: str = "",
) -> None:
    """Render a table. Each row is (label, cells, style); ``kind="text"`` aligns cells left."""
    def css(position: int) -> str:
        return ' class="first-proj"' if position == first_projection else ""

    head = "".join(f"<th{css(i - 1)}>{escape(h)}</th>" for i, h in enumerate(headers))
    body = "".join(
        f'<tr class="{style}"><td>{escape(label)}</td>'
        + "".join(f"<td{css(i)}>{escape(cell)}</td>" for i, cell in enumerate(cells)) + "</tr>"
        for label, cells, style in rows
    )
    st.markdown(
        f'<div class="wrap"><table class="fin {kind}"><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>", unsafe_allow_html=True)


def statement(
    run: ValuationRun, frame: pd.DataFrame, layout: list[tuple[str, str, str]], title: str,
    extra: list[tuple[str, list[str], str]] | None = None, skip: tuple[str, ...] = (),
) -> None:
    """Render a statement with historical and projected columns."""
    model = run.model
    headers = [title] + [f"FY{y}A" for y in model.historical_years] + [
        f"FY{y}E" for y in model.projected_years]
    digits = {"dso": 1, "dio": 1, "dpo": 1}
    rows = [
        (label, [number(v, digits.get(key, amount_digits(run))) for v in frame.loc[key]], style)
        for key, label, style in layout if key not in skip
    ]
    html_table(headers, rows + (extra or []), first_projection=len(model.historical_years))


def show_notes(title: str, notes: list[str]) -> None:
    """List warnings in one box. Dollar signs are escaped so they are not read as LaTeX."""
    if notes:
        items = "\n".join(f"- {note}" for note in notes).replace("$", "\\$")
        st.warning(f"**{title}**\n\n{items}")


def card(label: str, value: str, note: str = "", tone: str = "") -> str:
    """HTML for one KPI card."""
    return (f'<div class="card"><div class="k">{escape(label)}</div>'
            f'<div class="v">{escape(value)}</div><div class="n {tone}">{escape(note)}</div></div>')


def tone(value: float) -> str:
    """CSS class for a signed value."""
    return "up" if value >= 0 else "down"


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=3600, show_spinner=False)
def cached_live(ticker: str) -> CompanyData:
    """Cache successful downloads only; failures raise and are retried."""
    return fetch_live(ticker)


def load_company(ticker: str) -> CompanyData:
    """Load live data, falling back to the sample company with a warning."""
    if ticker == SAMPLE_TICKER:
        return load_sample()
    failed: dict[str, CompanyData] = st.session_state.setdefault("failed_tickers", {})
    if ticker in failed:  # avoid hitting a rate-limited API on every widget change
        return failed[ticker]
    try:
        with st.spinner(f"Loading {ticker} from Yahoo Finance"):
            return cached_live(ticker)
    except DataFetchError as exc:
        failed[ticker] = sample_fallback(ticker, exc)
        return failed[ticker]


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
class Controls:
    """Sidebar widgets keyed by ticker, so a new company starts from its own defaults."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix

    def pct(self, label: str, default: float, low: float, high: float, step: float = 0.1,
            help_text: str | None = None) -> float:
        """Percentage slider. Bounds widen when a default lies outside them."""
        value = round(default * 100, 2)
        chosen = st.slider(
            label, min(low, float(np.floor(value))), max(high, float(np.ceil(value))), value,
            step, format="%.2f%%" if step < 0.1 else "%.1f%%", key=f"{self.prefix}{label}",
            help=help_text)
        return chosen / 100

    def value(self, label: str, default: float, step: float, low: float | None = None,
              fmt: str = "%.1f", help_text: str | None = None) -> float:
        """Free numeric input."""
        return st.number_input(label, value=float(default), step=step, min_value=low, format=fmt,
                               key=f"{self.prefix}{label}", help=help_text)

    def pct_value(self, label: str, default: float, step: float = 0.05, low: float | None = 0.0,
                  help_text: str | None = None) -> float:
        """Percentage number input."""
        return self.value(f"{label} (%)", round(default * 100, 2), step, low, "%.2f",
                          help_text) / 100


def parse_betas(text: str) -> tuple[float, ...]:
    """Parse comma-separated peer unlevered betas."""
    betas = tuple(float(part) for part in text.replace(";", ",").split(",") if part.strip())
    if not betas:
        raise ValueError("enter at least one value")
    if len(betas) > MAX_PEERS:
        raise ValueError(f"enter at most {MAX_PEERS} values")
    if any(not 0 < beta < 5 for beta in betas):
        raise ValueError("values must be between 0 and 5")
    return betas


def scenario_controls(controls: Controls) -> dict[str, Scenario]:
    """Editable Bear and Bull shifts."""
    result = dict(SCENARIOS)
    with st.expander("Scenario shifts"):
        st.caption("Added to the base-case inputs below, in percentage points.")
        for name in ("Bear", "Bull"):
            default = SCENARIOS[name]
            result[name] = Scenario(
                name,
                controls.pct_value(f"{name}: revenue growth", default.growth_delta, 0.5, None),
                controls.pct_value(f"{name}: EBITDA margin", default.margin_delta, 0.5, None),
                controls.pct_value(f"{name}: WACC", default.wacc_delta, 0.25, None),
            )
    return result


def forecast_controls(
    controls: Controls, base: ForecastAssumptions, company: CompanyData
) -> ForecastAssumptions:
    """Operating, working-capital, investment and financing drivers."""
    last_year = int(company.historicals.columns[-1])
    with st.expander("Revenue growth", expanded=True):
        growth = tuple(
            controls.pct(f"FY{last_year + n + 1} growth", base.revenue_growth[n], -30.0, 60.0)
            for n in range(FORECAST_YEARS))
    with st.expander("Margins (% of revenue)", expanded=True):
        note = "Excludes D&A, which is shown on its own line."
        cogs = controls.pct("COGS", base.cogs_pct[0], 0.0, 100.0, help_text=note)
        sga = controls.pct("SG&A / other OpEx", base.sga_pct[0], 0.0, 60.0, help_text=note)
        rnd = controls.pct("R&D", base.rnd_pct[0], 0.0, 50.0, help_text=note)
    with st.expander("Working capital (days)"):
        dso = controls.value("DSO", base.dso[0], 1.0, 0.0)
        dio = controls.value("DIO", base.dio[0], 1.0, 0.0)
        dpo = controls.value("DPO", base.dpo[0], 1.0, 0.0)
    with st.expander("Investment and tax"):
        first_capex = controls.pct(
            "CapEx, first year (% of revenue)", base.capex_pct[0], 0.0, 40.0)
        final_capex = controls.pct(
            "CapEx, final year (% of revenue)", base.capex_pct[-1], 0.0, 40.0,
            help_text="Years in between follow a straight line. The default covers D&A plus "
                      "growth on the asset base at the terminal growth rate.")
        da = controls.pct("D&A (% of revenue)", base.da_pct[0], 0.0, 40.0)
        sbc = controls.pct("Stock-based comp (% of revenue)", base.sbc_pct[0], 0.0, 30.0)
        tax = controls.pct("Tax rate", base.tax_rate, 0.0, 45.0)
    with st.expander("Financing"):
        payout = controls.pct("Dividend payout (% of net income)", base.payout_ratio[0], 0.0, 100.0)
        issuance = controls.value("Debt issuance (mm per year)", base.debt_issuance[0], 50.0, 0.0)
        repayment = controls.value(
            "Debt repayment (mm per year)", base.debt_repayment[0], 50.0, 0.0)
        equity = controls.value(
            "Net equity issuance (mm per year)", base.equity_issuance[0], 50.0,
            help_text="Negative values are buybacks. The valuation uses today's share count.")
        cash_yield = controls.pct_value("Interest yield on cash", base.cash_yield)
        average = st.toggle(
            "Interest on average balances", value=False, key=f"{controls.prefix}average",
            help="Off: beginning balances, no circularity. On: solved by iteration.")
    return replace(
        base, revenue_growth=growth, cogs_pct=(cogs,), sga_pct=(sga,), rnd_pct=(rnd,),
        dso=(dso,), dio=(dio,), dpo=(dpo,), capex_pct=linear_path(first_capex, final_capex),
        da_pct=(da,), sbc_pct=(sbc,), tax_rate=tax, payout_ratio=(payout,),
        debt_issuance=(issuance,), debt_repayment=(repayment,), equity_issuance=(equity,),
        cash_yield=cash_yield, average_interest=average)


def sidebar() -> tuple[CompanyData, ModelInputs, str, dict[str, Scenario]]:
    """Collect every input."""
    with st.sidebar:
        st.header("Model inputs")
        ticker = st.text_input(
            "Ticker", value="MSFT",
            help=f"Yahoo Finance symbol, such as AAPL or TCS.NS. Enter {SAMPLE_TICKER} for the "
                 "bundled example.").strip().upper() or SAMPLE_TICKER
        reload_column, reset_column = st.columns(2)
        if reload_column.button("Reload data", help="Download again from Yahoo Finance"):
            cached_live.clear()
            st.session_state.pop("failed_tickers", None)
        if reset_column.button("Reset inputs", help="Return to this company's defaults"):
            st.session_state["version"] = st.session_state.get("version", 0) + 1
        company = load_company(ticker)
        base = default_inputs(company)
        version = st.session_state.get("version", 0)
        controls = Controls(f"{company.source}|{company.ticker}|{version}|")

        scenario = st.radio("Scenario", ["Base", "Bear", "Bull"], horizontal=True)
        scenarios = scenario_controls(controls)
        forecast = forecast_controls(controls, base.forecast, company)

        with st.expander("WACC", expanded=True):
            risk_free = controls.pct_value("Risk-free rate", base.wacc.risk_free_rate)
            premium = controls.pct_value("Equity risk premium", base.wacc.equity_risk_premium)
            method = st.radio("Beta", ["Observed / manual", "Peer relevered"], horizontal=True,
                              key=f"{controls.prefix}beta method")
            beta, peers = base.wacc.beta, ()
            if method == "Peer relevered":
                text = st.text_input("Peer unlevered betas", "0.90, 1.00, 1.10",
                                     key=f"{controls.prefix}peers",
                                     help="Placeholder values. Replace with your own peer set.")
                try:
                    peers = parse_betas(text)
                except ValueError as exc:
                    st.error(f"Peer betas: {exc}. Using the observed beta.")
            else:
                beta = controls.value("Levered beta", beta, 0.05, 0.0, "%.2f")
            debt_cost = controls.pct_value("Pre-tax cost of debt", base.forecast.cost_of_debt)
            override = None
            if st.toggle("Override WACC", key=f"{controls.prefix}override on"):
                override = controls.pct_value("WACC override", 0.09, 0.25, 0.5)
        with st.expander("Terminal value", expanded=True):
            growth = controls.pct("Terminal growth rate", base.dcf.terminal_growth, 0.0, 7.0, 0.05)
            multiple = controls.value(  # the sensitivity table covers 2.0x on either side
                "Exit EV/EBITDA multiple (x)", base.dcf.exit_multiple, 0.5, 2.0)
            mid_year = st.toggle("Mid-year convention", value=True, key=f"{controls.prefix}mid")

    forecast = replace(forecast, cost_of_debt=debt_cost)
    inputs = ModelInputs(
        forecast=forecast,
        wacc=replace(base.wacc, risk_free_rate=risk_free, equity_risk_premium=premium, beta=beta,
                     pretax_cost_of_debt=debt_cost, tax_rate=forecast.tax_rate,
                     peer_unlevered_betas=peers, wacc_override=override),
        dcf=DCFInputs(growth, multiple, mid_year))
    return company, inputs, scenario, scenarios


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def style_figure(figure: go.Figure, title: str, height: int = 380) -> go.Figure:
    """Apply the shared chart style."""
    figure.update_layout(
        title={"text": title, "font": {"size": 15, "color": INK}, "x": 0.01, "y": 0.97},
        height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font={"family": FONT, "color": MUTED, "size": 13},
        margin={"l": 20, "r": 24, "t": 56, "b": 36},
        hoverlabel={"bgcolor": "#0c111b", "bordercolor": GRID,
                    "font": {"family": FONT, "color": INK}},
        legend={"orientation": "h", "y": 1.03, "yanchor": "bottom", "x": 1, "xanchor": "right"},
        bargap=0.35)
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    return figure


def label_room(labels: Iterable[str]) -> int:
    """Pixels to keep free beside horizontal bars, so value labels fit at any chart width."""
    return 14 + 7 * max(len(label) for label in labels)


def football_field(company: CompanyData, runs: dict[str, ValuationRun], run: ValuationRun,
                   symbol: str) -> go.Figure:
    """Valuation ranges by method against the market price."""
    market, dcf, base = company.market, run.dcf, runs.get("Base", run).dcf
    growth = wacc_growth_grid(dcf).iloc[1:4, 1:4].to_numpy()
    multiple = wacc_multiple_grid(dcf).iloc[1:4, 1:4].to_numpy()
    gordon = [r.dcf.gordon.implied_price for r in runs.values()]
    exits = [r.dcf.exit_multiple.implied_price for r in runs.values()]
    bars: list[tuple[str, float, float, float | None, str]] = []
    if market.week52_low and market.week52_high:
        bars.append(("52-week trading range", market.week52_low, market.week52_high, None, NEUTRAL))
    if market.target_low and market.target_high:
        bars.append(("Analyst price targets", market.target_low, market.target_high, None, NEUTRAL))
    bars += [
        ("Perpetuity method<br>WACC ±1%, growth ±0.5%", np.nanmin(growth), np.nanmax(growth),
         dcf.gordon.implied_price, BLUE),
        ("Exit multiple method<br>WACC ±1%, multiple ±1x", np.nanmin(multiple),
         np.nanmax(multiple), dcf.exit_multiple.implied_price, BLUE),
        ("Perpetuity method<br>Bear to Bull", min(gordon), max(gordon), base.gordon.implied_price,
         BLUE),
        ("Exit multiple method<br>Bear to Bull", min(exits), max(exits),
         base.exit_multiple.implied_price, BLUE),
    ]
    bars = [bar for bar in bars if np.isfinite(bar[1]) and np.isfinite(bar[2])]
    bars.reverse()
    names = [bar[0] for bar in bars]
    figure = go.Figure(go.Bar(
        y=names, x=[high - low for _, low, high, _, _ in bars], base=[bar[1] for bar in bars],
        orientation="h", width=0.46, marker={"color": [bar[4] for bar in bars], "cornerradius": 4},
        customdata=[[bar[1], bar[2]] for bar in bars], showlegend=False,
        hovertemplate=f"%{{y}}<br>{symbol}%{{customdata[0]:,.2f}} to "
                      f"{symbol}%{{customdata[1]:,.2f}}<extra></extra>"))
    points = [(name, mid) for name, _, _, mid, _ in bars if mid is not None]
    figure.add_scatter(
        y=[name for name, _ in points], x=[mid for _, mid in points], mode="markers",
        marker={"symbol": "line-ns", "size": 20, "line": {"width": 3, "color": INK}},
        name="Point estimate", hovertemplate=f"Point estimate {symbol}%{{x:,.2f}}<extra></extra>")
    mark = "" if symbol.endswith(" ") else symbol  # the title already names the currency
    label = partial(money, symbol=mark, digits=0 if market.price >= 100 else 2)
    for name, low, high, _, _ in bars:
        for value, anchor, shift in ((low, "right", -6), (high, "left", 6)):
            figure.add_annotation(x=value, y=name, text=label(value), showarrow=False,
                                  xanchor=anchor, xshift=shift, bgcolor=SURFACE, borderpad=1,
                                  font={"color": INK})
    figure.add_vline(x=market.price, line={"color": ORANGE, "width": 2, "dash": "dash"})
    figure.add_annotation(x=market.price, y=0, yref="paper", yanchor="top", yshift=-22,
                          text=f"Current price {money(market.price, symbol)}", showarrow=False,
                          font={"color": INK})
    low = min([bar[1] for bar in bars] + [market.price])
    high = max([bar[2] for bar in bars] + [market.price])
    room = label_room([label(low), label(high)])
    style_figure(figure, f"Football field: implied value per share ({company.currency})", 430)
    figure.update_xaxes(range=[low - 0.02 * (high - low), high + 0.02 * (high - low)],
                        tickprefix=mark, tickformat=",", nticks=4, tickangle=0)
    figure.update_layout(margin={"b": 62, "r": room + 8}, showlegend=False)
    figure.update_yaxes(showgrid=False, ticklabelstandoff=room)
    return figure


def waterfall(run: ValuationRun, method_name: str, currency: str) -> go.Figure:
    """Enterprise value to equity value bridge, top to bottom so that labels never collide."""
    dcf, bridge = run.dcf, run.dcf.bridge
    method = dcf.gordon if method_name == "Perpetuity" else dcf.exit_multiple
    steps = [
        ("PV of UFCF", dcf.sum_pv_ufcf, "relative"),
        ("PV of terminal value", method.pv_terminal_value, "relative"),
        ("Enterprise value", method.enterprise_value, "total"),
        ("Total debt", -bridge.total_debt, "relative"),
        ("Minority interest", -bridge.minority_interest, "relative"),
        ("Preferred stock", -bridge.preferred_stock, "relative"),
        ("Cash", bridge.cash, "relative"), ("Equity value", method.equity_value, "total"),
    ]
    divisor, unit = chart_unit(step[1] for step in steps)
    labels = [number(step[1] / divisor, 0 if unit == "mm" else 1) for step in steps]
    figure = go.Figure(go.Waterfall(
        orientation="h", y=[s[0] for s in steps], x=[s[1] / divisor for s in steps],
        measure=[s[2] for s in steps], text=labels, textposition="outside",
        textfont={"color": INK}, constraintext="none", cliponaxis=False,
        increasing={"marker": {"color": AQUA}}, decreasing={"marker": {"color": ORANGE}},
        totals={"marker": {"color": BLUE}}, connector={"line": {"color": NEUTRAL, "width": 1}},
        customdata=[[number(s[1], 1)] for s in steps],
        hovertemplate="%{y}<br>%{customdata[0]}mm<extra></extra>"))
    room = label_room(labels)
    style_figure(figure, f"Enterprise to equity value ({currency} {unit})", 430)
    figure.update_xaxes(showticklabels=False, showgrid=False)  # every bar shows its value
    figure.update_yaxes(autorange="reversed", showgrid=False, ticklabelstandoff=room)
    figure.update_layout(margin={"r": room + 8}, showlegend=False)
    return figure


def history_chart(name: str, currency: str, history: pd.Series,
                  projection: pd.Series) -> go.Figure:
    """Historical and projected bars, one series for each."""
    divisor, unit = chart_unit([*history, *projection])
    figure = go.Figure()
    for period, series, color, suffix in (("Historical", history, NEUTRAL, "A"),
                                          ("Projected", projection, BLUE, "E")):
        figure.add_bar(
            x=[f"FY{year}{suffix}" for year in series.index], y=series.to_numpy() / divisor,
            name=period, marker={"color": color, "cornerradius": 4},
            hovertemplate=f"%{{x}}<br>%{{y:,.1f}}{unit}<extra></extra>")
    style_figure(figure, f"{name} ({currency} {unit})", 330)
    figure.update_yaxes(tickformat=",", rangemode="tozero")
    figure.update_xaxes(showgrid=False)
    return figure


def heatmap(grid: pd.DataFrame, price: float, title: str, x_title: str, x_labels: list[str],
            symbol: str) -> go.Figure:
    """Price grid colored by distance from the market price."""
    values = grid.to_numpy(dtype=float)
    spread = max(np.nanmax(np.abs(values - price)), 1e-9)
    labels = [[f"<b>{money(v, symbol)}</b><br>{signed(v / price - 1)}" if np.isfinite(v) else "n.m."
               for v in row] for row in values]
    figure = go.Figure(go.Heatmap(
        z=values, x=x_labels, y=[f"{wacc:.2%}" for wacc in grid.index], text=labels,
        texttemplate="%{text}", textfont={"color": "#ffffff", "size": 13}, colorscale=RED_GREEN,
        zmin=price - spread, zmax=price + spread, xgap=2, ygap=2, showscale=False,
        hovertemplate=f"WACC %{{y}}<br>{x_title} %{{x}}<br>%{{text}}<extra></extra>"))
    figure.add_shape(type="rect", x0=1.5, x1=2.5, y0=1.5, y1=2.5, line={"color": INK, "width": 2})
    style_figure(figure, title, 430)
    figure.update_layout(margin={"b": 52})
    figure.update_xaxes(title=x_title, type="category", showgrid=False)
    figure.update_yaxes(title="WACC", type="category", autorange="reversed", showgrid=False)
    return figure


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
def summary_tab(company: CompanyData, runs: dict[str, ValuationRun], run: ValuationRun,
                symbol: str, risk_free: float) -> None:
    """KPI cards and headline charts."""
    dcf, price = run.dcf, company.market.price
    gordon, multiple = dcf.gordon, dcf.exit_multiple
    wacc_note = (("Below the risk-free rate", "down") if dcf.wacc < risk_free
                 else (f"Cost of equity {run.wacc.cost_of_equity:.2%}",))
    st.markdown('<div class="cardbox"><div class="cards">' + "".join([
        card("Current price", money(price, symbol), "Market"),
        card("Implied price (GGM)", money(gordon.implied_price, symbol),
             f"{signed(gordon.upside)} vs. market", tone(gordon.upside)),
        card("Implied price (exit)", money(multiple.implied_price, symbol),
             f"{signed(multiple.upside)} vs. market", tone(multiple.upside)),
        card("Upside / (downside)", signed(dcf.blended_upside),
             f"Average of both: {money(dcf.blended_price, symbol)}", tone(dcf.blended_upside)),
        card("Enterprise value (GGM)", compact(gordon.enterprise_value, symbol),
             f"Exit method: {compact(multiple.enterprise_value, symbol)}"),
        card("WACC", f"{dcf.wacc:.2%}", *wacc_note),
    ]) + "</div></div>", unsafe_allow_html=True)
    # Shown next to the headline figures, because these notes say how far to trust them.
    show_notes("Review before relying on this valuation",
               diagnostics(run.model, dcf, run.wacc, risk_free))

    left, right = st.columns(2)
    with left:
        show_chart(football_field(company, runs, run, symbol), "football")
        st.caption("The WACC ±1% bars use the selected scenario. White ticks mark point "
                   "estimates; on the Bear to Bull bars, the tick is the base case.")
    with right:
        slot = st.empty()
        method = st.radio("Terminal value method", ["Perpetuity", "Exit multiple"], horizontal=True)
        with slot:
            show_chart(waterfall(run, method, company.currency), "waterfall")

    left, right = st.columns(2)
    revenue = run.model.income.loc["revenue"]
    with left:
        show_chart(history_chart(
            "Revenue", company.currency, revenue[run.model.historical_years],
            revenue[run.model.projected_years]), "revenue")
    with right:
        show_chart(history_chart(
            "Unlevered free cash flow", company.currency,
            historical_ufcf(run.model, run.forecast.tax_rate), dcf.ufcf_table.loc["ufcf"]), "ufcf")


def statements_tab(run: ValuationRun) -> None:
    """Linked statements and schedules."""
    model, income = run.model, run.model.income
    st.caption("Millions, except ratios and days. COGS and operating expenses exclude D&A.")
    revenue = income.loc["revenue"]
    statement(run, income, INCOME_LINES, "Income statement", extra=[
        ("Revenue growth", [percent(v) for v in revenue.pct_change()], "subtotal"),
        ("Gross margin", [percent(v) for v in income.loc["gross_profit"] / revenue], ""),
        ("EBITDA margin", [percent(v) for v in income.loc["ebitda"] / revenue], ""),
        ("Net margin", [percent(v) for v in income.loc["net_income"] / revenue], ""),
    ])

    worst = model.balance_check.abs().max()
    status = ("ok", "CHECK: PASS") if model.is_balanced else ("bad", "CHECK: FAIL")
    st.markdown(
        f'<span class="badge {status[0]}">{status[1]}</span> &nbsp;Assets less liabilities and '
        f"equity: largest difference {worst:.2f} across {len(model.balance_check)} years",
        unsafe_allow_html=True)
    statement(run, model.balance, BALANCE_LINES, "Balance sheet", skip=("balance_check",), extra=[
        ("Balance check", [f"{abs(v):.2f}" if abs(v) < 0.005 else f"{v:.2f}"
                           for v in model.balance_check], ""),
    ])
    statement(run, model.cash_flow, CASH_FLOW_LINES, "Cash flow statement")
    statement(run, model.schedules, SCHEDULE_LINES, "Working capital, PP&E and debt schedules")


def valuation_tab(run: ValuationRun, inputs: ModelInputs, symbol: str) -> None:
    """WACC build, UFCF build, terminal value and bridge."""
    wacc, dcf, base = run.wacc, run.dcf, inputs.wacc
    amount = partial(number, digits=amount_digits(run))
    left, right = st.columns(2)
    with left:
        beta_note = "peer relevered" if base.peer_unlevered_betas else "observed / manual"
        html_table(["Cost of equity (CAPM)", ""], [
            ("Risk-free rate", [percent(base.risk_free_rate, 2)], ""),
            ("Unlevered beta", [f"{wacc.unlevered_beta:.2f}"], ""),
            (f"Levered beta ({beta_note})", [f"{wacc.levered_beta:.2f}"], ""),
            ("Equity risk premium", [percent(base.equity_risk_premium, 2)], ""),
            ("Cost of equity = Rf + beta x ERP", [percent(wacc.cost_of_equity, 2)], "total"),
        ])
    with right:
        rows = [
            ("Pre-tax cost of debt", [percent(wacc.pretax_cost_of_debt, 2)], ""),
            (f"After-tax cost of debt (T = {run.forecast.tax_rate:.1%})",
             [percent(wacc.after_tax_cost_of_debt, 2)], ""),
            (f"Equity weight (E = {number(base.market_cap, 0)}mm)",
             [percent(wacc.equity_weight)], ""),
            (f"Debt weight (D = {number(base.total_debt, 0)}mm)", [percent(wacc.debt_weight)], ""),
            ("Computed WACC", [percent(wacc.computed_wacc, 2)], "subtotal"),
        ]
        if base.wacc_override is not None:
            rows.append(("Manual override", [percent(base.wacc_override, 2)], ""))
        if run.scenario.wacc_delta:
            rows.append((f"{run.scenario.name} scenario shift",
                         [percent(run.scenario.wacc_delta, 2)], ""))
        html_table(["Cost of debt and WACC", ""],
                   rows + [("WACC used", [percent(wacc.wacc, 2)], "total")])

    table = dcf.ufcf_table
    lines = [
        ("revenue", "Revenue", ""), ("ebitda", "EBITDA", ""), ("ebit", "EBIT", ""),
        ("tax_on_ebit", "Less: tax on EBIT", ""), ("nopat", "NOPAT", "subtotal"),
        ("da", "Plus: D&A", ""), ("capex", "Less: CapEx", ""),
        ("delta_nwc", "Less: increase in NWC", ""), ("ufcf", "Unlevered free cash flow", "total"),
        ("discount_period", "Discount period (years)", ""),
        ("discount_factor", "Discount factor", ""), ("pv_ufcf", "PV of UFCF", "subtotal"),
    ]
    digits = {"discount_factor": 4, "discount_period": 1}
    html_table(
        ["Free cash flow build (mm)"] + [f"FY{year}E" for year in table.columns],
        [(label, [number(v, digits.get(key, amount_digits(run))) for v in table.loc[key]], style)
         for key, label, style in lines])

    gordon, multiple, bridge, count = dcf.gordon, dcf.exit_multiple, dcf.bridge, FORECAST_YEARS
    final = table.columns[-1]
    left, right = st.columns(2)
    with left:
        html_table(["Terminal value (mm)", "Perpetuity", "Exit multiple"], [
            (f"FY{final}E UFCF / EBITDA",
             [amount(table.loc["ufcf", final]), amount(table.loc["ebitda", final])], ""),
            ("Growth rate / multiple",
             [percent(dcf.inputs.terminal_growth, 2), f"{dcf.inputs.exit_multiple:.1f}x"], ""),
            ("Terminal value", [amount(gordon.terminal_value), amount(multiple.terminal_value)],
             "subtotal"),
            ("Discount period (years)",
             [f"{table.loc['discount_period', final]:.1f}", f"{count:.1f}"], ""),
            ("Discount factor", [f"{gordon.terminal_discount_factor:.4f}",
                                 f"{multiple.terminal_discount_factor:.4f}"], ""),
            ("PV of terminal value",
             [amount(gordon.pv_terminal_value), amount(multiple.pv_terminal_value)], "total"),
            ("Terminal value % of EV",
             [percent(gordon.terminal_share), percent(multiple.terminal_share)], ""),
            ("Implied exit multiple",
             [f"{dcf.implied_exit_multiple:.1f}x", f"{dcf.inputs.exit_multiple:.1f}x"], ""),
            ("Implied perpetual growth", [percent(dcf.inputs.terminal_growth, 2),
                                          percent(dcf.implied_perpetual_growth, 2)], ""),
        ])
    with right:
        pair = lambda value: [amount(value)] * 2  # noqa: E731
        html_table(["Enterprise to equity bridge (mm)", "Perpetuity", "Exit multiple"], [
            ("Sum of PV of UFCF", pair(dcf.sum_pv_ufcf), ""),
            ("PV of terminal value",
             [amount(gordon.pv_terminal_value), amount(multiple.pv_terminal_value)], ""),
            ("Enterprise value", [amount(gordon.enterprise_value),
                                  amount(multiple.enterprise_value)], "subtotal"),
            ("Less: total debt", pair(-bridge.total_debt), ""),
            ("Less: minority interest", pair(-bridge.minority_interest), ""),
            ("Less: preferred stock", pair(-bridge.preferred_stock), ""),
            ("Plus: cash and short-term investments", pair(bridge.cash), ""),
            ("Implied equity value", [amount(gordon.equity_value), amount(multiple.equity_value)],
             "subtotal"),
            ("Diluted shares (mm)", [number(bridge.diluted_shares)] * 2, ""),
            ("Implied share price", [money(gordon.implied_price, symbol),
                                     money(multiple.implied_price, symbol)], "total"),
            (f"Upside / (downside) vs. {money(bridge.current_price, symbol)}",
             [percent(gordon.upside), percent(multiple.upside)], ""),
        ])


def sensitivity_tab(runs: dict[str, ValuationRun], run: ValuationRun, symbol: str) -> None:
    """Heatmaps and scenario comparison."""
    price = run.dcf.bridge.current_price
    growth, multiple = wacc_growth_grid(run.dcf), wacc_multiple_grid(run.dcf)
    st.caption(f"{run.scenario.name} scenario. Green is above the market price of "
               f"{money(price, symbol)} (undervalued); red is below (overvalued). "
               "The outlined cell is the selected case.")
    left, right = st.columns(2)
    with left:
        show_chart(heatmap(growth, price, "Perpetuity method: WACC and terminal growth",
                           "Terminal growth", [f"{g:.2%}" for g in growth.columns], symbol),
                   "heat1")
    with right:
        show_chart(heatmap(multiple, price, "Exit multiple method: WACC and EV/EBITDA",
                           "Exit multiple", [f"{m:.1f}x" for m in multiple.columns], symbol),
                   "heat2")

    table = scenario_table(runs)
    amount, share = partial(number, digits=amount_digits(run)), partial(money, symbol=symbol)
    rows: list[tuple[str, str, Callable[[float], str], str]] = [
        ("revenue_cagr", "Revenue CAGR (5 years)", percent, ""),
        ("final_revenue", "Final-year revenue (mm)", amount, ""),
        ("final_ebitda_margin", "Final-year EBITDA margin", percent, ""),
        ("final_ufcf", "Final-year UFCF (mm)", amount, ""),
        ("wacc", "WACC", lambda v: percent(v, 2), ""),
        ("ev_gordon", "Enterprise value, perpetuity (mm)", amount, "subtotal"),
        ("price_gordon", "Implied price, perpetuity", share, ""),
        ("upside_gordon", "Upside, perpetuity", signed, ""),
        ("ev_exit", "Enterprise value, exit multiple (mm)", amount, "subtotal"),
        ("price_exit", "Implied price, exit multiple", share, ""),
        ("upside_exit", "Upside, exit multiple", signed, ""),
    ]
    html_table(["Scenario comparison", *table.columns],
               [(label, [form(v) for v in table.loc[key]], style)
                for key, label, form, style in rows])


def export_tab(company: CompanyData, inputs: ModelInputs, scenario: str,
               scenarios: dict[str, Scenario]) -> None:
    """Workbook download."""
    st.subheader("Excel model")
    st.write("Download the current model as a workbook with live formulas. Change an input or the "
             "scenario selector on the Assumptions tab and every sheet recalculates.")
    st.download_button(
        "Download Excel model", type="primary",
        data=export_to_bytes(company, inputs, scenario, scenarios),
        file_name=f"{company.ticker.replace('.', '_')}_DCF_Model.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.caption("If Excel opens the file in Protected View, choose Enable Editing to change inputs.")
    html_table(["Tab", "Contents"], [
        ("Summary", ["Live valuation, integrity checks, key financials, scenario snapshot"], ""),
        ("Assumptions", ["All inputs, scenario selector, yearly drivers"], ""),
        ("Income Statement", ["3 historical and 5 projected years, margins"], ""),
        ("Balance Sheet", ["Linked balances with a PASS / FAIL check row"], ""),
        ("Cash Flow", ["Cash flow statement, working capital, PP&E and debt schedules"], ""),
        ("WACC", ["CAPM, Hamada relevering, capital structure"], ""),
        ("DCF", ["UFCF, both terminal values, equity bridge, NPV() cross-check"], ""),
        ("Sensitivity", ["Two live 5 x 5 share price tables"], ""),
    ], kind="text")


def main() -> None:
    """Application entry point."""
    st.set_page_config(page_title="DCF Valuation Engine", page_icon=":material/monitoring:",
                       layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    company, inputs, scenario, scenarios = sidebar()
    symbol = SYMBOLS.get(company.currency, f"{company.currency} ")

    origin = "Yahoo Finance" if company.source == "live" else "Bundled sample data"
    st.markdown(
        f'<div class="head"><h1>{escape(company.name)}</h1><p>{escape(company.ticker)} | '
        f"{escape(company.sector)} | {escape(company.currency)} | Last fiscal year end "
        f"{escape(company.last_period_end)} | {origin} | {scenario} scenario</p></div>",
        unsafe_allow_html=True)
    fallback = company.source == "sample" and company.warnings
    if fallback:
        st.error(company.warnings[0])
    show_notes("About this data", company.warnings[1:] if fallback else company.warnings)

    runs, failures = run_valid_scenarios(company, inputs, scenarios)
    for name, reason in failures.items():
        show = st.error if name == scenario else st.warning
        show(f"The {name} scenario cannot be valued with these inputs. {reason}")
    if scenario not in runs:
        st.stop()
    run = runs[scenario]
    tabs = st.tabs(["Executive Summary", "3-Statement Model", "WACC & DCF Breakdown",
                    "Sensitivity & Scenarios", "Export Center"])
    with tabs[0]:
        summary_tab(company, runs, run, symbol, inputs.wacc.risk_free_rate)
    with tabs[1]:
        statements_tab(run)
    with tabs[2]:
        valuation_tab(run, inputs, symbol)
    with tabs[3]:
        sensitivity_tab(runs, run, symbol)
    with tabs[4]:
        export_tab(company, inputs, scenario, scenarios)


main()
