"""Discounted cash flow valuation: UFCF, terminal value and the equity bridge."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data_fetcher import CompanyData
from src.statements import ThreeStatementModel
from src.wacc import WACCResult


@dataclass(frozen=True)
class DCFInputs:
    """Terminal value and discounting choices."""

    terminal_growth: float
    exit_multiple: float
    mid_year: bool = True


@dataclass(frozen=True)
class EquityBridge:
    """Claims between enterprise and equity value at the latest balance sheet date."""

    total_debt: float
    minority_interest: float
    preferred_stock: float
    cash: float
    diluted_shares: float
    current_price: float

    @property
    def net_claims(self) -> float:
        """Debt, minority interest and preferred stock, less cash."""
        return self.total_debt + self.minority_interest + self.preferred_stock - self.cash


@dataclass(frozen=True)
class MethodResult:
    """Valuation under one terminal value method."""

    terminal_value: float
    terminal_discount_factor: float
    pv_terminal_value: float
    enterprise_value: float
    equity_value: float
    implied_price: float
    upside: float
    terminal_share: float


@dataclass(frozen=True)
class DCFResult:
    """Complete valuation output."""

    ufcf_table: pd.DataFrame
    sum_pv_ufcf: float
    gordon: MethodResult
    exit_multiple: MethodResult
    implied_exit_multiple: float
    implied_perpetual_growth: float
    wacc: float
    inputs: DCFInputs
    bridge: EquityBridge

    @property
    def blended_price(self) -> float:
        """Simple average of the two methods."""
        return (self.gordon.implied_price + self.exit_multiple.implied_price) / 2

    @property
    def blended_upside(self) -> float:
        """Upside of the blended price against the market price."""
        return self.blended_price / self.bridge.current_price - 1


def build_bridge(company: CompanyData) -> EquityBridge:
    """Take bridge items from the latest reported balance sheet."""
    latest = company.historicals.iloc[:, -1]
    return EquityBridge(
        total_debt=float(latest["short_term_debt"] + latest["long_term_debt"]),
        minority_interest=float(latest["minority_interest"]),
        preferred_stock=company.market.preferred_stock, cash=float(latest["cash"]),
        diluted_shares=company.market.diluted_shares, current_price=company.market.price,
    )


def default_dcf_inputs(company: CompanyData) -> DCFInputs:
    """Terminal growth by currency; exit multiple at today's EV/EBITDA, within 5x to 20x."""
    latest = company.historicals.iloc[:, -1]
    ebitda = float(latest["revenue"] - latest["cogs"] - latest["sga"] - latest["rnd"])
    enterprise_value = company.market.market_cap + build_bridge(company).net_claims
    multiple = enterprise_value / ebitda if ebitda > 0 else 10.0
    return DCFInputs(
        terminal_growth=company.defaults.terminal_growth,
        exit_multiple=round(min(max(multiple, 5.0), 20.0) * 2) / 2,
    )


def compute_ufcf(model: ThreeStatementModel, tax_rate: float) -> pd.DataFrame:
    """``UFCF = EBIT * (1 - T) + D&A - CapEx - change in NWC`` for projected years.

    Tax on EBIT is floored at zero in loss-making years. Stock-based compensation is
    not added back, so it is treated as a real cost.
    """
    years = model.projected_years
    income, schedules = model.income[years], model.schedules[years]
    tax = income.loc["ebit"].clip(lower=0) * tax_rate
    table = pd.DataFrame({
        "revenue": income.loc["revenue"], "ebitda": income.loc["ebitda"],
        "ebit": income.loc["ebit"], "tax_on_ebit": -tax, "nopat": income.loc["ebit"] - tax,
        "da": income.loc["da"], "capex": -schedules.loc["ppe_capex"],
        "delta_nwc": -schedules.loc["delta_nwc"],
    }).T
    table.loc["ufcf"] = table.loc[["nopat", "da", "capex", "delta_nwc"]].sum()
    return table


def historical_ufcf(model: ThreeStatementModel, tax_rate: float) -> pd.Series:
    """Historical UFCF on the forecast definition, for charting.

    The first year is omitted because its change in trade working capital needs a
    balance sheet from before the data set begins.
    """
    years = model.historical_years[1:]
    income, schedules = model.income[years], model.schedules[years]
    tax = income.loc["ebit"].clip(lower=0) * tax_rate
    return (income.loc["ebit"] - tax + income.loc["da"] - schedules.loc["ppe_capex"]
            - schedules.loc["delta_nwc"])


def discount_periods(count: int, mid_year: bool) -> np.ndarray:
    """Discount periods: 1..N at year end, or 0.5..N-0.5 at mid-year."""
    return np.arange(1, count + 1, dtype=float) - (0.5 if mid_year else 0.0)


def gordon_terminal_value(final_ufcf: float, wacc: float, growth: float) -> float:
    """``TV = UFCF_N * (1 + g) / (WACC - g)``.

    Raises:
        ValueError: If WACC does not exceed growth.
    """
    if wacc <= growth:
        raise ValueError(
            f"WACC ({wacc:.2%}) must exceed terminal growth ({growth:.2%}) for the "
            "perpetuity method."
        )
    return final_ufcf * (1 + growth) / (wacc - growth)


def value_cash_flows(
    ufcf: np.ndarray, final_ebitda: float, wacc: float, inputs: DCFInputs, bridge: EquityBridge
) -> tuple[float, MethodResult, MethodResult]:
    """Discount cash flows and value equity under both terminal methods.

    Under the mid-year convention the Gordon terminal value capitalizes flows that
    also arrive mid-year, so it is discounted N - 0.5 years. An exit multiple is a
    sale at the end of year N, so it is always discounted N years.
    """
    periods = discount_periods(len(ufcf), inputs.mid_year)
    present_value = float(np.sum(ufcf / (1 + wacc) ** periods))

    def finish(terminal_value: float, period: float) -> MethodResult:
        factor = (1 + wacc) ** -period
        pv_terminal = terminal_value * factor
        enterprise = present_value + pv_terminal
        equity = enterprise - bridge.net_claims
        price = equity / bridge.diluted_shares
        return MethodResult(
            terminal_value=terminal_value, terminal_discount_factor=factor,
            pv_terminal_value=pv_terminal, enterprise_value=enterprise, equity_value=equity,
            implied_price=price, upside=price / bridge.current_price - 1,
            terminal_share=pv_terminal / enterprise if enterprise else float("nan"),
        )

    gordon = finish(
        gordon_terminal_value(float(ufcf[-1]), wacc, inputs.terminal_growth), float(periods[-1])
    )
    multiple = finish(final_ebitda * inputs.exit_multiple, float(len(ufcf)))
    return present_value, gordon, multiple


def run_dcf(
    model: ThreeStatementModel, tax_rate: float, wacc: float, inputs: DCFInputs,
    bridge: EquityBridge,
) -> DCFResult:
    """Run the full valuation for a completed three-statement model."""
    if bridge.diluted_shares <= 0 or bridge.current_price <= 0:
        raise ValueError("Diluted shares and current price must be positive.")
    table = compute_ufcf(model, tax_rate)
    ufcf = table.loc["ufcf"].to_numpy(dtype=float)
    final_ebitda = float(table.loc["ebitda"].iloc[-1])
    present_value, gordon, multiple = value_cash_flows(ufcf, final_ebitda, wacc, inputs, bridge)

    periods = discount_periods(len(ufcf), inputs.mid_year)
    table.loc["discount_period"] = periods
    table.loc["discount_factor"] = (1 + wacc) ** -periods
    table.loc["pv_ufcf"] = table.loc["ufcf"] * table.loc["discount_factor"]

    # Cross-checks put both terminal values on the same timing basis.
    timing = (1 + wacc) ** (len(ufcf) - periods[-1])
    exit_equivalent = multiple.terminal_value / timing
    denominator = exit_equivalent + ufcf[-1]
    return DCFResult(
        ufcf_table=table, sum_pv_ufcf=present_value, gordon=gordon, exit_multiple=multiple,
        implied_exit_multiple=gordon.terminal_value * timing / final_ebitda
        if final_ebitda else float("nan"),
        implied_perpetual_growth=(exit_equivalent * wacc - ufcf[-1]) / denominator
        if denominator else float("nan"),
        wacc=wacc, inputs=inputs, bridge=bridge,
    )


def diagnostics(
    model: ThreeStatementModel, result: DCFResult, wacc: WACCResult, risk_free_rate: float
) -> list[str]:
    """Return reviewer-style warnings about the reasonableness of the output."""
    notes: list[str] = []
    years = model.projected_years
    table, final = result.ufcf_table, years[-1]
    growth = result.inputs.terminal_growth
    capex, da = model.schedules.loc["ppe_capex", final], model.income.loc["da", final]
    # CapEx that replaces D&A and grows the asset base at the terminal growth rate.
    sustainable_capex = da + growth * max(model.schedules.loc["ppe_begin", final], 0.0)
    if not model.is_balanced:
        notes.append("The balance sheet does not balance.")
    if table.loc["ufcf", final] <= 0:
        notes.append(
            "Terminal-year UFCF is not positive, so the perpetuity value is not meaningful.")
    if result.gordon.terminal_share > 0.80:
        notes.append(
            f"Terminal value is {result.gordon.terminal_share:.0%} of enterprise value under the "
            "perpetuity method; the result depends heavily on WACC and terminal growth."
        )
    if capex < da:
        notes.append(
            "Terminal-year CapEx is below D&A. In perpetuity that shrinks the asset base and "
            "overstates cash flow; consider raising CapEx."
        )
    elif da > 0 and capex > 1.25 * sustainable_capex:
        notes.append(
            f"Terminal-year CapEx is {capex / da:.1f}x D&A, more than {growth:.1%} terminal growth "
            "needs. The perpetuity value is likely understated; consider lower CapEx."
        )
    if wacc.wacc < risk_free_rate + 0.01:
        notes.append(
            f"WACC of {wacc.wacc:.2%} is close to or below the {risk_free_rate:.2%} risk-free "
            f"rate. Check the beta of {wacc.levered_beta:.2f}, or use a peer-based beta."
        )
    if wacc.debt_weight > 0.05 and wacc.pretax_cost_of_debt < risk_free_rate:
        notes.append(
            f"The {wacc.pretax_cost_of_debt:.1%} cost of debt is below the risk-free rate because "
            "it reflects past borrowing; consider an override at current rates."
        )
    if growth > risk_free_rate:
        notes.append(
            "Terminal growth exceeds the risk-free rate, a common ceiling for long-run growth.")
    if result.implied_perpetual_growth > risk_free_rate:
        notes.append(
            f"The exit multiple implies {result.implied_perpetual_growth:.1%} perpetual growth, "
            "above the risk-free rate; consider a lower multiple."
        )
    if (model.balance.loc["cash", years] < 0).any():
        notes.append("Projected cash turns negative: the plan needs more debt or equity funding.")
    if (model.balance.loc["ppe_net", years] < 0).any():
        notes.append("Projected PP&E turns negative: D&A is too high relative to CapEx.")
    if min(result.gordon.equity_value, result.exit_multiple.equity_value) < 0:
        notes.append("Implied equity value is negative under at least one method.")
    return notes
