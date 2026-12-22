"""Linked three-statement forecast: income statement, balance sheet, cash flow.

The balance sheet is not plugged. Cash comes only from the cash flow statement and
every other balance rolls forward from its own schedule, so the balance check is a
genuine test of the linkages.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from src.data_fetcher import CompanyData

FORECAST_YEARS = 5
DAYS_IN_YEAR = 365.0
BALANCE_TOLERANCE = 1e-6

Vector = tuple[float, ...]

# (key, label, style); style is one of "line", "subtotal", "total"
INCOME_LINES: list[tuple[str, str, str]] = [
    ("revenue", "Revenue", "total"),
    ("cogs", "Cost of Goods Sold (ex. D&A)", "line"),
    ("gross_profit", "Gross Profit", "subtotal"),
    ("sga", "SG&A / Other OpEx (ex. D&A)", "line"),
    ("rnd", "Research & Development (ex. D&A)", "line"),
    ("ebitda", "EBITDA", "subtotal"),
    ("da", "Depreciation & Amortization", "line"),
    ("ebit", "EBIT", "subtotal"),
    ("interest_expense", "Interest Expense", "line"),
    ("interest_income", "Interest Income", "line"),
    ("other_nonoperating", "Other Non-Operating Income / (Expense)", "line"),
    ("ebt", "Earnings Before Tax", "subtotal"),
    ("taxes", "Income Taxes", "line"),
    ("net_income", "Net Income", "total"),
]
BALANCE_LINES: list[tuple[str, str, str]] = [
    ("cash", "Cash & Short-Term Investments", "line"),
    ("accounts_receivable", "Accounts Receivable", "line"),
    ("inventory", "Inventory", "line"),
    ("other_current_assets", "Other Current Assets", "line"),
    ("total_current_assets", "Total Current Assets", "subtotal"),
    ("ppe_net", "PP&E, Net", "line"),
    ("other_noncurrent_assets", "Other Non-Current Assets", "line"),
    ("total_assets", "Total Assets", "total"),
    ("accounts_payable", "Accounts Payable", "line"),
    ("other_current_liabilities", "Accrued & Other Current Liabilities", "line"),
    ("short_term_debt", "Short-Term Debt", "line"),
    ("total_current_liabilities", "Total Current Liabilities", "subtotal"),
    ("long_term_debt", "Long-Term Debt", "line"),
    ("other_noncurrent_liabilities", "Other Non-Current Liabilities", "line"),
    ("total_liabilities", "Total Liabilities", "subtotal"),
    ("common_stock", "Common Stock, APIC & Other Equity (net of treasury)", "line"),
    ("retained_earnings", "Retained Earnings", "line"),
    ("minority_interest", "Minority Interest", "line"),
    ("total_equity", "Total Equity", "subtotal"),
    ("total_liabilities_equity", "Total Liabilities & Equity", "total"),
    ("balance_check", "Balance Check (Assets - Liabilities - Equity)", "line"),
]
CASH_FLOW_LINES: list[tuple[str, str, str]] = [
    ("net_income", "Net Income", "line"),
    ("da", "Depreciation & Amortization", "line"),
    ("change_in_nwc", "(Increase) / Decrease in NWC", "line"),
    ("stock_compensation", "Stock-Based Compensation", "line"),
    ("other_operating", "Other Non-Cash / Operating Items", "line"),
    ("cfo", "Cash Flow from Operations", "subtotal"),
    ("capex", "Capital Expenditures", "line"),
    ("other_investing", "Other Investing, FX & Reclassifications", "line"),
    ("cfi", "Cash Flow from Investing", "subtotal"),
    ("net_debt_issuance", "Net Debt Issuance / (Repayment)", "line"),
    ("dividends", "Dividends Paid", "line"),
    ("equity_issuance", "Net Equity Issuance / (Buybacks)", "line"),
    ("cff", "Cash Flow from Financing", "subtotal"),
    ("net_change", "Net Change in Cash", "subtotal"),
    ("beginning_cash", "Beginning Cash", "line"),
    ("ending_cash", "Ending Cash", "total"),
]
SCHEDULE_LINES: list[tuple[str, str, str]] = [
    ("dso", "Days Sales Outstanding (DSO)", "days"),
    ("dio", "Days Inventory Outstanding (DIO)", "days"),
    ("dpo", "Days Payable Outstanding (DPO)", "days"),
    ("nwc", "Trade Net Working Capital (AR + Inventory - AP)", "subtotal"),
    ("delta_nwc", "Change in Net Working Capital", "line"),
    ("ppe_begin", "PP&E: Beginning Balance", "line"),
    ("ppe_capex", "PP&E: + CapEx", "line"),
    ("ppe_da", "PP&E: - D&A", "line"),
    ("ppe_end", "PP&E: Ending Balance", "subtotal"),
    ("debt_begin", "Debt: Beginning Balance", "line"),
    ("debt_issuance", "Debt: + Issuance", "line"),
    ("debt_repayment", "Debt: - Repayment", "line"),
    ("debt_end", "Debt: Ending Balance", "subtotal"),
]


class ConvergenceError(RuntimeError):
    """Raised when the average-balance interest solver fails to converge."""


@dataclass(frozen=True)
class ForecastAssumptions:
    """Forecast drivers. Scalars are broadcast to every forecast year.

    Percentages are fractions of revenue unless stated otherwise. Debt and equity
    flows are in millions per year. A negative ``equity_issuance`` is a buyback.
    """

    revenue_growth: Vector
    cogs_pct: Vector
    sga_pct: Vector
    rnd_pct: Vector
    da_pct: Vector
    capex_pct: Vector
    dso: Vector
    dio: Vector
    dpo: Vector
    tax_rate: float
    cost_of_debt: float
    cash_yield: float = 0.02
    sbc_pct: Vector = (0.0,)
    payout_ratio: Vector = (0.0,)
    debt_issuance: Vector = (0.0,)
    debt_repayment: Vector = (0.0,)
    equity_issuance: Vector = (0.0,)
    average_interest: bool = False

    #: Fields that stay scalar.
    _SCALARS = ("tax_rate", "cost_of_debt", "cash_yield", "average_interest")

    def __post_init__(self) -> None:
        for item in fields(self):
            if item.name not in self._SCALARS:
                object.__setattr__(self, item.name, _broadcast(getattr(self, item.name), item.name))

    def with_scenario(self, growth_delta: float, margin_delta: float) -> "ForecastAssumptions":
        """Shift growth and EBITDA margin. The margin shift is applied through SG&A."""
        return replace(
            self,
            revenue_growth=tuple(g + growth_delta for g in self.revenue_growth),
            sga_pct=tuple(s - margin_delta for s in self.sga_pct),
        )


def _broadcast(value: float | Iterable[float], name: str) -> Vector:
    """Expand a scalar or length-one sequence to the forecast horizon."""
    items = (float(value),) if np.isscalar(value) else tuple(float(v) for v in value)
    if len(items) == 1:
        items *= FORECAST_YEARS
    if len(items) != FORECAST_YEARS:
        raise ValueError(f"{name} needs 1 or {FORECAST_YEARS} values, received {len(items)}.")
    if not all(np.isfinite(items)):
        raise ValueError(f"{name} contains a non-finite value.")
    return items


@dataclass(frozen=True)
class ThreeStatementModel:
    """Linked statements; columns are fiscal years, historical then projected."""

    income: pd.DataFrame
    balance: pd.DataFrame
    cash_flow: pd.DataFrame
    schedules: pd.DataFrame
    historical_years: list[int]
    projected_years: list[int]

    @property
    def balance_check(self) -> pd.Series:
        """Total assets less total liabilities and equity, by year."""
        return self.balance.loc["balance_check"]

    @property
    def is_balanced(self) -> bool:
        """True when every year balances within :data:`BALANCE_TOLERANCE`."""
        return bool((self.balance_check.abs() < BALANCE_TOLERANCE).all())


# --------------------------------------------------------------------------- #
# Default assumptions
# --------------------------------------------------------------------------- #
def _clamp(value: float, low: float, high: float) -> float:
    """Limit a value to a range."""
    return float(min(max(value, low), high))


def linear_path(start: float, end: float) -> Vector:
    """Evenly spaced values from the first forecast year to the last."""
    return tuple(float(value) for value in np.linspace(start, end, FORECAST_YEARS))


def effective_tax_rate(historicals: pd.DataFrame, statutory: float) -> float:
    """Average effective rate over profitable years, or statutory if it is not meaningful.

    Averages below 5% or above 45% usually come from untaxed associate income or one-off
    items, which do not change the tax on operating profit. A rate above 45% in every year is
    real: oil producers such as Equinor pay 70% or more.
    """
    h = historicals
    ebt = (h.loc["revenue"] - h.loc[["cogs", "sga", "rnd", "da", "interest_expense"]].sum()
           + h.loc["interest_income"] + h.loc["other_nonoperating"])
    rates = (h.loc["taxes"] / ebt)[ebt > 0]
    if rates.empty:
        return statutory
    average = float(rates.mean())
    if len(rates) == len(ebt) and rates.min() > 0.45:
        return min(average, 0.90)
    return average if 0.05 <= average <= 0.45 else statutory


def implied_cost_of_debt(historicals: pd.DataFrame, fallback: float) -> float:
    """Interest expense / total debt for the latest year that reports both."""
    debt = historicals.loc["short_term_debt"] + historicals.loc["long_term_debt"]
    ratio = (historicals.loc["interest_expense"] / debt.where(debt > 0)).dropna()
    ratio = ratio[ratio > 0]
    return _clamp(ratio.iloc[-1], 0.01, 0.15) if len(ratio) else fallback


def default_assumptions(company: CompanyData) -> ForecastAssumptions:
    """Derive starting drivers from the historicals.

    Growth starts at the historical CAGR (limited to -5% to 20%) and fades half way
    to terminal growth by year five. Margins, D&A and working-capital days use the
    historical average. CapEx starts at its historical average and moves in a straight
    line to the level that sustains terminal growth: D&A plus growth on the asset base.
    Maturing debt is refinanced, and no buybacks are assumed.
    """
    h, base = company.historicals, company.defaults
    revenue = h.loc["revenue"]
    cagr = (revenue.iloc[-1] / revenue.iloc[0]) ** (1 / (len(revenue) - 1)) - 1
    start = _clamp(cagr, -0.05, 0.20)
    end = base.terminal_growth + 0.5 * (start - base.terminal_growth)

    def pct(key: str) -> Vector:
        return (round(float((h.loc[key] / revenue).mean()), 4),)

    def days(key: str, driver: str) -> Vector:
        base_line = h.loc[driver].where(h.loc[driver] > 0)
        value = float((h.loc[key] / base_line * DAYS_IN_YEAR).mean())
        return (round(value, 1) if np.isfinite(value) else 0.0,)

    growth, asset_base = base.terminal_growth, h.loc["ppe_net"].iloc[-1] / revenue.iloc[-1]
    final_capex = pct("da")[0] + growth / (1 + growth) * asset_base
    income = build_historical_income(h)
    net_income = income.loc["net_income"]
    payout = h.loc["dividends"].sum() / net_income.sum() if net_income.sum() > 0 else 0.0
    cash = float(h.loc["cash"].iloc[-1])
    risk_free = company.market.risk_free_rate or base.risk_free_rate
    interest_income = float(h.loc["interest_income"].iloc[-1])
    # Some filers report no interest income line; cash still earns roughly the risk-free rate.
    cash_yield = interest_income / cash if interest_income > 0 and cash > 0 else risk_free
    maturing = round(float(h.loc["short_term_debt"].iloc[-1]), 1)
    return ForecastAssumptions(
        revenue_growth=tuple(round(g, 4) for g in linear_path(start, end)),
        cogs_pct=pct("cogs"), sga_pct=pct("sga"), rnd_pct=pct("rnd"),
        da_pct=pct("da"), capex_pct=linear_path(pct("capex")[0], round(final_capex, 4)),
        dso=days("accounts_receivable", "revenue"),
        dio=days("inventory", "cogs"), dpo=days("accounts_payable", "cogs"),
        tax_rate=round(effective_tax_rate(h, base.statutory_tax_rate), 4),
        cost_of_debt=round(implied_cost_of_debt(h, risk_free + 0.015), 4),
        cash_yield=round(_clamp(cash_yield, 0.0, 0.06), 4),
        sbc_pct=pct("stock_compensation"),
        payout_ratio=(round(_clamp(payout, 0.0, 1.0), 4),),
        debt_issuance=(maturing,), debt_repayment=(maturing,),
    )


# --------------------------------------------------------------------------- #
# Historical statements
# --------------------------------------------------------------------------- #
def _income_subtotals(line: dict) -> dict:
    """Add income statement subtotals to a mapping of floats or Series."""
    line["gross_profit"] = line["revenue"] - line["cogs"]
    line["ebitda"] = line["gross_profit"] - line["sga"] - line["rnd"]
    line["ebit"] = line["ebitda"] - line["da"]
    line["ebt"] = (line["ebit"] - line["interest_expense"] + line["interest_income"]
                   + line["other_nonoperating"])
    return line


def _balance_subtotals(line: dict) -> dict:
    """Add balance sheet subtotals and the balance check."""
    line["total_current_assets"] = (line["cash"] + line["accounts_receivable"]
                                    + line["inventory"] + line["other_current_assets"])
    line["total_assets"] = (line["total_current_assets"] + line["ppe_net"]
                            + line["other_noncurrent_assets"])
    line["total_current_liabilities"] = (line["accounts_payable"] + line["short_term_debt"]
                                         + line["other_current_liabilities"])
    line["total_liabilities"] = (line["total_current_liabilities"] + line["long_term_debt"]
                                 + line["other_noncurrent_liabilities"])
    line["total_equity"] = (line["common_stock"] + line["retained_earnings"]
                            + line["minority_interest"])
    line["total_liabilities_equity"] = line["total_liabilities"] + line["total_equity"]
    line["balance_check"] = line["total_assets"] - line["total_liabilities_equity"]
    return line


def _cash_flow_subtotals(line: dict) -> dict:
    """Add cash flow subtotals and ending cash. Inputs are signed cash effects."""
    line["cfo"] = (line["net_income"] + line["da"] + line["change_in_nwc"]
                   + line["stock_compensation"] + line["other_operating"])
    line["cfi"] = line["capex"] + line["other_investing"]
    line["cff"] = line["net_debt_issuance"] + line["dividends"] + line["equity_issuance"]
    line["net_change"] = line["cfo"] + line["cfi"] + line["cff"]
    line["ending_cash"] = line["beginning_cash"] + line["net_change"]
    return line


def _frame(data: dict, layout: Sequence[tuple[str, str, str]]) -> pd.DataFrame:
    """Order a mapping of rows according to a statement layout."""
    return pd.DataFrame(data).T.loc[[key for key, _, _ in layout]].astype(float)


def build_historical_income(h: pd.DataFrame) -> pd.DataFrame:
    """Condensed historical income statement."""
    keys = ("revenue", "cogs", "sga", "rnd", "da", "interest_expense", "interest_income",
            "other_nonoperating", "taxes")
    line = _income_subtotals({key: h.loc[key] for key in keys})
    line["net_income"] = line["ebt"] - line["taxes"]
    return _frame(line, INCOME_LINES)


def _historical_statements(h: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Historical income statement, balance sheet, cash flow statement and schedules."""
    income = build_historical_income(h)
    balance_inputs = [key for key, _, _ in BALANCE_LINES if key in h.index]
    balance = _frame(_balance_subtotals({k: h.loc[k] for k in balance_inputs}), BALANCE_LINES)
    cash_flow = _frame(_cash_flow_subtotals({
        "net_income": income.loc["net_income"], "da": h.loc["da"],
        "change_in_nwc": -h.loc["change_in_nwc"],
        "stock_compensation": h.loc["stock_compensation"],
        "other_operating": h.loc["other_operating"], "capex": -h.loc["capex"],
        "other_investing": h.loc["other_investing"],
        "net_debt_issuance": h.loc["net_debt_issuance"], "dividends": -h.loc["dividends"],
        "equity_issuance": h.loc["equity_issuance"], "beginning_cash": h.loc["beginning_cash"],
    }), CASH_FLOW_LINES)

    cogs = h.loc["cogs"].where(h.loc["cogs"] > 0)
    nwc = h.loc["accounts_receivable"] + h.loc["inventory"] - h.loc["accounts_payable"]
    blank = pd.Series(np.nan, index=h.columns)
    schedules = _frame({
        "dso": h.loc["accounts_receivable"] / h.loc["revenue"] * DAYS_IN_YEAR,
        "dio": h.loc["inventory"] / cogs * DAYS_IN_YEAR,
        "dpo": h.loc["accounts_payable"] / cogs * DAYS_IN_YEAR,
        "nwc": nwc, "delta_nwc": nwc.diff(),
        "ppe_begin": blank, "ppe_capex": h.loc["capex"], "ppe_da": h.loc["da"],
        "ppe_end": h.loc["ppe_net"], "debt_begin": blank, "debt_issuance": blank,
        "debt_repayment": blank, "debt_end": h.loc["short_term_debt"] + h.loc["long_term_debt"],
    }, SCHEDULE_LINES)
    return income, balance, cash_flow, schedules


# --------------------------------------------------------------------------- #
# Forecast
# --------------------------------------------------------------------------- #
def _project_year(
    prior_is: pd.Series, prior_bs: pd.Series, a: ForecastAssumptions, i: int,
    tolerance: float = 1e-10, max_iterations: int = 200,
) -> tuple[dict, dict, dict, dict]:
    """Project one year from the prior-year income statement and balance sheet."""
    revenue = prior_is["revenue"] * (1 + a.revenue_growth[i])
    operating = {
        "revenue": revenue, "cogs": revenue * a.cogs_pct[i], "sga": revenue * a.sga_pct[i],
        "rnd": revenue * a.rnd_pct[i], "da": revenue * a.da_pct[i], "other_nonoperating": 0.0,
    }
    # Working capital
    receivable = a.dso[i] * revenue / DAYS_IN_YEAR
    inventory = a.dio[i] * operating["cogs"] / DAYS_IN_YEAR
    payable = a.dpo[i] * operating["cogs"] / DAYS_IN_YEAR
    nwc = receivable + inventory - payable
    prior_nwc = (prior_bs["accounts_receivable"] + prior_bs["inventory"]
                 - prior_bs["accounts_payable"])
    delta_nwc = nwc - prior_nwc

    # PP&E and debt roll-forwards
    capex = revenue * a.capex_pct[i]
    ppe = prior_bs["ppe_net"] + capex - operating["da"]
    debt_begin = prior_bs["short_term_debt"] + prior_bs["long_term_debt"]
    issuance = a.debt_issuance[i]
    repayment = min(a.debt_repayment[i], debt_begin + issuance)
    debt_end = debt_begin + issuance - repayment
    short_share = prior_bs["short_term_debt"] / debt_begin if debt_begin else 0.0
    debt_base = (debt_begin + debt_end) / 2 if a.average_interest else debt_begin
    interest_expense = debt_base * a.cost_of_debt

    # Interest income on average cash is circular (cash -> interest -> income -> cash),
    # so it is solved by fixed-point iteration. On beginning balances one pass is exact.
    cash_begin = prior_bs["cash"]
    cash_end = cash_begin
    for _ in range(max_iterations):
        cash_base = (cash_begin + cash_end) / 2 if a.average_interest else cash_begin
        income = _income_subtotals({
            **operating, "interest_expense": interest_expense,
            "interest_income": max(cash_base, 0.0) * a.cash_yield,
        })
        income["taxes"] = max(income["ebt"], 0.0) * a.tax_rate
        income["net_income"] = income["ebt"] - income["taxes"]
        cash_flow = _cash_flow_subtotals({
            "net_income": income["net_income"], "da": income["da"], "change_in_nwc": -delta_nwc,
            "stock_compensation": revenue * a.sbc_pct[i], "other_operating": 0.0,
            "capex": -capex, "other_investing": 0.0, "net_debt_issuance": issuance - repayment,
            "dividends": -max(income["net_income"], 0.0) * a.payout_ratio[i],
            "equity_issuance": a.equity_issuance[i], "beginning_cash": cash_begin,
        })
        change = abs(cash_flow["ending_cash"] - cash_end)
        cash_end = cash_flow["ending_cash"]
        if not a.average_interest or change < tolerance * max(1.0, abs(cash_end)):
            break
    else:
        raise ConvergenceError("Average-balance interest calculation did not converge.")

    balance = _balance_subtotals({
        "cash": cash_end, "accounts_receivable": receivable, "inventory": inventory,
        "other_current_assets": prior_bs["other_current_assets"], "ppe_net": ppe,
        "other_noncurrent_assets": prior_bs["other_noncurrent_assets"],
        "accounts_payable": payable,
        "other_current_liabilities": prior_bs["other_current_liabilities"],
        "short_term_debt": debt_end * short_share,
        "long_term_debt": debt_end * (1 - short_share),
        "other_noncurrent_liabilities": prior_bs["other_noncurrent_liabilities"],
        "common_stock": prior_bs["common_stock"] + cash_flow["equity_issuance"]
        + cash_flow["stock_compensation"],
        "retained_earnings": prior_bs["retained_earnings"] + income["net_income"]
        + cash_flow["dividends"],
        "minority_interest": prior_bs["minority_interest"],
    })
    schedule = {
        "dso": a.dso[i], "dio": a.dio[i], "dpo": a.dpo[i], "nwc": nwc, "delta_nwc": delta_nwc,
        "ppe_begin": prior_bs["ppe_net"], "ppe_capex": capex, "ppe_da": income["da"],
        "ppe_end": ppe, "debt_begin": debt_begin, "debt_issuance": issuance,
        "debt_repayment": repayment, "debt_end": debt_end,
    }
    return income, balance, cash_flow, schedule


def build_three_statements(
    historicals: pd.DataFrame, assumptions: ForecastAssumptions
) -> ThreeStatementModel:
    """Build historical and projected statements.

    Args:
        historicals: Output of :func:`src.data_fetcher.clean_financials`.
        assumptions: Forecast drivers.

    Returns:
        The linked model with historical and projected years side by side.
    """
    statements = list(_historical_statements(historicals))
    historical_years = [int(year) for year in historicals.columns]
    projected_years = [historical_years[-1] + n for n in range(1, FORECAST_YEARS + 1)]
    layouts = (INCOME_LINES, BALANCE_LINES, CASH_FLOW_LINES, SCHEDULE_LINES)
    for i, year in enumerate(projected_years):
        rows = _project_year(statements[0][year - 1], statements[1][year - 1], assumptions, i)
        for n, (row, layout) in enumerate(zip(rows, layouts)):
            statements[n][year] = pd.Series(row)[[key for key, _, _ in layout]].astype(float)
    return ThreeStatementModel(*statements, historical_years, projected_years)
