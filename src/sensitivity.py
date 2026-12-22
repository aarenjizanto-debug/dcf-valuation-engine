"""Scenario runner and two-way sensitivity tables."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from src.data_fetcher import CompanyData
from src.dcf import (
    DCFInputs, DCFResult, MethodResult, build_bridge, default_dcf_inputs, run_dcf,
    value_cash_flows,
)
from src.statements import (
    ConvergenceError, ForecastAssumptions, ThreeStatementModel, build_three_statements,
    default_assumptions,
)
from src.wacc import WACCInputs, WACCResult, compute_wacc, default_wacc_inputs

WACC_STEPS: tuple[float, ...] = (-0.02, -0.01, 0.0, 0.01, 0.02)
GROWTH_STEPS: tuple[float, ...] = (-0.01, -0.005, 0.0, 0.005, 0.01)
MULTIPLE_STEPS: tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0)


@dataclass(frozen=True)
class Scenario:
    """Shifts applied to the base case, as absolute fractions (0.02 = 200 bps)."""

    name: str
    growth_delta: float = 0.0
    margin_delta: float = 0.0
    wacc_delta: float = 0.0


SCENARIOS: dict[str, Scenario] = {
    "Bear": Scenario("Bear", growth_delta=-0.03, margin_delta=-0.02, wacc_delta=0.01),
    "Base": Scenario("Base"),
    "Bull": Scenario("Bull", growth_delta=0.03, margin_delta=0.02, wacc_delta=-0.005),
}


@dataclass(frozen=True)
class ModelInputs:
    """All base-case inputs, before any scenario shift."""

    forecast: ForecastAssumptions
    wacc: WACCInputs
    dcf: DCFInputs


@dataclass(frozen=True)
class ValuationRun:
    """Outputs of one scenario."""

    scenario: Scenario
    forecast: ForecastAssumptions
    model: ThreeStatementModel
    wacc: WACCResult
    dcf: DCFResult


def default_inputs(company: CompanyData) -> ModelInputs:
    """Derive a complete set of base-case inputs for a company."""
    forecast = default_assumptions(company)
    return ModelInputs(
        forecast=forecast,
        wacc=default_wacc_inputs(company, forecast.tax_rate, forecast.cost_of_debt),
        dcf=default_dcf_inputs(company),
    )


def run_valuation(
    company: CompanyData, inputs: ModelInputs, scenario: Scenario = SCENARIOS["Base"]
) -> ValuationRun:
    """Run statements, WACC and DCF for one scenario.

    The tax rate and cost of debt in ``inputs.forecast`` are also used for WACC, so
    those two assumptions have a single source.
    """
    forecast = inputs.forecast.with_scenario(scenario.growth_delta, scenario.margin_delta)
    model = build_three_statements(company.historicals, forecast)
    wacc = compute_wacc(replace(
        inputs.wacc, tax_rate=forecast.tax_rate, pretax_cost_of_debt=forecast.cost_of_debt,
        scenario_delta=scenario.wacc_delta,
    ))
    result = run_dcf(model, forecast.tax_rate, wacc.wacc, inputs.dcf, build_bridge(company))
    return ValuationRun(scenario, forecast, model, wacc, result)


def run_all_scenarios(
    company: CompanyData, inputs: ModelInputs, scenarios: Mapping[str, Scenario] = SCENARIOS
) -> dict[str, ValuationRun]:
    """Run every scenario. Raises if any of them cannot be valued."""
    return {name: run_valuation(company, inputs, item) for name, item in scenarios.items()}


def run_valid_scenarios(
    company: CompanyData, inputs: ModelInputs, scenarios: Mapping[str, Scenario] = SCENARIOS
) -> tuple[dict[str, ValuationRun], dict[str, str]]:
    """Run every scenario, separating results from the reasons others failed.

    A shift can push WACC to or below terminal growth in one scenario while the rest
    remain valid.
    """
    runs: dict[str, ValuationRun] = {}
    failures: dict[str, str] = {}
    for name, item in scenarios.items():
        try:
            runs[name] = run_valuation(company, inputs, item)
        except (ValueError, ConvergenceError) as exc:
            failures[name] = str(exc)
    return runs, failures


def scenario_table(runs: Mapping[str, ValuationRun]) -> pd.DataFrame:
    """Compare scenarios; metrics in rows, scenarios in columns."""
    columns = {}
    for name, run in runs.items():
        revenue, final = run.model.income.loc["revenue"], run.model.projected_years[-1]
        last_actual = run.model.historical_years[-1]
        columns[name] = {
            "revenue_cagr": (revenue[final] / revenue[last_actual]) ** (1 / 5) - 1,
            "final_revenue": revenue[final],
            "final_ebitda_margin": run.model.income.loc["ebitda", final] / revenue[final],
            "final_ufcf": run.dcf.ufcf_table.loc["ufcf", final],
            "wacc": run.dcf.wacc,
            "ev_gordon": run.dcf.gordon.enterprise_value,
            "ev_exit": run.dcf.exit_multiple.enterprise_value,
            "price_gordon": run.dcf.gordon.implied_price,
            "upside_gordon": run.dcf.gordon.upside,
            "price_exit": run.dcf.exit_multiple.implied_price,
            "upside_exit": run.dcf.exit_multiple.upside,
        }
    return pd.DataFrame(columns)


def _grid(
    result: DCFResult, steps: tuple[float, ...], shift: Callable[[DCFInputs, float], DCFInputs],
    axis: Callable[[DCFInputs], float], pick: Callable[[tuple], MethodResult],
) -> pd.DataFrame:
    """Implied price for each WACC (rows) and terminal input (columns)."""
    ufcf = result.ufcf_table.loc["ufcf"].to_numpy(dtype=float)
    final_ebitda = float(result.ufcf_table.loc["ebitda"].iloc[-1])
    rows = {}
    for wacc_step in WACC_STEPS:
        wacc = result.wacc + wacc_step
        prices = {}
        for step in steps:
            inputs = shift(result.inputs, step)
            try:
                valued = value_cash_flows(ufcf, final_ebitda, wacc, inputs, result.bridge)
                prices[round(axis(inputs), 6)] = pick(valued).implied_price
            except (ValueError, ZeroDivisionError):  # WACC at or below growth
                prices[round(axis(inputs), 6)] = np.nan
        rows[round(wacc, 6)] = prices
    return pd.DataFrame(rows).T


def wacc_growth_grid(result: DCFResult) -> pd.DataFrame:
    """Gordon-method price for WACC against terminal growth."""
    return _grid(
        result, GROWTH_STEPS,
        lambda d, s: replace(d, terminal_growth=d.terminal_growth + s),
        lambda d: d.terminal_growth, lambda valued: valued[1],
    )


def wacc_multiple_grid(result: DCFResult) -> pd.DataFrame:
    """Exit-method price for WACC against exit EV/EBITDA.

    Terminal growth is irrelevant to this method, so it is set to zero to keep the
    grid valid when a low WACC would fall below the chosen growth rate.
    """
    neutral = replace(result, inputs=replace(result.inputs, terminal_growth=0.0))
    return _grid(
        neutral, MULTIPLE_STEPS,
        lambda d, s: replace(d, exit_multiple=max(d.exit_multiple + s, 0.0)),
        lambda d: d.exit_multiple, lambda valued: valued[2],
    )
