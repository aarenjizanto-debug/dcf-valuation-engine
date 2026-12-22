"""Test suite: accounting identities, valuation maths, data handling, Excel export.

The Excel tests recalculate the exported workbook from its own formulas, without the
engine, and compare the results with Python cell by cell.
"""

from __future__ import annotations

import re
import sys
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data_fetcher as fetcher  # noqa: E402
from src.data_fetcher import DataFetchError, get_company_data, load_sample  # noqa: E402
from src.dcf import (  # noqa: E402
    DCFInputs, EquityBridge, diagnostics, discount_periods, gordon_terminal_value,
    value_cash_flows,
)
from src.excel_exporter import (  # noqa: E402
    BLACK, BLUE, GREEN, SHEET_ORDER, WorkbookCalculator, _Layout, build_workbook,
    export_to_bytes, export_to_file,
)
from src.sensitivity import (  # noqa: E402
    SCENARIOS, default_inputs, run_all_scenarios, run_valid_scenarios, run_valuation,
    wacc_growth_grid,
    wacc_multiple_grid,
)
from src.statements import (  # noqa: E402
    FORECAST_YEARS, build_three_statements, effective_tax_rate,
)
from src.wacc import WACCInputs, compute_wacc, relever_beta, unlever_beta  # noqa: E402

SCENARIO_NAMES = ["Bear", "Base", "Bull"]
TOLERANCE = 1e-6


@pytest.fixture(scope="module")
def company():
    return load_sample()


@pytest.fixture(scope="module")
def inputs(company):
    return default_inputs(company)


@pytest.fixture(scope="module")
def runs(company, inputs):
    return run_all_scenarios(company, inputs)


# --------------------------------------------------------------------------- #
# Three-statement integrity
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_balance_check_is_zero_every_year(runs, name):
    model = runs[name].model
    assert list(model.balance.columns) == model.historical_years + model.projected_years
    assert len(model.historical_years) == 3 and len(model.projected_years) == 5
    for year, difference in model.balance_check.items():
        assert difference == pytest.approx(0.0, abs=TOLERANCE), f"{name} FY{year}"
    assert model.is_balanced


@pytest.mark.parametrize("average_interest", [False, True])
def test_balance_holds_for_random_assumptions(company, inputs, average_interest):
    """Balancing must come from the linkages, not from convenient inputs."""
    rng = np.random.default_rng(7)
    for _ in range(100):
        draw = lambda low, high: tuple(rng.uniform(low, high, FORECAST_YEARS))  # noqa: E731
        forecast = replace(
            inputs.forecast, revenue_growth=draw(-0.4, 0.6), cogs_pct=draw(0.2, 0.9),
            sga_pct=draw(0.05, 0.4), da_pct=draw(0, 0.15), capex_pct=draw(0, 0.3),
            dso=draw(0, 120), dio=draw(0, 150), dpo=draw(0, 150), sbc_pct=draw(0, 0.1),
            payout_ratio=draw(0, 1), debt_issuance=draw(0, 5000), debt_repayment=draw(0, 9000),
            equity_issuance=draw(-3000, 3000), average_interest=average_interest,
        )
        model = build_three_statements(company.historicals, forecast)
        assert model.balance_check.abs().max() < TOLERANCE


def test_balance_check_detects_an_error(company, inputs):
    """The check is not hardwired: corrupt one balance and it must fail."""
    broken = company.historicals.copy()
    broken.loc["inventory", broken.columns[-1]] += 10
    model = build_three_statements(broken, inputs.forecast)
    assert not model.is_balanced
    assert model.balance_check.iloc[2] == pytest.approx(10)


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_cash_ppe_debt_and_equity_roll_forward(runs, name):
    model = runs[name].model
    bs, cf, inc, sch = model.balance, model.cash_flow, model.income, model.schedules
    np.testing.assert_allclose(cf.loc["ending_cash"], bs.loc["cash"], atol=TOLERANCE)
    for year in model.projected_years:
        prior = year - 1
        assert cf.loc["beginning_cash", year] == pytest.approx(bs.loc["cash", prior])
        assert bs.loc["ppe_net", year] == pytest.approx(
            bs.loc["ppe_net", prior] - cf.loc["capex", year] - inc.loc["da", year])
        debt = lambda y: bs.loc["short_term_debt", y] + bs.loc["long_term_debt", y]  # noqa: E731
        assert debt(year) == pytest.approx(debt(prior) + cf.loc["net_debt_issuance", year])
        assert bs.loc["retained_earnings", year] == pytest.approx(
            bs.loc["retained_earnings", prior] + inc.loc["net_income", year]
            + cf.loc["dividends", year])
        assert sch.loc["delta_nwc", year] == pytest.approx(
            sch.loc["nwc", year] - sch.loc["nwc", prior])


def test_working_capital_days_are_recovered(runs):
    model, forecast = runs["Base"].model, runs["Base"].forecast
    for i, year in enumerate(model.projected_years):
        bs, inc = model.balance[year], model.income[year]
        assert bs["accounts_receivable"] / inc["revenue"] * 365 == pytest.approx(forecast.dso[i])
        assert bs["inventory"] / inc["cogs"] * 365 == pytest.approx(forecast.dio[i])
        assert bs["accounts_payable"] / inc["cogs"] * 365 == pytest.approx(forecast.dpo[i])


def test_historicals_tie_to_reported_figures(runs):
    raw = pd.read_csv(fetcher.SAMPLE_PATH).set_index("line_item").iloc[:, 2:].iloc[:23]
    raw = raw.astype(float)
    model = runs["Base"].model
    for key, frame, label in (
        ("ebit", model.income, "Operating Income"), ("net_income", model.income, "Net Income"),
        ("total_assets", model.balance, "Total Assets"),
        ("total_liabilities", model.balance, "Total Liabilities Net Minority Interest"),
    ):
        np.testing.assert_allclose(frame.loc[key, model.historical_years], raw.loc[label],
                                   atol=TOLERANCE)


def test_interest_basis(company, inputs):
    beginning = build_three_statements(company.historicals, inputs.forecast)
    average = build_three_statements(
        company.historicals, replace(inputs.forecast, average_interest=True))
    first, rate = beginning.projected_years[0], inputs.forecast.cash_yield
    assert beginning.income.loc["interest_income", first] == pytest.approx(
        beginning.balance.loc["cash", first - 1] * rate)
    mean_cash = average.balance.loc["cash", [first - 1, first]].mean()
    assert average.income.loc["interest_income", first] == pytest.approx(mean_cash * rate)


def test_repayment_cannot_exceed_debt(company, inputs):
    model = build_three_statements(
        company.historicals, replace(inputs.forecast, debt_repayment=(1e6,), debt_issuance=(0,)))
    assert (model.schedules.loc["debt_end", model.projected_years] == 0).all()
    assert model.is_balanced


def test_assumption_length_is_validated(inputs):
    with pytest.raises(ValueError, match="revenue_growth"):
        replace(inputs.forecast, revenue_growth=(0.1, 0.2))


# --------------------------------------------------------------------------- #
# WACC
# --------------------------------------------------------------------------- #
def test_wacc_against_hand_calculation():
    result = compute_wacc(WACCInputs(
        risk_free_rate=0.04, equity_risk_premium=0.05, beta=1.2, pretax_cost_of_debt=0.06,
        tax_rate=0.25, market_cap=800, total_debt=200))
    assert result.cost_of_equity == pytest.approx(0.10)
    assert result.after_tax_cost_of_debt == pytest.approx(0.045)
    assert result.wacc == pytest.approx(0.8 * 0.10 + 0.2 * 0.045)  # 8.9%


def test_hamada_relevering():
    assert relever_beta(0.8, 0.25, 0.5) == pytest.approx(1.1)
    assert unlever_beta(1.1, 0.25, 0.5) == pytest.approx(0.8)
    result = compute_wacc(WACCInputs(0.04, 0.05, 9.9, 0.06, 0.25, 1000, 500, (0.7, 0.9)))
    assert result.levered_beta == pytest.approx(1.1)  # the observed beta is ignored


def test_wacc_override_and_scenario_shift():
    base = WACCInputs(0.04, 0.05, 1.0, 0.06, 0.25, 800, 200)
    assert compute_wacc(replace(base, wacc_override=0.10, scenario_delta=0.01)).wacc == (
        pytest.approx(0.11))
    with pytest.raises(ValueError):
        compute_wacc(replace(base, market_cap=0))


# --------------------------------------------------------------------------- #
# DCF
# --------------------------------------------------------------------------- #
BRIDGE = EquityBridge(300, 20, 30, 50, 10, 100)


def test_dcf_against_hand_calculation():
    flows = np.array([100.0, 110, 120, 130, 140])
    pv, gordon, multiple = value_cash_flows(flows, 200, 0.10, DCFInputs(0.02, 9, False), BRIDGE)
    expected_pv = 100 / 1.1 + 110 / 1.1**2 + 120 / 1.1**3 + 130 / 1.1**4 + 140 / 1.1**5
    assert pv == pytest.approx(expected_pv)
    assert gordon.terminal_value == pytest.approx(140 * 1.02 / 0.08)  # 1,785
    assert gordon.enterprise_value == pytest.approx(expected_pv + 1785 / 1.1**5)
    assert multiple.terminal_value == pytest.approx(1800)
    assert gordon.equity_value == pytest.approx(gordon.enterprise_value - 300 - 20 - 30 + 50)
    assert gordon.implied_price == pytest.approx(gordon.equity_value / 10)
    assert gordon.upside == pytest.approx(gordon.implied_price / 100 - 1)


@pytest.mark.parametrize("mid_year", [False, True])
def test_growing_perpetuity_identity(mid_year):
    """If flows already grow at g, the five-year DCF must equal the closed form."""
    wacc, growth = 0.09, 0.03
    flows = 100 * (1 + growth) ** np.arange(5)
    _, gordon, _ = value_cash_flows(flows, 200, wacc, DCFInputs(growth, 9, mid_year), BRIDGE)
    closed_form = 100 / (wacc - growth) * ((1 + wacc) ** 0.5 if mid_year else 1)
    assert gordon.enterprise_value == pytest.approx(closed_form)


def test_mid_year_convention():
    assert discount_periods(5, True).tolist() == [0.5, 1.5, 2.5, 3.5, 4.5]
    assert discount_periods(5, False).tolist() == [1, 2, 3, 4, 5]
    flows = np.full(5, 100.0)
    end = value_cash_flows(flows, 200, 0.1, DCFInputs(0.02, 9, False), BRIDGE)
    mid = value_cash_flows(flows, 200, 0.1, DCFInputs(0.02, 9, True), BRIDGE)
    assert mid[1].enterprise_value == pytest.approx(end[1].enterprise_value * 1.1**0.5)
    assert mid[2].pv_terminal_value == pytest.approx(end[2].pv_terminal_value)


def test_gordon_requires_wacc_above_growth():
    for growth in (0.05, 0.06):
        with pytest.raises(ValueError, match="must exceed"):
            gordon_terminal_value(100, 0.05, growth)


def test_ufcf_definition(runs, inputs):
    run = runs["Base"]
    table = run.dcf.ufcf_table
    for year in run.model.projected_years:
        inc, sch = run.model.income[year], run.model.schedules[year]
        expected = (inc["ebit"] * (1 - inputs.forecast.tax_rate) + inc["da"]
                    - sch["ppe_capex"] - sch["delta_nwc"])
        assert table.loc["ufcf", year] == pytest.approx(expected)


@pytest.mark.parametrize("mid_year", [False, True])
def test_terminal_cross_checks_are_consistent(company, inputs, mid_year):
    """Feeding each implied figure back in must reproduce the other method's EV."""
    inputs = replace(inputs, dcf=replace(inputs.dcf, mid_year=mid_year))
    base = run_valuation(company, inputs).dcf
    swapped = run_valuation(company, replace(inputs, dcf=DCFInputs(
        base.implied_perpetual_growth, base.implied_exit_multiple, mid_year))).dcf
    assert swapped.gordon.enterprise_value == pytest.approx(base.exit_multiple.enterprise_value)
    assert swapped.exit_multiple.enterprise_value == pytest.approx(base.gordon.enterprise_value)


# --------------------------------------------------------------------------- #
# Scenarios and sensitivity
# --------------------------------------------------------------------------- #
def test_scenarios_are_ordered(runs):
    for method in ("gordon", "exit_multiple"):
        prices = [getattr(runs[name].dcf, method).implied_price for name in SCENARIO_NAMES]
        assert prices == sorted(prices)


def test_scenario_shifts_are_applied(runs):
    base, bull, shift = runs["Base"], runs["Bull"], SCENARIOS["Bull"]
    year = base.model.projected_years[0]

    def margin(run):
        return run.model.income.loc["ebitda", year] / run.model.income.loc["revenue", year]

    assert margin(bull) - margin(base) == pytest.approx(shift.margin_delta)
    assert bull.forecast.revenue_growth[0] - base.forecast.revenue_growth[0] == pytest.approx(
        shift.growth_delta)
    assert bull.wacc.wacc - base.wacc.wacc == pytest.approx(shift.wacc_delta)


def test_sensitivity_grids(runs):
    result = runs["Base"].dcf
    growth, multiple = wacc_growth_grid(result), wacc_multiple_grid(result)
    assert growth.shape == multiple.shape == (5, 5)
    assert growth.iloc[2, 2] == pytest.approx(result.gordon.implied_price)
    assert multiple.iloc[2, 2] == pytest.approx(result.exit_multiple.implied_price)
    for grid in (growth, multiple):
        assert (grid.diff().iloc[1:] < 0).all().all()  # a higher WACC lowers value
        assert (grid.diff(axis=1).iloc[:, 1:] > 0).all().all()
    assert np.ptp(growth.index) == pytest.approx(0.04)
    assert np.ptp(growth.columns) == pytest.approx(0.02)
    assert np.ptp(multiple.columns) == pytest.approx(4.0)


def test_sensitivity_blanks_invalid_cells(company, inputs):
    tight = replace(inputs, wacc=replace(inputs.wacc, wacc_override=0.04))
    result = run_valuation(company, tight).dcf
    assert np.isnan(wacc_growth_grid(result).iloc[0, 4])
    assert wacc_multiple_grid(result).notna().all().all()


def test_one_invalid_scenario_does_not_block_the_others(company, inputs):
    """Base WACC 2.9% clears 2.5% growth; the Bull shift takes it below."""
    tight = replace(inputs, wacc=replace(inputs.wacc, wacc_override=0.029))
    runs, failures = run_valid_scenarios(company, tight)
    assert set(runs) == {"Bear", "Base"} and "must exceed" in failures["Bull"]
    assert_no_errors_and_checks_pass(stored_results(export_to_bytes(company, tight, "Base")))
    with pytest.raises(ValueError, match="must exceed"):
        build_workbook(company, tight, "Bull")


def test_default_capex_reaches_the_sustainable_level(company, inputs, runs):
    """Final CapEx covers D&A plus terminal growth on the asset base."""
    latest = company.historicals.iloc[:, -1]
    growth, forecast = inputs.dcf.terminal_growth, inputs.forecast
    expected = (forecast.da_pct[-1]
                + growth / (1 + growth) * latest["ppe_net"] / latest["revenue"])
    assert forecast.capex_pct[-1] == pytest.approx(expected, abs=1e-4)
    np.testing.assert_allclose(np.diff(forecast.capex_pct, 2), 0, atol=1e-12)  # straight line
    run = runs["Base"]
    assert diagnostics(run.model, run.dcf, run.wacc, 0.0425) == []


@pytest.mark.parametrize("change, message", [
    (lambda i: replace(i, forecast=replace(i.forecast, capex_pct=(0.01,))), "CapEx is below D&A"),
    (lambda i: replace(i, forecast=replace(i.forecast, capex_pct=(0.12,))), "likely understated"),
    (lambda i: replace(i, wacc=replace(i.wacc, beta=0.1)), "risk-free rate. Check the beta"),
    (lambda i: replace(i, forecast=replace(i.forecast, cost_of_debt=0.02)), "past borrowing"),
    (lambda i: replace(i, dcf=replace(i.dcf, exit_multiple=20)), "consider a lower multiple"),
])
def test_diagnostics_flag_unreasonable_inputs(company, inputs, change, message):
    run = run_valuation(company, change(inputs))
    assert any(message in note for note in diagnostics(run.model, run.dcf, run.wacc, 0.0425))


def test_implausible_tax_rates_fall_back_to_statutory(company):
    untaxed = company.historicals.copy()
    untaxed.loc["taxes"] *= 0.05
    assert effective_tax_rate(untaxed, 0.21) == 0.21
    assert effective_tax_rate(company.historicals, 0.21) == pytest.approx(0.22, abs=0.005)
    one_off = company.historicals.copy()
    one_off.loc["taxes", one_off.columns[1:]] *= 3.3  # high in two years of three
    assert effective_tax_rate(one_off, 0.21) == 0.21
    petroleum = company.historicals.copy()
    petroleum.loc["taxes"] *= 3.3
    assert effective_tax_rate(petroleum, 0.21) == pytest.approx(0.726, abs=0.01)
    petroleum.loc["taxes", petroleum.columns[-1]] *= 1.4  # Aker BP: above 90% in one year
    assert effective_tax_rate(petroleum, 0.21) == pytest.approx(0.82, abs=0.02)


# --------------------------------------------------------------------------- #
# Data ingestion (Yahoo Finance is stubbed; no network is used)
# --------------------------------------------------------------------------- #
def _stub_yfinance(info: dict, fx: float = 80.0, drop: tuple[str, ...] = (),
                   weekly: dict | None = None, income_rows: dict | None = None,
                   balance_rows: dict | None = None):
    """Fake client serving the sample company. Row overrides run from newest to oldest."""
    raw = pd.read_csv(fetcher.SAMPLE_PATH)

    def section(code):
        frame = raw[raw.statement == code].set_index("line_item").iloc[:, 1:].astype(float) * 1e6
        frame.columns = pd.to_datetime(frame.columns)
        return frame.drop(index=[d for d in drop if d in frame.index]).iloc[:, ::-1]

    income = section("IS")
    income.loc["Diluted Average Shares"], income.loc["Basic Average Shares"] = 412e6, 400e6
    balance = section("BS")
    for frame, rows in ((income, income_rows), (balance, balance_rows)):
        for name, row in (rows or {}).items():
            frame.loc[name] = row

    class Ticker:
        def __init__(self, symbol):
            self.symbol, self.info = symbol, info
            self.income_stmt, self.balance_sheet, self.cashflow = (
                income, balance, section("CF"))

        def history(self, period, interval="1d"):
            if interval == "1wk":
                return pd.DataFrame({"Close": weekly[self.symbol]})
            return pd.DataFrame({"Close": [{"^TNX": 4.4}.get(self.symbol, fx)]})

    return SimpleNamespace(Ticker=Ticker)


INFO = {"currentPrice": 168.5, "currency": "USD", "financialCurrency": "USD", "beta": 1.1,
        "marketCap": 168.5 * 400e6, "longName": "Stub Corp", "sector": "Industrials",
        "country": "United States"}


def test_live_path_matches_sample(monkeypatch, company):
    monkeypatch.setitem(sys.modules, "yfinance", _stub_yfinance(INFO))
    live = get_company_data("stub")
    assert (live.source, live.ticker, live.name) == ("live", "STUB", "Stub Corp")
    pd.testing.assert_frame_equal(live.historicals, company.historicals)
    assert live.market.risk_free_rate == pytest.approx(0.044)
    assert live.market.diluted_shares == pytest.approx(412)


def test_foreign_reporting_currency_is_converted(monkeypatch, company):
    info = INFO | {"currency": "INR"}
    monkeypatch.setitem(sys.modules, "yfinance", _stub_yfinance(info, fx=80))
    live = get_company_data("TCS.NS")
    np.testing.assert_allclose(live.historicals, company.historicals * 80)
    assert any("converted to INR" in note for note in live.warnings)
    monkeypatch.setitem(sys.modules, "yfinance", _stub_yfinance(info, fx=0.0064123))
    assert any("rate of 0.006412." in note for note in get_company_data("TM").warnings)


def test_mislabeled_statement_currency_is_not_converted(monkeypatch, company):
    """Yahoo Finance has labeled rupee statements as dollars; trailing revenue shows it."""
    revenue = company.historicals.loc["revenue"].iloc[-1] * 1e6
    info = INFO | {"currency": "INR", "totalRevenue": revenue / 80}
    monkeypatch.setitem(sys.modules, "yfinance", _stub_yfinance(info, fx=80))
    live = get_company_data("HCLTECH.NS")
    np.testing.assert_allclose(live.historicals, company.historicals)
    assert any("already in INR" in note for note in live.warnings)


@pytest.mark.parametrize("trailing, noted", [(0.7, False), (1.3, False), (10, True)])
def test_revenue_that_does_not_match_is_disclosed(monkeypatch, company, trailing, noted):
    revenue = company.historicals.loc["revenue"].iloc[-1] * 1e6
    info = INFO | {"totalRevenue": revenue * trailing}
    monkeypatch.setitem(sys.modules, "yfinance", _stub_yfinance(info))
    live = get_company_data("STUB")
    np.testing.assert_allclose(live.historicals, company.historicals)
    assert any("times the trailing figure" in note for note in live.warnings) == noted


def test_pence_quotes_become_pounds(monkeypatch, company):
    """London prices are in pence, but market cap and statements are in pounds."""
    info = INFO | {"currency": "GBp", "financialCurrency": "GBP", "currentPrice": 16850.0,
                   "fiftyTwoWeekLow": 13120.0, "targetHighPrice": 20000.0}
    monkeypatch.setitem(sys.modules, "yfinance", _stub_yfinance(info))
    live = get_company_data("VOD.L")
    assert live.currency == "GBP"
    assert any("100 GBp = 1 GBP" in note for note in live.warnings)
    assert (live.market.price, live.market.week52_low, live.market.target_high) == (
        pytest.approx((168.5, 131.2, 200.0)))
    assert live.market.diluted_shares == pytest.approx(412)
    np.testing.assert_allclose(live.historicals, company.historicals)


@pytest.mark.parametrize("average, dilution, info, expected, noted", [
    (2782, 1.04, {"impliedSharesOutstanding": 2700}, 2808, False),  # ordinary dilution
    (427, 1.002, {"impliedSharesOutstanding": 389}, 389.8, True),  # buybacks during the year
    (1186, 1.0, {"impliedSharesOutstanding": 1480}, 1480, True),  # shares issued since year end
    (25930, 1.0, {"impliedSharesOutstanding": 5186}, 5186, True),  # one ADR = five shares
    (12230, 1.0, {"impliedSharesOutstanding": 12294, "sharesOutstanding": 5888}, 12294, False),
    (12230, 1.0, {"marketCap": 12294 * 50}, 12294, False),
    (None, 1.0, {"sharesOutstanding": 400}, 400, False),
    (412, 1.03, {}, 412, True),  # no current count
])
def test_share_count_selection(average, dilution, info, expected, noted):
    notes: list[str] = []
    shares = fetcher._resolve_shares(info, 50.0, average, dilution, notes)
    assert shares == pytest.approx(expected, rel=1e-3)
    assert bool(notes) == noted


def test_missing_share_count_is_an_error():
    with pytest.raises(DataFetchError, match="Share count"):
        fetcher._resolve_shares({}, 50.0, None, 1.0, [])


@pytest.mark.parametrize("diluted, basic, basic_eps, diluted_eps, expected", [
    (3528, 3225, 1.18, 1.08, 1.094),  # both measures agree
    (2105.6, 1887.6, 12.34, 12.32, 1.0016),  # Visa: the averages cover different classes
    (105, 100, 0.10, 0.10, 1.05),  # EPS is too small to be precise
    (900, 100, np.nan, np.nan, 1.0),  # data error
    (np.nan, np.nan, np.nan, np.nan, 1.0),
])
def test_dilution(diluted, basic, basic_eps, diluted_eps, expected):
    rows = {"Diluted Average Shares": diluted, "Basic Average Shares": basic,
            "Basic EPS": basic_eps, "Diluted EPS": diluted_eps}
    income = pd.DataFrame({"2025-12-31": rows, "2024-12-31": dict.fromkeys(rows, np.nan)})
    assert fetcher._dilution(income) == pytest.approx(expected, abs=1e-3)


def test_leases_count_as_debt_when_there_are_no_borrowings(monkeypatch):
    """The combined debt line can be blank for a company that only has leases."""
    rows = {"Long Term Debt And Capital Lease Obligation": [np.nan, 9e8, 9e8, 9e8],
            "Long Term Debt": [np.nan, 7e8, 7e8, 7e8],
            "Long Term Capital Lease Obligation": [1.7e8, 2e8, 2e8, 2e8]}
    monkeypatch.setitem(sys.modules, "yfinance", _stub_yfinance(INFO, balance_rows=rows))
    live = get_company_data("SHOP")
    np.testing.assert_allclose(live.historicals.loc["long_term_debt"], [900, 900, 170])
    assert run_valuation(live, default_inputs(live)).model.is_balanced


def _price_history(beta: float, weeks: int = 260) -> dict:
    """Index prices, and a stock with a known beta plus unrelated noise."""
    rng = np.random.default_rng(3)
    dates = pd.date_range("2021-01-04", periods=weeks, freq="7D", tz="America/New_York")
    index = rng.normal(0.002, 0.02, weeks)
    stock = beta * index + rng.normal(0, 0.005, weeks)
    return {"^GSPC": pd.Series(100 * np.cumprod(1 + index), dates),
            "STUB": pd.Series(100 * np.cumprod(1 + stock), dates)}


@pytest.mark.parametrize("country, published, weeks, expected, noted", [
    ("United States", 0.3, 260, 0.3, ""),  # published figure is kept
    ("United States", None, 260, 1.2, "publishes no beta"),
    ("India", 0.02, 260, 1.2, "Yahoo Finance publishes 0.02"),
    ("India", 0.02, 50, 0.02, "too little price history"),
    ("India", None, 50, None, "1.00 is assumed"),
])
def test_beta_source(monkeypatch, country, published, weeks, expected, noted):
    info = INFO | {"beta": published, "country": country}
    monkeypatch.setitem(
        sys.modules, "yfinance", _stub_yfinance(info, weekly=_price_history(1.2, weeks)))
    live = get_company_data("STUB")
    if expected is None:
        assert live.market.beta is None
        assert default_inputs(live).wacc.beta == 1.0
    else:
        assert live.market.beta == pytest.approx(expected, abs=0.05)
    beta_notes = [note for note in live.warnings if "beta" in note.lower()]
    assert (noted in beta_notes[0]) if noted else not beta_notes


def test_unreported_interest_is_estimated_and_disclosed(monkeypatch):
    stub = _stub_yfinance(INFO, drop=("Interest Expense", "Interest Income"))
    monkeypatch.setitem(sys.modules, "yfinance", stub)
    live = get_company_data("STUB")
    forecast = default_inputs(live).forecast
    assert any("Interest expense was not reported" in note for note in live.warnings)
    assert forecast.cost_of_debt == pytest.approx(0.044 + 0.015)
    assert forecast.cash_yield == pytest.approx(0.044)


def _income_with(rows: dict) -> tuple[pd.DataFrame, list[str]]:
    """Clean the sample statements with extra income statement rows, as shares of revenue."""
    source = _stub_yfinance(INFO).Ticker("STUB")
    income = source.income_stmt
    for name, share in rows.items():
        income.loc[name] = income.loc["Total Revenue"] * share
    table, _, notes = fetcher.clean_financials(
        income, source.balance_sheet, source.cashflow, 1e-6)
    return table, notes


def test_recurring_costs_outside_operating_income_are_included(company):
    """HCLTech: Yahoo Finance books 14% of revenue as non-operating every year."""
    def operating_income(table):
        return table.loc["revenue"] - table.loc[["cogs", "sga", "rnd", "da"]].sum()

    base, revenue = operating_income(company.historicals), company.historicals.loc["revenue"]
    left_out = {"Other Non Operating Income Expenses": -0.14}
    table, notes = _income_with(left_out)
    np.testing.assert_allclose(operating_income(table), base - 0.14 * revenue)
    assert any("recurring costs of about 14%" in note for note in notes)
    # A company that publishes operating income has made that classification itself.
    table, notes = _income_with(left_out | {"Total Operating Income As Reported": 0.2})
    np.testing.assert_allclose(operating_income(table), base)
    assert not any("recurring costs" in note for note in notes)


def test_large_items_outside_operating_income_are_flagged(company):
    margin = (company.historicals.loc["revenue"]
              - company.historicals.loc[["cogs", "sga", "rnd", "da"]].sum()).iloc[-1] / 24480
    _, notes = _income_with({"Pretax Income": [margin + 0.3, 0.1, 0.1, 0.1]})
    assert any("Income outside operating income equaled" in n and "FY2025" in n for n in notes)
    assert not any("outside operating income" in note for note in _income_with({})[1])


def test_operating_cash_flow_is_rebuilt_from_free_cash_flow(company):
    """The total is missing when a company reports gross cash receipts and payments."""
    source = _stub_yfinance(INFO).Ticker("STUB")
    cash = source.cashflow
    cash.loc["Free Cash Flow"] = cash.loc["Operating Cash Flow"] + cash.loc["Capital Expenditure"]
    for dropped, noted in ((["Operating Cash Flow"], False),
                           (["Operating Cash Flow", "Free Cash Flow"], True)):
        table, _, notes = fetcher.clean_financials(
            source.income_stmt, source.balance_sheet, cash.drop(index=dropped), 1e-6)
        assert any("cash flow was not reported" in note for note in notes) == noted
        if not noted:
            np.testing.assert_allclose(table, company.historicals, atol=1e-6)


def test_net_income_difference_is_disclosed(monkeypatch):
    row = {"Net Income Including Noncontrolling Interests": [4132e6, 3712e6, 3247e6, 2837e6]}
    monkeypatch.setitem(sys.modules, "yfinance", _stub_yfinance(INFO, income_rows=row))
    note = next(n for n in get_company_data("STUB").warnings if "EBT less tax" in n)
    assert "100mm" in note  # 4,232 of continuing income against 4,132 reported


def test_redeemed_preferred_stock_is_ignored(monkeypatch):
    for latest, expected in ((np.nan, 0.0), (75e6, 75.0)):
        row = {"Preferred Stock": [latest, 500e6, 500e6, 500e6]}
        monkeypatch.setitem(sys.modules, "yfinance", _stub_yfinance(INFO, balance_rows=row))
        assert get_company_data("STUB").market.preferred_stock == pytest.approx(expected)


def test_missing_lines_still_balance(monkeypatch):
    stub = _stub_yfinance(INFO, drop=(
        "Inventory", "Cost Of Revenue", "Current Assets", "Current Liabilities",
        "Research And Development", "Interest Expense"))
    monkeypatch.setitem(sys.modules, "yfinance", stub)
    live = get_company_data("BANK")
    assert live.source == "live" and live.warnings
    assert run_valuation(live, default_inputs(live)).model.is_balanced


@pytest.mark.parametrize("module", [None, SimpleNamespace(Ticker=lambda symbol: 1 / 0)])
def test_offline_fallback_is_explicit(monkeypatch, module):
    monkeypatch.setitem(sys.modules, "yfinance", module)
    result = get_company_data("MSFT")
    assert result.source == "sample" and result.ticker == "SAMPLE"
    assert "MSFT" in result.warnings[0] and "fictional" in result.warnings[0]


def test_failure_messages_explain_what_to_do(monkeypatch):
    class YFRateLimitError(Exception):
        """Same name as the client's own exception."""

    def limited(symbol):
        raise YFRateLimitError

    empty = SimpleNamespace(income_stmt=pd.DataFrame(), balance_sheet=pd.DataFrame(),
                            cashflow=pd.DataFrame(), info={})
    for symbol, client, expected in (
            ("RELIANCE", lambda symbol: empty, "need a suffix, such as TCS.NS"),
            ("BRK.B", lambda symbol: empty, "try BRK-B"),
            ("ROG.SW", lambda symbol: empty, "Another listing"),
            ("MSFT", limited, "Try again in a few minutes")):
        monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(Ticker=client))
        assert expected in get_company_data(symbol).warnings[0]


def test_unusable_statements_raise():
    with pytest.raises(DataFetchError):
        fetcher.clean_financials(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())


# --------------------------------------------------------------------------- #
# Excel export
# --------------------------------------------------------------------------- #
def stored_results(content: bytes) -> dict[tuple[str, str], object]:
    """Results saved in the file for its formulas, which is what a preview shows."""
    formulas, results = (load_workbook(BytesIO(content), data_only=flag) for flag in (False, True))
    return {(sheet.title, cell.coordinate): results[sheet.title][cell.coordinate].value
            for sheet in formulas for row in sheet.iter_rows() for cell in row
            if cell.data_type == "f"}


def assert_workbook_matches(values, run, company):
    """Compare recalculated statements, WACC, DCF and grids with the engine."""
    hist, model, rows = len(model_years := run.model.historical_years), run.model, _Layout.rows
    columns = [chr(ord("C") + n) for n in range(hist + FORECAST_YEARS)]
    compared = 0

    def check(sheet, key, column, expected):
        nonlocal compared
        cell = (sheet, f"{column}{rows[sheet][key]}")
        if cell in values:
            assert float(values[cell]) == pytest.approx(expected, rel=1e-8, abs=1e-5), (cell, key)
            compared += 1

    for sheet, frame in (("Income Statement", model.income), ("Balance Sheet", model.balance),
                         ("Cash Flow", model.cash_flow), ("Cash Flow", model.schedules)):
        for key in frame.index.intersection(list(rows[sheet])):
            for column, year in zip(columns, model_years + model.projected_years):
                if np.isfinite(frame.loc[key, year]):
                    check(sheet, key, column, frame.loc[key, year])
    for key, expected in {
        "levered": run.wacc.levered_beta, "unlevered": run.wacc.unlevered_beta,
        "cost_of_equity": run.wacc.cost_of_equity, "computed": run.wacc.computed_wacc,
        "wacc": run.wacc.wacc,
    }.items():
        check("WACC", key, "C", expected)
    names = {"discount_period": "period", "discount_factor": "factor", "pv_ufcf": "pv",
             "tax_on_ebit": "tax"}
    for key, series in run.dcf.ufcf_table.iterrows():
        for column, expected in zip(columns, series):
            check("DCF", names.get(key, key), column, expected)
    for column, method in (("C", run.dcf.gordon), ("D", run.dcf.exit_multiple)):
        for key, expected in {
            "terminal_value": method.terminal_value, "pv_tv": method.pv_terminal_value,
            "ev": method.enterprise_value, "equity_value": method.equity_value,
            "implied_price": method.implied_price, "upside": method.upside,
        }.items():
            check("DCF", key, column, expected)
    check("DCF", "implied_multiple", "C", run.dcf.implied_exit_multiple)
    check("DCF", "implied_growth", "D", run.dcf.implied_perpetual_growth)
    for top, grid in ((12, wacc_growth_grid(run.dcf)), (21, wacc_multiple_grid(run.dcf))):
        for i in range(5):
            for j in range(5):
                actual, expected = values["Sensitivity", f"{columns[j]}{top + i}"], grid.iloc[i, j]
                if np.isnan(expected):
                    assert actual == "n.m."
                else:
                    assert actual == pytest.approx(expected, rel=1e-8)
                compared += 1
    assert compared > 450


def assert_no_errors_and_checks_pass(values):
    for cell, value in values.items():
        assert isinstance(value, (str, bool, np.bool_)) or np.isfinite(float(value)), cell
        assert value != "FAIL", cell
    assert [values["Summary", f"C{row}"] for row in range(15, 20)] == ["PASS"] * 5


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_workbook_recalculates_to_engine_values(company, inputs, runs, name):
    """Export once in Base, change only the selector cell, and compare every scenario."""
    workbook = load_workbook(BytesIO(export_to_bytes(company, inputs, "Base")))
    workbook["Assumptions"][f"C{_Layout.rows['Assumptions']['selector']}"] = name
    values = WorkbookCalculator(workbook).run()
    assert_no_errors_and_checks_pass(values)
    assert_workbook_matches(values, runs[name], company)


@pytest.mark.parametrize("case", ["end_year", "peers", "override", "average_interest", "n.m."])
def test_workbook_matches_with_other_settings(company, inputs, case):
    changed = {
        "end_year": lambda: replace(inputs, dcf=replace(inputs.dcf, mid_year=False)),
        "peers": lambda: replace(inputs, wacc=replace(
            inputs.wacc, peer_unlevered_betas=(0.8, 0.95, 1.1))),
        "override": lambda: replace(inputs, wacc=replace(inputs.wacc, wacc_override=0.095)),
        "average_interest": lambda: replace(
            inputs, forecast=replace(inputs.forecast, average_interest=True)),
        "n.m.": lambda: replace(inputs, wacc=replace(inputs.wacc, wacc_override=0.04)),
    }[case]()
    workbook = build_workbook(company, changed)
    calculator = WorkbookCalculator(workbook)
    calculator.run()
    circular = case == "average_interest"
    assert bool(calculator.circular) == bool(workbook.calculation.iterate) == circular
    values = stored_results(export_to_bytes(company, changed))
    assert_no_errors_and_checks_pass(values)
    assert_workbook_matches(values, run_valuation(company, changed), company)


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_every_formula_has_a_stored_result(company, inputs, runs, name):
    """Previews and Protected View do not calculate, so without one they show zero."""
    values = stored_results(export_to_bytes(company, inputs, name))
    assert len(values) > 700 and None not in values.values()
    assert values["Summary", "C5"] == name
    assert_no_errors_and_checks_pass(values)
    assert_workbook_matches(values, runs[name], company)


@pytest.mark.parametrize("formula, expected", [
    ("=2-3-4", -5), ("=1+2*3^2", 19), ("=(1+2)*3", 9), ("=-2^2", 4), ("=2^3^2", 64),
    ("=IF(1>2,1/0,5)", 5), ('=IF("a"="a","yes","no")', "yes"), ("=1/0", np.inf),
])
def test_calculator_follows_excel_rules(company, inputs, formula, expected):
    """Excel applies a leading minus before "^" and works through "^" from the left."""
    workbook = build_workbook(company, inputs)
    workbook["Summary"]["B60"] = formula
    assert WorkbookCalculator(workbook).run()["Summary", "B60"] == expected


@pytest.mark.parametrize("formula, error", [("=VLOOKUP(1,A1:B2,2)", KeyError),
                                            ("=50%", ValueError)])
def test_calculator_rejects_what_it_does_not_support(company, inputs, formula, error):
    workbook = build_workbook(company, inputs)
    workbook["Summary"]["B60"] = formula
    with pytest.raises(error):
        WorkbookCalculator(workbook)


def test_growth_above_wacc_fails_the_checks_without_an_error(company, inputs):
    workbook = build_workbook(company, inputs)
    workbook["Assumptions"][f"C{_Layout.rows['Assumptions']['terminal_growth']}"] = 0.12
    values = WorkbookCalculator(workbook).run()
    assert [values["Summary", f"C{row}"] for row in (15, 16, 17)] == ["PASS"] * 3
    assert [values["Summary", f"C{row}"] for row in (18, 19)] == ["FAIL"] * 2


def test_workbook_inputs_are_live(company, inputs):
    """Changing an input in the file must match changing it in the engine."""
    workbook = build_workbook(company, inputs)
    rows = _Layout.rows["Assumptions"]
    workbook["Assumptions"][f"C{rows['terminal_growth']}"] = 0.03
    workbook["Assumptions"][f"F{rows['capex_pct']}"] = 0.08
    changed = replace(
        inputs, dcf=replace(inputs.dcf, terminal_growth=0.03),
        forecast=replace(inputs.forecast, capex_pct=(0.08, *inputs.forecast.capex_pct[1:])))
    values = WorkbookCalculator(workbook).run()
    assert_workbook_matches(values, run_valuation(company, changed), company)


def test_workbook_structure_and_formatting(tmp_path, company, inputs):
    path = export_to_file(tmp_path / "model.xlsx", company, inputs, "Bull")
    workbook = load_workbook(path)
    assert workbook.sheetnames == list(SHEET_ORDER)
    formulas = 0
    for sheet in workbook:
        assert sheet.freeze_panes, sheet.title
        for row in sheet.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    formulas += 1
                    expected = GREEN if "!" in cell.value else BLACK
                    assert cell.font.color.rgb[-6:] == expected, (sheet.title, cell.coordinate)
                    assert not re.search(r"#REF!|#NAME\?|#DIV/0!", cell.value)
                elif isinstance(cell.value, (int, float)):
                    assert cell.font.color.rgb[-6:] == BLUE, (sheet.title, cell.coordinate)
    assert formulas > 700
    total = workbook["Balance Sheet"][f"C{_Layout.rows['Balance Sheet']['total_assets']}"]
    assert total.font.bold and total.border.top.style == "thin"
    assert total.border.bottom.style == "double"


def test_columns_fit_large_currencies(company):
    """Won and yen figures must not show as ####."""
    scale = 50_000
    large = replace(
        company, currency="KRW", historicals=company.historicals * scale,
        market=replace(company.market, price=company.market.price * scale))
    workbook = build_workbook(large, default_inputs(large))
    for (sheet, cell), value in WorkbookCalculator(workbook).run().items():
        column = re.match(r"[A-Z]+", cell).group()
        if not isinstance(value, (str, bool, np.bool_)):
            shown = f"{abs(float(value)):,.1f}"
            assert len(shown) + 1 <= workbook[sheet].column_dimensions[column].width, (sheet, cell)


def test_company_name_cannot_inject_a_formula(company, inputs):
    hostile = replace(company, name="=1+1", ticker="=2")
    workbook = load_workbook(BytesIO(export_to_bytes(hostile, inputs)))
    cell = workbook["Assumptions"][f"C{_Layout.rows['Assumptions']['name']}"]
    assert cell.value == "=1+1" and cell.data_type == "s"


def test_unknown_scenario_is_rejected(company, inputs):
    with pytest.raises(ValueError, match="Unknown scenario"):
        build_workbook(company, inputs, "Moon")
