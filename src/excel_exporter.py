"""Export the model to a formatted workbook that recalculates in Excel.

Historicals and assumptions are written as values; everything else is a formula. The
scenario selector on the Assumptions tab drives the whole workbook. Row positions are
fixed by the layouts in :class:`_Layout` before anything is written, so formulas refer
to rows by key rather than by a typed row number.

Color code: blue = hardcoded input, black = same-sheet formula, green = formula that
reads another sheet.

The file also stores the result of every formula, for previews and other programs that
do not calculate.
"""

from __future__ import annotations

import operator
import re
from collections import deque
from functools import partial
from io import BytesIO
from itertools import chain
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from xml.sax.saxutils import escape
from zipfile import ZipFile

import numpy as np
from openpyxl import Workbook
from openpyxl.cell import Cell
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.data_source import AxDataSource, StrRef
from openpyxl.formatting.rule import CellIsRule, FormulaRule
from openpyxl.formula.tokenizer import Token, Tokenizer
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter, rows_from_range
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.worksheet import Worksheet

from src.data_fetcher import CompanyData
from src.sensitivity import (
    SCENARIOS, ModelInputs, Scenario, run_valid_scenarios, run_valuation,
    scenario_table,
)
from src.statements import (
    BALANCE_LINES, CASH_FLOW_LINES, FORECAST_YEARS, INCOME_LINES, build_historical_income,
)

BLUE, BLACK, GREEN = "0000FF", "000000", "008000"
FONT_NAME = "Arial"
NAVY_FILL = PatternFill("solid", fgColor="1F3864")
SECTION_FILL = PatternFill("solid", fgColor="D9E1F2")
KEY_FILL = PatternFill("solid", fgColor="FFFF00")
GOOD_FILL = PatternFill("solid", bgColor="C6EFCE")
BAD_FILL = PatternFill("solid", bgColor="FFC7CE")
THIN, DOUBLE = Side(style="thin", color="000000"), Side(style="double", color="000000")

NUMBER = '#,##0.0_);(#,##0.0);"-"_)'
PERCENT = '0.0%_);(0.0%);"-"_)'
PERCENT_2 = '0.00%_);(0.00%);"-"_)'
MULTIPLE = '0.0"x"_)'
DAYS = '0.0_)'
FACTOR = '0.0000_)'
INTEGER = '0_)'
CHECK = '0.00_);(0.00)'
SYMBOLS = {
    "USD": "$", "INR": "₹", "EUR": "€", "GBP": "£", "JPY": "¥", "KRW": "₩", "ILS": "₪",
    "CAD": "C$", "AUD": "A$", "HKD": "HK$", "SGD": "S$", "TWD": "NT$", "BRL": "R$",
}

A, IS, BS, CF, WC, DC, SE, SU = (
    "Assumptions", "Income Statement", "Balance Sheet", "Cash Flow", "WACC", "DCF",
    "Sensitivity", "Summary",
)
SHEET_ORDER = (SU, A, IS, BS, CF, WC, DC, SE)
FIRST_COL = 3  # column C holds the first year or the scalar value
HEADER_ROW = 4
MAX_PEERS = 8
MAX_ITERATIONS = 200  # for circular references, when interest uses average balances
FORMULA_CELL = re.compile(  # a formula as openpyxl saves it, with an empty result
    r'(?P<start><c r="(?P<address>\w+)"[^>]*)>(?P<formula><f>[^<]*</f>)<v(?:></v>| ?/>)')

DRIVERS = [  # (key, label, number format)
    ("revenue_growth", "Revenue Growth (base case)", PERCENT),
    ("cogs_pct", "COGS (ex. D&A) % of Revenue", PERCENT),
    ("sga_pct", "SG&A / Other OpEx (ex. D&A) % of Revenue (base case)", PERCENT),
    ("rnd_pct", "R&D (ex. D&A) % of Revenue", PERCENT),
    ("da_pct", "D&A % of Revenue", PERCENT),
    ("capex_pct", "CapEx % of Revenue", PERCENT),
    ("dso", "Days Sales Outstanding (DSO)", DAYS),
    ("dio", "Days Inventory Outstanding (DIO)", DAYS),
    ("dpo", "Days Payable Outstanding (DPO)", DAYS),
    ("sbc_pct", "Stock-Based Compensation % of Revenue", PERCENT),
    ("payout_ratio", "Dividend Payout Ratio (% of Net Income)", PERCENT),
    ("debt_issuance", "Debt Issuance (mm)", NUMBER),
    ("debt_repayment", "Debt Repayment (mm)", NUMBER),
    ("equity_issuance", "Net Equity Issuance / (Buybacks) (mm)", NUMBER),
]


def _rows(entries: list[str], start: int) -> dict[str, int]:
    """Assign consecutive rows; an empty string leaves a blank row."""
    return {key: start + offset for offset, key in enumerate(entries) if key}


class _Layout:
    """Row number for every key on every sheet."""

    rows: dict[str, dict[str, int]] = {
        A: _rows([
            "h_general", "name", "ticker", "source", "period_end", "price", "shares",
            "preferred", "", "h_scenario", "selector", "scenario_header", "growth_delta",
            "margin_delta", "wacc_delta", "", "h_capital", "risk_free", "erp", "beta_method",
            "beta", *[f"peer_{n}" for n in range(1, MAX_PEERS + 1)], "cost_of_debt",
            "tax_rate", "override_on", "override", "", "h_valuation", "terminal_growth",
            "exit_multiple", "mid_year", "cash_yield", "days", "interest_basis", "",
            "h_drivers", *[key for key, _, _ in DRIVERS], "", "h_active", "active_growth",
            "active_sga",
        ], 5),
        IS: _rows([
            *[key for key, _, _ in INCOME_LINES], "", "h_ratios", "growth", "gross_margin",
            "ebitda_margin", "ebit_margin", "net_margin", "tax_ratio",
        ], 5),
        BS: _rows([
            "h_assets", *[k for k, _, _ in BALANCE_LINES[:8]], "", "h_liabilities",
            *[k for k, _, _ in BALANCE_LINES[8:15]], "", "h_equity",
            *[k for k, _, _ in BALANCE_LINES[15:20]], "", "balance_check", "status",
        ], 5),
        CF: _rows([
            "h_cfo", *[k for k, _, _ in CASH_FLOW_LINES[:6]], "", "h_cfi",
            *[k for k, _, _ in CASH_FLOW_LINES[6:9]], "", "h_cff",
            *[k for k, _, _ in CASH_FLOW_LINES[9:13]], "",
            *[k for k, _, _ in CASH_FLOW_LINES[13:]], "cash_tie", "", "h_nwc", "dso", "dio",
            "dpo", "ar", "inventory", "ap", "nwc", "delta_nwc", "", "h_ppe", "ppe_begin",
            "ppe_capex", "ppe_da", "ppe_end", "", "h_debt", "debt_begin", "debt_issuance",
            "debt_repayment", "debt_end",
        ], 5),
        WC: _rows([
            "h_structure", "price", "shares", "market_cap", "debt", "leverage", "equity_weight",
            "debt_weight", "", "h_beta", "method", "observed", "unlevered", "levered", "",
            "h_ke", "risk_free", "erp", "cost_of_equity", "", "h_kd", "cost_of_debt", "tax",
            "after_tax", "", "h_wacc", "computed", "selected", "scenario", "wacc",
        ], 5),
        DC: _rows([
            "revenue", "ebitda", "ebit", "tax", "nopat", "da", "capex", "delta_nwc", "ufcf", "",
            "period", "factor", "pv", "", "h_terminal", "wacc", "metric", "driver",
            "terminal_value", "tv_period", "tv_factor", "pv_tv", "", "h_bridge", "sum_pv",
            "bridge_tv", "ev", "less_debt", "less_minority", "less_preferred", "plus_cash",
            "equity_value", "shares", "implied_price", "current_price", "upside", "",
            "h_checks", "tv_share", "implied_multiple", "implied_growth", "npv", "npv_check",
        ], 5),
    }


class _Writer:
    """Holds workbook state and the cell-writing helpers."""

    def __init__(
        self, company: CompanyData, inputs: ModelInputs, scenario: str,
        scenarios: Mapping[str, Scenario],
    ) -> None:
        self.company, self.inputs, self.scenario = company, inputs, scenario
        self.scenarios = scenarios
        self.h = company.historicals
        self.years = [int(year) for year in self.h.columns]
        self.n_hist = len(self.years)
        self.hist_cols = [get_column_letter(FIRST_COL + n) for n in range(self.n_hist)]
        self.proj_cols = [
            get_column_letter(FIRST_COL + self.n_hist + n) for n in range(FORECAST_YEARS)
        ]
        self.all_cols = self.hist_cols + self.proj_cols
        self.dcf_cols = [get_column_letter(FIRST_COL + n) for n in range(FORECAST_YEARS)]
        self.last_hist = self.hist_cols[-1]
        symbol = SYMBOLS.get(company.currency, f"{company.currency} ")
        self.price_format = f'"{symbol}"#,##0.00_);("{symbol}"#,##0.00)'
        # Yen, won and rupee figures need wider columns; leave room for growth in the forecast.
        assets = ["cash", "accounts_receivable", "inventory", "other_current_assets", "ppe_net",
                  "other_noncurrent_assets"]
        largest = 5 * max(self.h.loc[assets].sum().max(), self.h.loc["revenue"].max(),
                          company.market.market_cap)
        self.width = max(13, len(f"({largest:,.1f})") + 1,
                         len(f"({symbol}{5 * company.market.price:,.2f})") + 1)
        self.wb = Workbook()
        self.wb.remove(self.wb.active)
        self.sheets: dict[str, Worksheet] = {
            name: self.wb.create_sheet(name) for name in SHEET_ORDER
        }

    # -- references ------------------------------------------------------- #
    @staticmethod
    def ref(sheet: str, key: str, column: str = "C", absolute: bool = False) -> str:
        """Cross-sheet reference by row key."""
        row = _Layout.rows[sheet][key]
        cell = f"${column}${row}" if absolute else f"{column}{row}"
        return f"'{sheet}'!{cell}" if " " in sheet else f"{sheet}!{cell}"

    def a(self, key: str) -> str:
        """Absolute reference to a scalar on the Assumptions sheet."""
        return self.ref(A, key, "C", absolute=True)

    # -- cells ------------------------------------------------------------ #
    def put(
        self, sheet: str, cell: str, value: object, fmt: str | None = None, bold: bool = False,
        style: str = "line", align: str | None = None, key_input: bool = False,
    ) -> None:
        """Write a cell, choosing the font color from its content."""
        target = self.sheets[sheet][cell]
        target.value = value
        if isinstance(value, str) and value.startswith("="):
            color = GREEN if "!" in value else BLACK
        else:
            color = BLUE
        self._format(target, color, fmt, bold or style in ("subtotal", "total"), style, align)
        if key_input:
            target.fill = KEY_FILL

    @staticmethod
    def _format(
        target: Cell, color: str, fmt: str | None, bold: bool, style: str = "line",
        align: str | None = None,
    ) -> None:
        """Set the font, number format, alignment and borders of a cell."""
        target.font = Font(name=FONT_NAME, size=10, color=color, bold=bold)
        if fmt:
            target.number_format = fmt
        if align:
            target.alignment = Alignment(horizontal=align)
        if style == "subtotal":
            target.border = Border(top=THIN)
        elif style == "total":
            target.border = Border(top=THIN, bottom=DOUBLE)

    def text(
        self, sheet: str, cell: str, value: str, bold: bool = False, style: str = "line",
        italic: bool = False, align: str | None = None,
    ) -> None:
        """Write a label. Text is never interpreted as a formula."""
        target = self.sheets[sheet][cell]
        target.value = value
        target.data_type = "s"
        self._format(target, BLACK, None, bold or style in ("subtotal", "total"), style, align)
        if italic:
            target.font = Font(name=FONT_NAME, size=9, italic=True, color="595959")

    def title(self, sheet: str, heading: str, columns: int, widths: dict[str, float]) -> None:
        """Write the title block and set print options."""
        ws = self.sheets[sheet]
        ws.sheet_view.showGridLines = False
        for column in range(1, columns + 1):
            for row in (1, 2):
                ws.cell(row, column).fill = NAVY_FILL
        for row, value, size in (
            (1, f"{self.company.name} ({self.company.ticker})", 14),
            (2, f"{heading} | {self.company.currency} in millions, except per share data", 10),
        ):
            cell = ws.cell(row, 1, value)
            cell.data_type = "s"
            cell.font = Font(name=FONT_NAME, size=size, bold=row == 1, color="FFFFFF")
        for column, width in widths.items():
            ws.column_dimensions[column].width = width
        ws.page_setup.orientation = "landscape"
        ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
        ws.sheet_properties.pageSetUpPr.fitToPage = True

    def section(self, sheet: str, row: int, label: str, last_column: str) -> None:
        """Write a shaded section heading."""
        ws = self.sheets[sheet]
        for row_cells in ws[f"A{row}:{last_column}{row}"]:
            for cell in row_cells:
                cell.fill = SECTION_FILL
                cell.font = Font(name=FONT_NAME, size=10, bold=True)
        ws[f"A{row}"].value = label

    def year_header(self, sheet: str, row: int, projected_only: bool = False) -> None:
        """Write fiscal-year headings as text."""
        labels = [f"FY{year}A" for year in self.years]
        labels += [f"FY{self.years[-1] + n}E" for n in range(1, FORECAST_YEARS + 1)]
        columns = self.all_cols
        if projected_only:
            labels, columns = labels[self.n_hist:], self.dcf_cols
        for column, label in zip(columns, labels):
            self.text(sheet, f"{column}{row}", label, bold=True, align="right")
            self.sheets[sheet][f"{column}{row}"].border = Border(bottom=THIN)

    def series_widths(self) -> dict[str, float]:
        """Column widths for sheets with year columns."""
        return {"A": 54, "B": 3, **{column: self.width for column in self.all_cols}}

    # -- sheets ----------------------------------------------------------- #
    def assumptions(self) -> None:
        """Inputs, scenario selector and yearly drivers."""
        r, ws, last = _Layout.rows[A], self.sheets[A], self.all_cols[-1]
        self.title(A, "Assumptions", len(self.all_cols) + 2, self.series_widths())
        self.text(A, "A3", "Blue = input | Black = formula | Green = link to another sheet | "
                           "Yellow = main levers to change", italic=True)
        ws.freeze_panes = "C5"
        company, inputs = self.company, self.inputs
        forecast, wacc, dcf = inputs.forecast, inputs.wacc, inputs.dcf

        def scalar(key: str, label: str, value: object, fmt: str | None = None,
                   note: str = "", lever: bool = False, wide: bool = False) -> None:
            """Write one input. ``wide`` text runs across the empty cells to its right."""
            self.text(A, f"A{r[key]}", label)
            self.put(A, f"C{r[key]}", value, fmt, align="left" if wide else "right",
                     key_input=lever)
            if isinstance(value, str):  # vendor text must never become a formula
                ws[f"C{r[key]}"].data_type = "s"
            if note:
                self.text(A, f"{'E' if wide else 'D'}{r[key]}", note, italic=True)

        live = company.source == "live"
        origin = "Yahoo Finance" if live else "Bundled sample (fictional)"
        self.section(A, r["h_general"], "General", last)
        scalar("name", "Company", company.name, wide=True)
        scalar("ticker", "Ticker", company.ticker, wide=True)
        scalar("source", "Data Source", origin, wide=True)
        scalar("period_end", "Last Fiscal Period End (valuation date)", company.last_period_end,
               wide=True)
        scalar("price", "Current Share Price", company.market.price, self.price_format, origin)
        scalar("shares", "Diluted Shares Outstanding (mm)", company.market.diluted_shares,
               NUMBER, origin)
        scalar("preferred", "Preferred Stock (mm)", company.market.preferred_stock, NUMBER, origin)

        self.section(A, r["h_scenario"], "Scenario", last)
        scalar("selector", "Active Scenario", self.scenario, None,
               "Select Bear, Base or Bull; every sheet recalculates", lever=True)
        names = list(self.scenarios)
        columns = [get_column_letter(FIRST_COL + n) for n in range(len(names))]
        active = get_column_letter(FIRST_COL + len(names))
        head = r["scenario_header"]
        for column, name in zip(columns, names):
            self.text(A, f"{column}{head}", name, bold=True, align="right")
        self.text(A, f"{active}{head}", "Active", bold=True, align="right")
        labels = {"growth_delta": "Revenue Growth Shift", "margin_delta": "EBITDA Margin Shift",
                  "wacc_delta": "WACC Shift"}
        for key, label in labels.items():
            self.text(A, f"A{r[key]}", label)
            for column, name in zip(columns, names):
                self.put(A, f"{column}{r[key]}", getattr(self.scenarios[name], key), PERCENT_2)
            span = f"$C${head}:${columns[-1]}${head}"
            self.put(A, f"{active}{r[key]}",
                     f"=INDEX(C{r[key]}:{columns[-1]}{r[key]},MATCH($C${r['selector']},{span},0))",
                     PERCENT_2, bold=True)
        self.active_scenario_col = active
        validation = DataValidation(type="list", formula1=f'"{",".join(names)}"', allow_blank=False)
        toggle = DataValidation(type="list", formula1='"0,1"', allow_blank=False)
        ws.add_data_validation(validation)
        ws.add_data_validation(toggle)
        validation.add(f"C{r['selector']}")

        self.section(A, r["h_capital"], "Cost of Capital", last)
        scalar("risk_free", "Risk-Free Rate", wacc.risk_free_rate, PERCENT_2,
               "10-year government bond yield", lever=True)
        scalar("erp", "Equity Risk Premium", wacc.equity_risk_premium, PERCENT_2,
               "Planning assumption", lever=True)
        method = 2 if wacc.peer_unlevered_betas else 1
        scalar("beta_method", "Beta Method", method, INTEGER,
               "1 = observed or manual beta; 2 = relever the peer average")
        scalar("beta", "Observed / Manual Levered Beta", wacc.beta, '0.00_)', lever=True)
        peers = list(wacc.peer_unlevered_betas)
        if len(peers) > MAX_PEERS:
            raise ValueError(f"The workbook supports up to {MAX_PEERS} peer betas.")
        for n in range(1, MAX_PEERS + 1):
            scalar(f"peer_{n}", f"Peer {n} Unlevered Beta",
                   peers[n - 1] if n <= len(peers) else None, '0.00_)')
        beta_choice = DataValidation(type="list", formula1='"1,2"', allow_blank=False)
        ws.add_data_validation(beta_choice)
        beta_choice.add(f"C{r['beta_method']}")
        scalar("cost_of_debt", "Pre-Tax Cost of Debt", forecast.cost_of_debt, PERCENT_2,
               "Interest expense / total debt, or override; also drives interest expense")
        scalar("tax_rate", "Tax Rate", forecast.tax_rate, PERCENT_2,
               "Average effective rate, or override", lever=True)
        overridden = wacc.wacc_override is not None
        scalar("override_on", "Use WACC Override (1 = yes, 0 = no)", int(overridden), INTEGER)
        scalar("override", "WACC Override", wacc.wacc_override if overridden else 0.0, PERCENT_2)

        self.section(A, r["h_valuation"], "Valuation and Model Settings", last)
        scalar("terminal_growth", "Terminal Growth Rate", dcf.terminal_growth, PERCENT_2,
               lever=True)
        scalar("exit_multiple", "Exit EV / EBITDA Multiple", dcf.exit_multiple, MULTIPLE,
               lever=True)
        scalar("mid_year", "Mid-Year Convention (1 = on, 0 = off)", int(dcf.mid_year), INTEGER)
        scalar("cash_yield", "Interest Yield on Cash", forecast.cash_yield, PERCENT_2)
        scalar("days", "Days in Year", 365, INTEGER)
        scalar("interest_basis", "Interest Calculated On",
               "Average balances" if forecast.average_interest else "Beginning balances", None,
               "Fixed at export. Average balances create an intentional circular reference, "
               "solved by iterative calculation" if forecast.average_interest
               else "Fixed at export. Beginning balances avoid circular references", wide=True)
        for key in ("override_on", "mid_year"):
            toggle.add(f"C{r[key]}")

        # Yearly drivers: historical columns are links, projected columns are inputs.
        self.section(A, r["h_drivers"], "Operating Drivers", last)
        self.year_header(A, r["h_drivers"])
        is_rows = {"cogs_pct": "cogs", "sga_pct": "sga", "rnd_pct": "rnd", "da_pct": "da"}
        for key, label, fmt in DRIVERS:
            row = r[key]
            self.text(A, f"A{row}", label)
            for n, column in enumerate(self.hist_cols):
                revenue = self.ref(IS, "revenue", column)
                formula = None
                if key == "revenue_growth" and n:
                    formula = f"={self.ref(IS, 'growth', column)}"
                elif key in is_rows:
                    formula = f"={self.ref(IS, is_rows[key], column)}/{revenue}"
                elif key == "capex_pct":
                    formula = f"=-{self.ref(CF, 'capex', column)}/{revenue}"
                elif key == "sbc_pct":
                    formula = f"={self.ref(CF, 'stock_compensation', column)}/{revenue}"
                elif key in ("dso", "dio", "dpo"):
                    formula = f"={self.ref(CF, key, column)}"
                elif key == "payout_ratio":
                    income = self.ref(IS, "net_income", column)
                    formula = f"=IF({income}>0,-{self.ref(CF, 'dividends', column)}/{income},0)"
                elif key == "equity_issuance":
                    formula = f"={self.ref(CF, 'equity_issuance', column)}"
                if formula:
                    self.put(A, f"{column}{row}", formula, fmt)
            for column, value in zip(self.proj_cols, getattr(forecast, key)):
                self.put(A, f"{column}{row}", value, fmt, key_input=key == "revenue_growth")

        self.section(A, r["h_active"], "Active Drivers (after scenario shift)", last)
        self.text(A, f"A{r['active_growth']}", "Revenue Growth")
        self.text(A, f"A{r['active_sga']}", "SG&A / Other OpEx % of Revenue")
        for column in self.proj_cols:
            self.put(A, f"{column}{r['active_growth']}",
                     f"={column}{r['revenue_growth']}+${active}${r['growth_delta']}", PERCENT)
            self.put(A, f"{column}{r['active_sga']}",
                     f"={column}{r['sga_pct']}-${active}${r['margin_delta']}", PERCENT)

    def _series_sheet(
        self, sheet: str, heading: str, lines: list[tuple[str, str, str]],
        historical: Mapping[str, object], totals: Mapping[str, str],
        projected: Mapping[str, str | float], fmt: str = NUMBER,
    ) -> None:
        """Write a statement.

        Args:
            historical: Row key to historical Series, written as inputs.
            totals: Row key to a formula used in every year. ``{c}`` is the column and
                ``{key}`` a same-sheet row number.
            projected: Row key to a projection formula, or a number to write as an input.
                ``{p}`` is the prior column.
        """
        r = _Layout.rows[sheet]
        for key, label, style in lines:
            self.text(sheet, f"A{r[key]}", label, style=style)
            if style != "line":
                self._format(self.sheets[sheet][f"B{r[key]}"], BLACK, None, True, style)
            for n, column in enumerate(self.all_cols):
                prior = self.all_cols[n - 1] if n else ""
                if key in totals:
                    value: object = totals[key].format(c=column, p=prior, **r)
                elif n < self.n_hist:
                    value = float(historical[key].iloc[n])  # type: ignore[attr-defined]
                else:
                    rule = projected[key]
                    value = rule.format(c=column, p=prior, **r) if isinstance(rule, str) else rule
                self.put(sheet, f"{column}{r[key]}", value, fmt, style=style)

    def income_statement(self) -> None:
        """Income statement and margin analysis."""
        self.title(IS, "Income Statement", len(self.all_cols) + 2, self.series_widths())
        self.year_header(IS, HEADER_ROW)
        self.sheets[IS].freeze_panes = "C5"
        r, average = _Layout.rows[IS], self.inputs.forecast.average_interest
        ar = _Layout.rows[A]
        debt = f"'{CF}'!{{c}}{_Layout.rows[CF]['debt_begin']}"
        cash_row = _Layout.rows[BS]["cash"]
        cash = f"'{BS}'!{{p}}{cash_row}"
        if average:
            debt = f"AVERAGE({debt},'{CF}'!{{c}}{_Layout.rows[CF]['debt_end']})"
            cash = f"AVERAGE({cash},'{BS}'!{{c}}{cash_row})"
        self._series_sheet(
            IS, "Income Statement", INCOME_LINES, build_historical_income(self.h).T,
            totals={
                "gross_profit": "={c}{revenue}-{c}{cogs}",
                "ebitda": "={c}{gross_profit}-{c}{sga}-{c}{rnd}",
                "ebit": "={c}{ebitda}-{c}{da}",
                "ebt": "={c}{ebit}-{c}{interest_expense}+{c}{interest_income}"
                       "+{c}{other_nonoperating}",
                "net_income": "={c}{ebt}-{c}{taxes}",
            },
            projected={
                "revenue": f"={{p}}{{revenue}}*(1+{A}!{{c}}{ar['active_growth']})",
                "cogs": f"={{c}}{{revenue}}*{A}!{{c}}{ar['cogs_pct']}",
                "sga": f"={{c}}{{revenue}}*{A}!{{c}}{ar['active_sga']}",
                "rnd": f"={{c}}{{revenue}}*{A}!{{c}}{ar['rnd_pct']}",
                "da": f"={{c}}{{revenue}}*{A}!{{c}}{ar['da_pct']}",
                "interest_expense": f"={debt}*{self.a('cost_of_debt')}",
                "interest_income": f"=MAX({cash},0)*{self.a('cash_yield')}",
                "other_nonoperating": 0.0,
                "taxes": f"=MAX({{c}}{{ebt}},0)*{self.a('tax_rate')}",
            },
        )
        self.section(IS, r["h_ratios"], "Growth and Margins", self.all_cols[-1])
        ratios = {
            "growth": ("Revenue Growth", None), "gross_margin": ("Gross Margin", "gross_profit"),
            "ebitda_margin": ("EBITDA Margin", "ebitda"), "ebit_margin": ("EBIT Margin", "ebit"),
            "net_margin": ("Net Margin", "net_income"), "tax_ratio": ("Effective Tax Rate", None),
        }
        for key, (label, numerator) in ratios.items():
            self.text(IS, f"A{r[key]}", label)
            for n, column in enumerate(self.all_cols):
                if key == "growth":
                    if not n:
                        continue
                    formula = f"={column}{r['revenue']}/{self.all_cols[n - 1]}{r['revenue']}-1"
                elif key == "tax_ratio":
                    formula = f"=IF({column}{r['ebt']}>0,{column}{r['taxes']}/{column}{r['ebt']},0)"
                else:
                    formula = f"={column}{r[numerator]}/{column}{r['revenue']}"
                self.put(IS, f"{column}{r[key]}", formula, PERCENT)

    def balance_sheet(self) -> None:
        """Balance sheet with the mandatory check row."""
        self.title(BS, "Balance Sheet", len(self.all_cols) + 2, self.series_widths())
        self.year_header(BS, HEADER_ROW)
        self.sheets[BS].freeze_panes = "C5"
        r, ar, cr, ir = (_Layout.rows[name] for name in (BS, A, CF, IS))
        last = self.all_cols[-1]
        for key, label in (("h_assets", "Assets"), ("h_liabilities", "Liabilities"),
                           ("h_equity", "Equity")):
            self.section(BS, r[key], label, last)
        days = self.a("days")
        prior_debt = "({p}{short_term_debt}+{p}{long_term_debt})"
        self._series_sheet(
            BS, "Balance Sheet", BALANCE_LINES, self.h.T,
            totals={
                "total_current_assets": "=SUM({c}{cash}:{c}{other_current_assets})",
                "total_assets": "={c}{total_current_assets}+{c}{ppe_net}"
                                "+{c}{other_noncurrent_assets}",
                "total_current_liabilities": "=SUM({c}{accounts_payable}:{c}{short_term_debt})",
                "total_liabilities": "={c}{total_current_liabilities}+{c}{long_term_debt}"
                                     "+{c}{other_noncurrent_liabilities}",
                "total_equity": "=SUM({c}{common_stock}:{c}{minority_interest})",
                "total_liabilities_equity": "={c}{total_liabilities}+{c}{total_equity}",
                "balance_check": "=ROUND({c}{total_assets}-{c}{total_liabilities_equity},6)",
            },
            projected={
                "cash": f"='{CF}'!{{c}}{cr['ending_cash']}",
                "accounts_receivable":
                    f"={A}!{{c}}{ar['dso']}*'{IS}'!{{c}}{ir['revenue']}/{days}",
                "inventory": f"={A}!{{c}}{ar['dio']}*'{IS}'!{{c}}{ir['cogs']}/{days}",
                "other_current_assets": "={p}{other_current_assets}",
                "ppe_net": f"='{CF}'!{{c}}{cr['ppe_end']}",
                "other_noncurrent_assets": "={p}{other_noncurrent_assets}",
                "accounts_payable": f"={A}!{{c}}{ar['dpo']}*'{IS}'!{{c}}{ir['cogs']}/{days}",
                "other_current_liabilities": "={p}{other_current_liabilities}",
                "short_term_debt":
                    f"=IF({prior_debt}=0,0,'{CF}'!{{c}}{cr['debt_end']}"
                    f"*{{p}}{{short_term_debt}}/{prior_debt})",
                "long_term_debt": f"='{CF}'!{{c}}{cr['debt_end']}-{{c}}{{short_term_debt}}",
                "other_noncurrent_liabilities": "={p}{other_noncurrent_liabilities}",
                "common_stock": f"={{p}}{{common_stock}}+'{CF}'!{{c}}{cr['equity_issuance']}"
                                f"+'{CF}'!{{c}}{cr['stock_compensation']}",
                "retained_earnings":
                    f"={{p}}{{retained_earnings}}+'{IS}'!{{c}}{ir['net_income']}"
                    f"+'{CF}'!{{c}}{cr['dividends']}",
                "minority_interest": "={p}{minority_interest}",
            },
        )
        self.text(BS, f"A{r['status']}", "Status", bold=True)
        for column in self.all_cols:
            self.sheets[BS][f"{column}{r['balance_check']}"].number_format = CHECK
            self.put(BS, f"{column}{r['status']}",
                     f'=IF({column}{r["balance_check"]}=0,"PASS","FAIL")', bold=True, align="right")
        self._status_format(BS, f"C{r['status']}:{last}{r['status']}")

    def cash_flow(self) -> None:
        """Cash flow statement plus working capital, PP&E and debt schedules."""
        self.title(CF, "Cash Flow Statement and Schedules", len(self.all_cols) + 2,
                   self.series_widths())
        self.year_header(CF, HEADER_ROW)
        self.sheets[CF].freeze_panes = "C5"
        r, ar, br, ir = (_Layout.rows[name] for name in (CF, A, BS, IS))
        last, h = self.all_cols[-1], self.h
        for key, label in (
            ("h_cfo", "Operating Activities"), ("h_cfi", "Investing Activities"),
            ("h_cff", "Financing Activities"), ("h_nwc", "Working Capital Schedule"),
            ("h_ppe", "PP&E Roll-Forward"), ("h_debt", "Debt Roll-Forward"),
        ):
            self.section(CF, r[key], label, last)

        signed = h.copy()
        signed.loc[["change_in_nwc", "capex", "dividends"]] *= -1
        net_income = f"='{IS}'!{{c}}{ir['net_income']}"
        depreciation = f"='{IS}'!{{c}}{ir['da']}"
        self._series_sheet(
            CF, "Cash Flow", CASH_FLOW_LINES, signed.T,
            totals={
                "net_income": net_income, "da": depreciation,
                "cfo": "=SUM({c}{net_income}:{c}{other_operating})",
                "cfi": "=SUM({c}{capex}:{c}{other_investing})",
                "cff": "=SUM({c}{net_debt_issuance}:{c}{equity_issuance})",
                "net_change": "={c}{cfo}+{c}{cfi}+{c}{cff}",
                "ending_cash": "={c}{beginning_cash}+{c}{net_change}",
            },
            projected={
                "change_in_nwc": "=-{c}{delta_nwc}",
                "stock_compensation":
                    f"='{IS}'!{{c}}{ir['revenue']}*{A}!{{c}}{ar['sbc_pct']}",
                "other_operating": 0.0, "capex": "=-{c}{ppe_capex}", "other_investing": 0.0,
                "net_debt_issuance": "={c}{debt_issuance}-{c}{debt_repayment}",
                "dividends": f"=-MAX({{c}}{{net_income}},0)*{A}!{{c}}{ar['payout_ratio']}",
                "equity_issuance": f"={A}!{{c}}{ar['equity_issuance']}",
                "beginning_cash": f"='{BS}'!{{p}}{br['cash']}",
            },
        )

        labels = {
            "cash_tie": "Check: Ending Cash less Balance Sheet Cash",
            "dso": "Days Sales Outstanding (DSO)", "dio": "Days Inventory Outstanding (DIO)",
            "dpo": "Days Payable Outstanding (DPO)", "ar": "Accounts Receivable",
            "inventory": "Inventory", "ap": "Accounts Payable",
            "nwc": "Trade Net Working Capital", "delta_nwc": "Change in Net Working Capital",
            "ppe_begin": "Beginning PP&E", "ppe_capex": "Plus: CapEx", "ppe_da": "Less: D&A",
            "ppe_end": "Ending PP&E", "debt_begin": "Beginning Debt",
            "debt_issuance": "Plus: Issuance", "debt_repayment": "Less: Repayment",
            "debt_end": "Ending Debt",
        }
        subtotals = {"nwc", "ppe_end", "debt_end"}
        for key, label in labels.items():
            style = "subtotal" if key in subtotals else "line"
            self.text(CF, f"A{r[key]}", label, style=style)
        for n, c in enumerate(self.all_cols):
            prior = self.all_cols[n - 1] if n else ""
            projected = n >= self.n_hist
            is_ref = lambda key: f"'{IS}'!{c}{ir[key]}"  # noqa: E731
            bs_ref = lambda key, col=c: f"'{BS}'!{col}{br[key]}"  # noqa: E731
            days = self.a("days")
            cells: dict[str, str] = {
                "cash_tie": f"=ROUND({c}{r['ending_cash']}-{bs_ref('cash')},6)",
                "ar": f"={bs_ref('accounts_receivable')}", "inventory": f"={bs_ref('inventory')}",
                "ap": f"={bs_ref('accounts_payable')}",
                "nwc": f"={c}{r['ar']}+{c}{r['inventory']}-{c}{r['ap']}",
            }
            if n:
                cells["delta_nwc"] = f"={c}{r['nwc']}-{prior}{r['nwc']}"
            if projected:
                cells |= {
                    **{key: f"={A}!{c}{ar[key]}" for key in ("dso", "dio", "dpo")},
                    "ppe_begin": f"={bs_ref('ppe_net', prior)}",
                    "ppe_capex": f"={is_ref('revenue')}*{A}!{c}{ar['capex_pct']}",
                    "ppe_da": f"={is_ref('da')}",
                    "ppe_end": f"={c}{r['ppe_begin']}+{c}{r['ppe_capex']}-{c}{r['ppe_da']}",
                    "debt_begin": f"={bs_ref('short_term_debt', prior)}"
                                  f"+{bs_ref('long_term_debt', prior)}",
                    "debt_issuance": f"={A}!{c}{ar['debt_issuance']}",
                    "debt_repayment": f"=MIN({A}!{c}{ar['debt_repayment']},"
                                      f"{c}{r['debt_begin']}+{c}{r['debt_issuance']})",
                    "debt_end": f"={c}{r['debt_begin']}+{c}{r['debt_issuance']}"
                                f"-{c}{r['debt_repayment']}",
                }
            else:
                cells |= {
                    "dso": f"={bs_ref('accounts_receivable')}/{is_ref('revenue')}*{days}",
                    "dio": f"=IF({is_ref('cogs')}>0,{bs_ref('inventory')}"
                           f"/{is_ref('cogs')}*{days},0)",
                    "dpo": f"=IF({is_ref('cogs')}>0,{bs_ref('accounts_payable')}"
                           f"/{is_ref('cogs')}*{days},0)",
                    "ppe_end": f"={bs_ref('ppe_net')}",
                    "debt_end": f"={bs_ref('short_term_debt')}+{bs_ref('long_term_debt')}",
                }
            for key, formula in cells.items():
                fmt = {"dso": DAYS, "dio": DAYS, "dpo": DAYS, "cash_tie": CHECK}.get(key, NUMBER)
                self.put(CF, f"{c}{r[key]}", formula, fmt,
                         style="subtotal" if key in subtotals else "line")

    def wacc(self) -> None:
        """Step-by-step WACC build."""
        self.title(WC, "Weighted Average Cost of Capital", 4,
                   {"A": 46, "B": 3, "C": max(16, self.width), "D": 62})
        self.sheets[WC].freeze_panes = "C5"
        r, ar = _Layout.rows[WC], _Layout.rows[A]
        for key, label in (("h_structure", "Capital Structure"), ("h_beta", "Beta"),
                           ("h_ke", "Cost of Equity"), ("h_kd", "Cost of Debt"),
                           ("h_wacc", "WACC")):
            self.section(WC, r[key], label, "D")
        c = {key: f"C{row}" for key, row in r.items()}
        peers = f"{A}!$C${ar['peer_1']}:$C${ar[f'peer_{MAX_PEERS}']}"
        hamada = f"(1+(1-{c['tax']})*{c['leverage']})"
        rows = [
            ("price", "Share Price", f"={self.a('price')}", self.price_format, "", "line"),
            ("shares", "Diluted Shares (mm)", f"={self.a('shares')}", NUMBER, "", "line"),
            ("market_cap", "Equity Value (E)", f"={c['price']}*{c['shares']}", NUMBER,
             "Market capitalization", "subtotal"),
            ("debt", "Total Debt (D)",
             f"={self.ref(BS, 'short_term_debt', self.last_hist)}"
             f"+{self.ref(BS, 'long_term_debt', self.last_hist)}", NUMBER,
             "Book value, latest balance sheet", "line"),
            ("leverage", "Debt / Equity", f"={c['debt']}/{c['market_cap']}", PERCENT, "", "line"),
            ("equity_weight", "Equity Weight",
             f"={c['market_cap']}/({c['market_cap']}+{c['debt']})", PERCENT, "E / (D + E)", "line"),
            ("debt_weight", "Debt Weight", f"={c['debt']}/({c['market_cap']}+{c['debt']})", PERCENT,
             "D / (D + E)", "line"),
            ("method", "Beta Method", f"={self.a('beta_method')}", INTEGER,
             "1 = observed or manual; 2 = peer relevered", "line"),
            ("observed", "Observed / Manual Beta", f"={self.a('beta')}", '0.00_)', "", "line"),
            ("unlevered", "Unlevered Beta",
             f"=IF({c['method']}=2,IFERROR(AVERAGE({peers}),0),{c['observed']}/{hamada})",
             '0.00_)', "Peer average, or Hamada: Bl / [1 + (1 - T) x D/E]", "line"),
            ("levered", "Levered Beta Used",
             f"=IF({c['method']}=2,{c['unlevered']}*{hamada},{c['observed']})", '0.00_)',
             "Hamada: Bu x [1 + (1 - T) x D/E]", "subtotal"),
            ("risk_free", "Risk-Free Rate", f"={self.a('risk_free')}", PERCENT_2, "", "line"),
            ("erp", "Equity Risk Premium", f"={self.a('erp')}", PERCENT_2, "", "line"),
            ("cost_of_equity", "Cost of Equity (Ke)",
             f"={c['risk_free']}+{c['levered']}*{c['erp']}", PERCENT_2, "CAPM: Rf + Bl x ERP",
             "subtotal"),
            ("cost_of_debt", "Pre-Tax Cost of Debt (Kd)", f"={self.a('cost_of_debt')}", PERCENT_2,
             "", "line"),
            ("tax", "Tax Rate (T)", f"={self.a('tax_rate')}", PERCENT_2, "", "line"),
            ("after_tax", "After-Tax Cost of Debt", f"={c['cost_of_debt']}*(1-{c['tax']})",
             PERCENT_2, "Kd x (1 - T)", "subtotal"),
            ("computed", "Computed WACC",
             f"={c['equity_weight']}*{c['cost_of_equity']}+{c['debt_weight']}*{c['after_tax']}",
             PERCENT_2, "E/(D+E) x Ke + D/(D+E) x Kd x (1 - T)", "line"),
            ("selected", "WACC before Scenario Shift",
             f"=IF({self.a('override_on')}=1,{self.a('override')},{c['computed']})", PERCENT_2,
             "Override when switched on, otherwise computed", "line"),
            ("scenario", "Scenario Shift",
             f"={self.ref(A, 'wacc_delta', self.active_scenario_col, True)}", PERCENT_2, "",
             "line"),
            ("wacc", "WACC Used in DCF", f"={c['selected']}+{c['scenario']}", PERCENT_2, "",
             "total"),
        ]
        for key, label, formula, fmt, note, style in rows:
            self.text(WC, f"A{r[key]}", label, style=style)
            self.put(WC, c[key], formula, fmt, style=style)
            if note:
                self.text(WC, f"D{r[key]}", note, italic=True)

    def dcf(self) -> None:
        """UFCF build, terminal value, equity bridge and cross-checks."""
        self.title(DC, "Discounted Cash Flow Valuation", 7,
                   {"A": 54, "B": 3, **{column: max(15, self.width) for column in self.dcf_cols}})
        self.year_header(DC, HEADER_ROW, projected_only=True)
        self.sheets[DC].freeze_panes = "C5"
        r = _Layout.rows[DC]
        wacc = f"$C${r['wacc']}"
        lines = [
            ("revenue", "Revenue", "line", NUMBER), ("ebitda", "EBITDA", "line", NUMBER),
            ("ebit", "EBIT", "line", NUMBER), ("tax", "Less: Tax on EBIT", "line", NUMBER),
            ("nopat", "NOPAT", "subtotal", NUMBER), ("da", "Plus: D&A", "line", NUMBER),
            ("capex", "Less: CapEx", "line", NUMBER),
            ("delta_nwc", "Less: Increase in NWC", "line", NUMBER),
            ("ufcf", "Unlevered Free Cash Flow", "total", NUMBER),
            ("period", "Discount Period (years)", "line", '0.0_)'),
            ("factor", "Discount Factor", "line", FACTOR),
            ("pv", "Present Value of UFCF", "subtotal", NUMBER),
        ]
        for key, label, style, _ in lines:
            self.text(DC, f"A{r[key]}", label, style=style)
        for n, (c, source) in enumerate(zip(self.dcf_cols, self.proj_cols)):
            formulas = {
                "revenue": f"={self.ref(IS, 'revenue', source)}",
                "ebitda": f"={self.ref(IS, 'ebitda', source)}",
                "ebit": f"={self.ref(IS, 'ebit', source)}",
                "tax": f"=-MAX({c}{r['ebit']},0)*{self.a('tax_rate')}",
                "nopat": f"={c}{r['ebit']}+{c}{r['tax']}",
                "da": f"={self.ref(IS, 'da', source)}",
                "capex": f"={self.ref(CF, 'capex', source)}",
                "delta_nwc": f"={self.ref(CF, 'change_in_nwc', source)}",
                "ufcf": f"=SUM({c}{r['nopat']}:{c}{r['delta_nwc']})",
                "period": f"={self.dcf_cols[n - 1]}{r['period']}+1" if n
                else f"=1-0.5*{self.a('mid_year')}",
                "factor": f"=1/(1+{wacc})^{c}{r['period']}",
                "pv": f"={c}{r['ufcf']}*{c}{r['factor']}",
            }
            for key, _, style, fmt in lines:
                self.put(DC, f"{c}{r[key]}", formulas[key], fmt, style=style)

        first, last = self.dcf_cols[0], self.dcf_cols[-1]
        for key, label in (("h_terminal", "Terminal Value"),
                           ("h_bridge", "Enterprise to Equity Bridge"),
                           ("h_checks", "Cross-Checks")):
            self.section(DC, r[key], label, last)
        for key in ("h_terminal", "h_bridge", "h_checks"):
            for column, label in (("C", "Gordon Growth"), ("D", "Exit Multiple")):
                self.text(DC, f"{column}{r[key]}", label, bold=True, align="right")

        def pair(key: str, label: str, gordon: str | None, multiple: str | None, fmt: str,
                 style: str = "line", multiple_fmt: str | None = None) -> None:
            self.text(DC, f"A{r[key]}", label, style=style)
            if gordon:
                self.put(DC, f"C{r[key]}", gordon, fmt, style=style)
            if multiple:
                self.put(DC, f"D{r[key]}", multiple, multiple_fmt or fmt, style=style)

        def both(key: str, label: str, template: str, fmt: str, style: str = "line") -> None:
            pair(key, label, template.replace("#", "C"), template.replace("#", "D"), fmt, style)

        both("wacc", "WACC", f"={self.ref(WC, 'wacc', 'C', True)}", PERCENT_2)
        pair("metric", "Final-Year UFCF / EBITDA", f"={last}{r['ufcf']}", f"={last}{r['ebitda']}",
             NUMBER)
        pair("driver", "Terminal Growth Rate / Exit Multiple", f"={self.a('terminal_growth')}",
             f"={self.a('exit_multiple')}", PERCENT_2, multiple_fmt=MULTIPLE)
        pair("terminal_value", "Terminal Value",
             f"=C{r['metric']}*(1+C{r['driver']})/(C{r['wacc']}-C{r['driver']})",
             f"=D{r['metric']}*D{r['driver']}", NUMBER, "subtotal")
        pair("tv_period", "Discount Period (years)", f"={last}{r['period']}",
             f"=COUNT({first}{r['period']}:{last}{r['period']})", '0.0_)')
        both("tv_factor", "Discount Factor", f"=1/(1+#{r['wacc']})^#{r['tv_period']}", FACTOR)
        both("pv_tv", "Present Value of Terminal Value",
             f"=#{r['terminal_value']}*#{r['tv_factor']}", NUMBER, "subtotal")

        latest = self.last_hist
        both("sum_pv", "Sum of PV of UFCF", f"=SUM($C${r['pv']}:${last}${r['pv']})", NUMBER)
        both("bridge_tv", "Plus: PV of Terminal Value", f"=#{r['pv_tv']}", NUMBER)
        both("ev", "Enterprise Value", f"=#{r['sum_pv']}+#{r['bridge_tv']}", NUMBER, "subtotal")
        both("less_debt", "Less: Total Debt", f"=-{self.ref(WC, 'debt', 'C', True)}", NUMBER)
        both("less_minority", "Less: Minority Interest",
             f"=-{self.ref(BS, 'minority_interest', latest, True)}", NUMBER)
        both("less_preferred", "Less: Preferred Stock", f"=-{self.a('preferred')}", NUMBER)
        both("plus_cash", "Plus: Cash & Short-Term Investments",
             f"={self.ref(BS, 'cash', latest, True)}", NUMBER)
        both("equity_value", "Implied Equity Value", f"=SUM(#{r['ev']}:#{r['plus_cash']})", NUMBER,
             "subtotal")
        both("shares", "Diluted Shares (mm)", f"={self.a('shares')}", NUMBER)
        both("implied_price", "Implied Share Price", f"=#{r['equity_value']}/#{r['shares']}",
             self.price_format, "total")
        both("current_price", "Current Share Price", f"={self.a('price')}", self.price_format)
        both("upside", "Upside / (Downside)",
             f"=#{r['implied_price']}/#{r['current_price']}-1", PERCENT, "subtotal")

        both("tv_share", "Terminal Value % of Enterprise Value", f"=#{r['pv_tv']}/#{r['ev']}",
             PERCENT)
        gap = f"(D{r['tv_period']}-C{r['tv_period']})"
        equivalent = f"D{r['terminal_value']}/(1+D{r['wacc']})^{gap}"
        pair("implied_multiple", "Implied Exit EV / EBITDA Multiple",
             f"=C{r['terminal_value']}*(1+C{r['wacc']})^{gap}/D{r['metric']}",
             f"=D{r['driver']}", MULTIPLE)
        pair("implied_growth", "Implied Perpetual Growth Rate", f"=C{r['driver']}",
             f"=({equivalent}*D{r['wacc']}-C{r['metric']})/({equivalent}+C{r['metric']})",
             PERCENT_2)
        pair("npv", "Sum of PV of UFCF using NPV()",
             f"=NPV({wacc},{first}{r['ufcf']}:{last}{r['ufcf']})"
             f"*(1+{wacc})^(0.5*{self.a('mid_year')})", None, NUMBER)
        pair("npv_check", "Check: NPV() less Discount-Factor Method",
             f"=ROUND(C{r['npv']}-C{r['sum_pv']},4)", None, CHECK)

    def sensitivity(self) -> None:
        """Two live 5 x 5 price tables."""
        self.title(SE, "Sensitivity Analysis: Implied Share Price", 7,
                   {"A": 46, "B": 14, **{column: max(14, self.width) for column in self.dcf_cols}})
        ws, d = self.sheets[SE], _Layout.rows[DC]
        ws.freeze_panes = "C5"
        first, last = self.dcf_cols[0], self.dcf_cols[-1]
        inputs = [
            (5, "WACC Step", 0.01, PERCENT_2), (6, "Terminal Growth Step", 0.005, PERCENT_2),
            (7, "Exit Multiple Step", 1.0, MULTIPLE),
        ]
        self.section(SE, 4, "Table Settings", last)
        for row, label, value, fmt in inputs:
            self.text(SE, f"A{row}", label)
            self.put(SE, f"C{row}", value, fmt)
        self.text(SE, "A8", "Current Share Price")
        self.put(SE, "C8", f"={self.a('price')}", self.price_format)

        flows = f"{DC}!${first}${d['ufcf']}:${last}${d['ufcf']}"
        periods = f"{DC}!${first}${d['period']}:${last}${d['period']}"
        claims = f"SUM({DC}!$C${d['less_debt']}:$C${d['plus_cash']})"
        shares = self.ref(DC, "shares", "C", True)
        tables = (
            (10, "Perpetuity Method: WACC vs. Terminal Growth", "driver", "C", 6, PERCENT_2),
            (19, "Exit Multiple Method: WACC vs. Exit EV / EBITDA", "driver", "D", 7, MULTIPLE),
        )
        for top, heading, key, column, step_row, fmt in tables:
            self.section(SE, top, heading, last)
            axis = top + 1
            self.text(SE, f"A{axis}", "WACC down, terminal assumption across", italic=True)
            for n, target in enumerate(self.dcf_cols):
                center = self.ref(DC, key, column, True)
                self.put(SE, f"{target}{axis}", f"=MAX({center}+({n - 2})*$C${step_row},0)"
                         if column == "D" else f"={center}+({n - 2})*$C${step_row}", fmt, bold=True)
                ws[f"{target}{axis}"].border = Border(bottom=THIN)
            for n in range(5):
                row = axis + 1 + n
                self.put(SE, f"B{row}",
                         f"={self.ref(WC, 'wacc', 'C', True)}+({n - 2})*$C$5", PERCENT_2, bold=True)
                ws[f"B{row}"].border = Border(right=THIN)
                w = f"$B{row}"
                for target in self.dcf_cols:
                    x = f"{target}${axis}"
                    pv = f"SUMPRODUCT({flows}/(1+{w})^{periods})"
                    if column == "C":
                        terminal = (f"{self.ref(DC, 'metric', 'C', True)}*(1+{x})/({w}-{x})"
                                    f"/(1+{w})^{self.ref(DC, 'tv_period', 'C', True)}")
                        formula = f'=IF({w}<={x},"n.m.",({pv}+{terminal}+{claims})/{shares})'
                    else:
                        terminal = (f"{self.ref(DC, 'metric', 'D', True)}*{x}"
                                    f"/(1+{w})^{self.ref(DC, 'tv_period', 'D', True)}")
                        formula = f"=({pv}+{terminal}+{claims})/{shares}"
                    self.put(SE, f"{target}{row}", formula, self.price_format, align="right")
            ws[f"E{axis + 3}"].font = Font(name=FONT_NAME, size=10, color=GREEN, bold=True)
            area = f"{first}{axis + 1}:{last}{axis + 5}"
            corner = f"{first}{axis + 1}"
            ws.conditional_formatting.add(area, FormulaRule(
                formula=[f"AND(ISNUMBER({corner}),{corner}>=$C$8)"], fill=GOOD_FILL))
            ws.conditional_formatting.add(area, FormulaRule(
                formula=[f"AND(ISNUMBER({corner}),{corner}<$C$8)"], fill=BAD_FILL))
            self.text(SE, f"A{axis + 6}", "Check: center cell less DCF price")
            center, price = f"E{axis + 3}", self.ref(DC, "implied_price", column, True)
            self.put(SE, f"C{axis + 6}",
                     f'=IF(ISNUMBER({center}),ROUND({center}-{price},6),"n.m.")', CHECK)
        self.text(SE, "A28", "Green = above the current share price; red = below.", italic=True)

    def summary(self) -> None:
        """One-page output, integrity checks and scenario snapshot."""
        last = self.all_cols[-1]
        self.title(SU, "Valuation Summary", len(self.all_cols) + 2, self.series_widths())
        ws, d = self.sheets[SU], _Layout.rows[DC]
        ws.freeze_panes = "A4"
        self.section(SU, 4, "Valuation (active scenario, live)", last)
        self.text(SU, "C4", "Gordon Growth", bold=True, align="right")
        self.text(SU, "D4", "Exit Multiple", bold=True, align="right")
        self.text(SU, "A5", "Active Scenario")
        self.put(SU, "C5", f"={self.a('selector')}", align="right", bold=True)
        rows = [
            (6, "WACC", "wacc", PERCENT_2, "line"), (7, "Enterprise Value", "ev", NUMBER, "line"),
            (8, "Implied Equity Value", "equity_value", NUMBER, "line"),
            (9, "Implied Share Price", "implied_price", self.price_format, "total"),
            (10, "Current Share Price", "current_price", self.price_format, "line"),
            (11, "Upside / (Downside)", "upside", PERCENT, "subtotal"),
            (12, "Terminal Value % of Enterprise Value", "tv_share", PERCENT, "line"),
        ]
        for row, label, key, fmt, style in rows:
            self.text(SU, f"A{row}", label, style=style)
            for column in ("C", "D"):
                self.put(SU, f"{column}{row}", f"={self.ref(DC, key, column)}", fmt, style=style)

        self.section(SU, 14, "Integrity Checks", last)
        span = lambda sheet, key: (  # noqa: E731
            f"'{sheet}'!C{_Layout.rows[sheet][key]}:{last}{_Layout.rows[sheet][key]}")
        checks = [
            ("Balance sheet balances in every year",
             f'=IF(SUMPRODUCT(ABS({span(BS, "balance_check")}))=0,"PASS","FAIL")'),
            ("Cash flow statement ties to balance sheet cash",
             f'=IF(SUMPRODUCT(ABS({span(CF, "cash_tie")}))=0,"PASS","FAIL")'),
            ("NPV() agrees with discount factors",
             f'=IF({self.ref(DC, "npv_check")}=0,"PASS","FAIL")'),
            ("Sensitivity tables agree with DCF",
             f'=IF(AND({SE}!C17=0,{SE}!C26=0),"PASS","FAIL")'),
            ("WACC exceeds terminal growth",
             f'=IF({self.ref(DC, "wacc")}>{self.ref(DC, "driver")},"PASS","FAIL")'),
        ]
        for row, (label, formula) in enumerate(checks, 15):
            self.text(SU, f"A{row}", label)
            self.put(SU, f"C{row}", formula, bold=True, align="right")
        self._status_format(SU, "C15:C19")

        self.section(SU, 21, "Key Financials (active scenario, live)", last)
        self.year_header(SU, 21)
        financials = [
            (22, "Revenue", IS, "revenue", NUMBER), (23, "Revenue Growth", IS, "growth", PERCENT),
            (24, "EBITDA", IS, "ebitda", NUMBER),
            (25, "EBITDA Margin", IS, "ebitda_margin", PERCENT),
            (26, "Net Income", IS, "net_income", NUMBER), (27, "Ending Cash", BS, "cash", NUMBER),
        ]
        for row, label, sheet, key, fmt in financials:
            self.text(SU, f"A{row}", label)
            for n, column in enumerate(self.all_cols):
                if key == "growth" and not n:
                    continue
                self.put(SU, f"{column}{row}", f"={self.ref(sheet, key, column)}", fmt)
        self.text(SU, "A28", "Unlevered Free Cash Flow")
        for source, column in zip(self.dcf_cols, self.proj_cols):
            self.put(SU, f"{column}28", f"={self.ref(DC, 'ufcf', source)}", NUMBER)

        self.section(
            SU, 30, "Scenario Snapshot (values at export; use the selector for live results)", last)
        runs, _ = run_valid_scenarios(self.company, self.inputs, self.scenarios)
        table = scenario_table(runs)
        for n, name in enumerate(table.columns):
            self.text(SU, f"{get_column_letter(FIRST_COL + n)}31", name, bold=True, align="right")
        snapshot = [
            ("wacc", "WACC", PERCENT_2), ("revenue_cagr", "Revenue CAGR (5 years)", PERCENT),
            ("final_ebitda_margin", "Final-Year EBITDA Margin", PERCENT),
            ("price_gordon", "Implied Price: Gordon Growth", self.price_format),
            ("price_exit", "Implied Price: Exit Multiple", self.price_format),
        ]
        for row, (key, label, fmt) in enumerate(snapshot, 32):
            self.text(SU, f"A{row}", label)
            for n, name in enumerate(table.columns):
                self.put(SU, f"{get_column_letter(FIRST_COL + n)}{row}",
                         float(table.loc[key, name]), fmt)

        chart = BarChart()
        chart.type, chart.height, chart.width = "col", 8, 24
        chart.title = f"Revenue and EBITDA ({self.company.currency} mm)"
        final = FIRST_COL + len(self.all_cols) - 1
        for row in (22, 24):
            chart.add_data(Reference(ws, min_col=1, max_col=final, min_row=row),
                           from_rows=True, titles_from_data=True)
        # Column B is a blank spacer, so point each series at the year columns only.
        for series, row, color in zip(chart.series, (22, 24), ("257DE0", "F47230")):
            series.val.numRef.f = f"'{SU}'!$C${row}:${last}${row}"
            series.graphicalProperties.solidFill = color
            series.cat = AxDataSource(strRef=StrRef(f=f"'{SU}'!$C$21:${last}$21"))
        chart.roundedCorners = False
        chart.title.overlay = False
        chart.legend.position, chart.legend.overlay = "b", False
        chart.x_axis.delete = chart.y_axis.delete = False
        chart.y_axis.numFmt, chart.gapWidth = "#,##0", 60
        ws.add_chart(chart, "A38")

    def _status_format(self, sheet: str, area: str) -> None:
        """Color PASS green and FAIL red."""
        rules = self.sheets[sheet].conditional_formatting
        rules.add(area, CellIsRule(operator="equal", formula=['"PASS"'], fill=GOOD_FILL))
        rules.add(area, CellIsRule(operator="equal", formula=['"FAIL"'], fill=BAD_FILL))

    def build(self) -> Workbook:
        """Write every sheet and set calculation options."""
        self.assumptions()
        self.income_statement()
        self.balance_sheet()
        self.cash_flow()
        self.wacc()
        self.dcf()
        self.sensitivity()
        self.summary()
        self.wb.calculation.fullCalcOnLoad = True
        if self.inputs.forecast.average_interest:
            self.wb.calculation.iterate = True
            self.wb.calculation.iterateCount = MAX_ITERATIONS
            self.wb.calculation.iterateDelta = 1e-9
        self.wb.properties.title = f"{self.company.ticker} DCF Model"
        self.wb.properties.creator = "DCF Valuation Engine"
        return self.wb


# --------------------------------------------------------------------------- #
# Stored results
# --------------------------------------------------------------------------- #
Address = tuple[str, str]  # sheet name and cell, such as ("DCF", "C5")
Formula = Callable[[], Any]


def _numbers(arguments: Iterable[Any]) -> list[float]:
    """Numbers in cells and areas. Text and blanks are skipped, as in Excel."""
    items = chain.from_iterable(a.flat if isinstance(a, np.ndarray) else (a,) for a in arguments)
    return [float(item) for item in items if isinstance(item, float)]


OPERATORS: dict[str, tuple[int, Callable[[Any, Any], Any]]] = {  # precedence and function
    "=": (1, operator.eq), "<": (1, operator.lt), ">": (1, operator.gt), "<=": (1, operator.le),
    "+": (2, operator.add), "-": (2, operator.sub), "*": (3, operator.mul),
    "/": (3, operator.truediv), "^": (4, operator.pow),
}
FUNCTIONS: dict[str, Callable[..., Any]] = {
    "ABS": np.abs,
    "AND": lambda *a: all(a),
    "AVERAGE": lambda *a: np.float64(np.mean(_numbers(a) or [np.nan])),
    "COUNT": lambda *a: np.float64(len(_numbers(a))),
    "IFERROR": lambda value, other: value if np.isfinite(value) else other,
    "INDEX": lambda area, position: area.flat[position - 1],
    "ISNUMBER": lambda value: isinstance(value, float),
    "MATCH": lambda value, area, kind: list(area.flat).index(value) + 1,
    "MAX": lambda *a: np.float64(max(_numbers(a))),
    "MIN": lambda *a: np.float64(min(_numbers(a))),
    "NPV": lambda rate, *a: np.float64(
        sum(flow / (1 + rate) ** n for n, flow in enumerate(_numbers(a), 1))),
    "ROUND": lambda value, digits: np.float64(round(float(value), int(digits))),
    "SUM": lambda *a: np.float64(sum(_numbers(a))),
    "SUMPRODUCT": lambda area: np.float64(area.sum()),
}


def _apply(function: Callable[..., Any], *arguments: Formula) -> Any:
    """Evaluate the arguments, then the function."""
    return function(*(argument() for argument in arguments))


class WorkbookCalculator:
    """Computes every formula in the workbook, without using the valuation engine.

    Excel recalculates when it opens the file, but previews and Protected View only show stored
    results, and a formula without one appears as zero. Only the operators and functions listed
    above are supported; any other raises ``KeyError``.
    """

    def __init__(self, workbook: Workbook) -> None:
        self.inputs: dict[Address, Any] = {}
        self.formulas: dict[Address, Formula] = {}
        self.values: dict[Address, Any] = {}
        self.previous: dict[Address, Any] = {}
        self.active: set[Address] = set()
        self.circular: set[Address] = set()
        # Working from the statements to the Summary, column by column, keeps recursion shallow.
        for sheet in (*SHEET_ORDER[1:], SHEET_ORDER[0]):
            for cell in chain.from_iterable(workbook[sheet].iter_cols()):
                if cell.data_type == "f":
                    tokens = deque(Tokenizer(cell.value).items)
                    self.formulas[sheet, cell.coordinate] = self._parse(tokens, sheet)
                    if tokens:
                        raise ValueError(f"Unsupported formula: {cell.value}")
                elif cell.value is not None:
                    text = isinstance(cell.value, str)
                    self.inputs[sheet, cell.coordinate] = (
                        cell.value if text else np.float64(cell.value))

    def _parse(self, tokens: deque[Token], sheet: str, floor: int = 0) -> Formula:
        """Turn tokens into a callable, taking in operators that bind tighter than ``floor``."""
        token = tokens.popleft()
        if token.type == Token.FUNC:
            arguments = []
            while tokens[0].subtype != Token.CLOSE:
                if tokens[0].type == Token.SEP:
                    tokens.popleft()
                arguments.append(self._parse(tokens, sheet))
            tokens.popleft()
            if token.value == "IF(":  # evaluate only the branch that applies
                test, yes, no = arguments
                left: Formula = lambda: yes() if test() else no()  # noqa: E731
            else:
                left = partial(_apply, FUNCTIONS[token.value[:-1]], *arguments)
        elif token.type == Token.PAREN:
            left = self._parse(tokens, sheet)
            tokens.popleft()
        elif token.type == Token.OP_PRE:  # in Excel, a leading minus binds tighter than "^"
            left = partial(_apply, {"-": operator.neg}[token.value], self._parse(tokens, sheet, 9))
        elif token.subtype == Token.RANGE:
            left = self._reference(token.value, sheet)
        else:
            text = token.subtype == Token.TEXT
            constant = token.value[1:-1] if text else np.float64(token.value)
            left = lambda: constant  # noqa: E731
        while tokens and tokens[0].type == Token.OP_IN and OPERATORS[tokens[0].value][0] > floor:
            precedence, function = OPERATORS[tokens.popleft().value]
            left = partial(_apply, function, left, self._parse(tokens, sheet, precedence))
        return left

    def _reference(self, reference: str, sheet: str) -> Formula:
        """Callable for a cell or an area on this sheet or another one."""
        if "!" in reference:
            sheet, reference = reference.rsplit("!", 1)
            sheet = sheet.strip("'")
        rows = [[(sheet, cell) for cell in row] for row in rows_from_range(reference)]
        if ":" in reference:
            return lambda: np.array([[self.value(cell) for cell in row] for row in rows], object)
        return lambda: np.float64(0) if (value := self.value(rows[0][0])) is None else value

    def value(self, cell: Address) -> Any:
        """Value of one cell, or ``None`` if it is blank. Formulas are computed once per pass."""
        if cell not in self.formulas:
            return self.inputs.get(cell)
        if cell not in self.values:
            if cell in self.active:  # a circular reference uses the result of the last pass
                self.circular.add(cell)
                return self.previous.get(cell, np.float64(0))
            self.active.add(cell)
            self.values[cell] = self.formulas[cell]()
            self.active.remove(cell)
        return self.values[cell]

    def run(self) -> dict[Address, Any]:
        """Result of every formula. Circular references are repeated until they settle."""
        with np.errstate(all="ignore"):
            for _ in range(MAX_ITERATIONS):
                self.previous, self.values = self.values, {}
                for cell in self.formulas:
                    self.value(cell)
                if all(np.isclose(self.values[cell], self.previous.get(cell, 0.0), rtol=1e-13,
                                  atol=1e-9, equal_nan=True) for cell in self.circular):
                    break
        return self.values


def _store_results(workbook: BytesIO, results: Mapping[Address, Any]) -> bytes:
    """Add results to a saved workbook, because openpyxl writes formulas without them."""
    def add_result(cell: re.Match[str]) -> str:
        value = results[sheet, cell["address"]]
        if isinstance(value, str):
            kind, text = ' t="str"', escape(value)
        else:
            kind, text = ("", repr(float(value))) if np.isfinite(value) else (' t="e"', "#DIV/0!")
        return f'{cell["start"]}{kind}>{cell["formula"]}<v>{text}</v>'

    output = BytesIO()
    with ZipFile(workbook) as source, ZipFile(output, "w") as target:
        for part in source.infolist():
            content = source.read(part)
            if number := re.fullmatch(r"xl/worksheets/sheet(\d+)\.xml", part.filename):
                sheet = SHEET_ORDER[int(number[1]) - 1]
                content = FORMULA_CELL.sub(add_result, content.decode()).encode()
            target.writestr(part, content)
    return output.getvalue()


# --------------------------------------------------------------------------- #
# Public functions
# --------------------------------------------------------------------------- #
def build_workbook(
    company: CompanyData, inputs: ModelInputs, scenario: str = "Base",
    scenarios: Mapping[str, Scenario] = SCENARIOS,
) -> Workbook:
    """Build the workbook with ``scenario`` preselected.

    Args:
        company: Cleaned company data.
        inputs: Base-case inputs. Scenario shifts are applied by workbook formulas.
        scenario: Name of the scenario to preselect.
        scenarios: Scenario definitions written to the Assumptions tab.
    """
    if scenario not in scenarios:
        raise ValueError(f"Unknown scenario: {scenario}")
    run_valuation(company, inputs, scenarios[scenario])  # refuse to export an invalid case
    return _Writer(company, inputs, scenario, scenarios).build()


def export_to_bytes(
    company: CompanyData, inputs: ModelInputs, scenario: str = "Base",
    scenarios: Mapping[str, Scenario] = SCENARIOS,
) -> bytes:
    """Return the workbook as bytes, ready for a download button."""
    workbook, buffer = build_workbook(company, inputs, scenario, scenarios), BytesIO()
    workbook.save(buffer)
    return _store_results(buffer, WorkbookCalculator(workbook).run())


def export_to_file(
    path: Path | str, company: CompanyData, inputs: ModelInputs, scenario: str = "Base",
    scenarios: Mapping[str, Scenario] = SCENARIOS,
) -> Path:
    """Write the workbook to disk and return its path."""
    target = Path(path)
    target.write_bytes(export_to_bytes(company, inputs, scenario, scenarios))
    return target
