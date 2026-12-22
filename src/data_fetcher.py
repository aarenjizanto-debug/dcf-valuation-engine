"""Data ingestion: Yahoo Finance first, bundled CSV as the fallback.

Both sources go through :func:`clean_financials`, which maps vendor line items to
the condensed line items used by the model. Totals are taken as reported and the
"other" lines are derived as ``subtotal - identified items``, so the historical
balance sheet ties to the filing rather than to a hidden plug. If the reported
totals themselves do not balance, the gap is surfaced as a warning.

All monetary values are in millions of the quote currency.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_company.csv"
SAMPLE_TICKER = "SAMPLE"
MILLION = 1e6
MAX_HISTORICAL_YEARS = 3
MIN_HISTORICAL_YEARS = 2

#: Condensed line items every historical data set must provide.
#: Costs, CapEx and dividends are positive numbers; cash-flow "other" lines are signed.
HISTORICAL_LINES: tuple[str, ...] = (
    # income statement
    "revenue", "cogs", "sga", "rnd", "da",
    "interest_expense", "interest_income", "other_nonoperating", "taxes",
    # balance sheet
    "cash", "accounts_receivable", "inventory", "other_current_assets", "ppe_net",
    "other_noncurrent_assets", "accounts_payable", "other_current_liabilities",
    "short_term_debt", "long_term_debt", "other_noncurrent_liabilities",
    "minority_interest", "common_stock", "retained_earnings",
    # cash flow
    "change_in_nwc", "stock_compensation", "other_operating", "capex",
    "other_investing", "net_debt_issuance", "dividends", "equity_issuance",
    "beginning_cash",
)


class DataFetchError(RuntimeError):
    """Raised when a live data set cannot be retrieved or is unusable."""


@dataclass(frozen=True)
class CurrencyDefaults:
    """Starting-point market parameters for a quote currency (all editable)."""

    risk_free_rate: float
    equity_risk_premium: float
    statutory_tax_rate: float
    terminal_growth: float


#: Static planning defaults, not live quotes. The USD risk-free rate is replaced by
#: the live 10-year Treasury yield when Yahoo Finance is reachable.
CURRENCY_DEFAULTS: dict[str, CurrencyDefaults] = {
    "USD": CurrencyDefaults(0.0425, 0.0475, 0.21, 0.025),
    "INR": CurrencyDefaults(0.0675, 0.0700, 0.2517, 0.045),
}

#: Quote currencies that are one hundredth of the main unit. Prices are converted to the
#: main unit so that they match market capitalization and the statements.
MINOR_UNITS = {"GBp": "GBP", "GBX": "GBP", "ZAc": "ZAR", "ILA": "ILS"}

#: Home-market index for each quote currency, used to calculate beta.
BENCHMARKS: dict[str, tuple[str, str]] = {
    "USD": ("^GSPC", "S&P 500"), "INR": ("^NSEI", "NIFTY 50"), "GBP": ("^FTSE", "FTSE 100"),
    "EUR": ("^STOXX50E", "EURO STOXX 50"), "JPY": ("^N225", "Nikkei 225"),
    "KRW": ("^KS11", "KOSPI"), "CAD": ("^GSPTSE", "S&P/TSX Composite"),
    "AUD": ("^AXJO", "S&P/ASX 200"), "HKD": ("^HSI", "Hang Seng"), "CHF": ("^SSMI", "SMI"),
    "CNY": ("000001.SS", "SSE Composite"), "TWD": ("^TWII", "TAIEX"),
    "SGD": ("^STI", "Straits Times Index"), "SEK": ("^OMX", "OMX Stockholm 30"),
    "DKK": ("^OMXC25", "OMX Copenhagen 25"), "NOK": ("OSEBX.OL", "Oslo Børs Benchmark"),
    "BRL": ("^BVSP", "Ibovespa"), "MXN": ("^MXX", "S&P/BMV IPC"),
    "ZAR": ("^J203.JO", "FTSE/JSE All Share"), "ILS": ("^TA125.TA", "TA-125"),
    "IDR": ("^JKSE", "IDX Composite"), "MYR": ("^KLSE", "FTSE Bursa Malaysia KLCI"),
    "NZD": ("^NZ50", "S&P/NZX 50"), "TRY": ("XU100.IS", "BIST 100"),
}
MIN_BETA_WEEKS = 104
#: A higher ratio of diluted to basic shares is treated as a data error.
MAX_DILUTION = 1.25
#: Annual and trailing revenue further apart than this are not in the same currency or period.
MAX_REVENUE_RATIO = 3.0
#: Share of revenue at which a yearly cost outside operating income counts as an operating cost.
RECURRING_COST = 0.05
#: Share of revenue at which items outside operating income are pointed out.
LARGE_NONOPERATING = 0.10


@dataclass(frozen=True)
class MarketData:
    """Market inputs. ``diluted_shares`` is in millions; prices are per share."""

    price: float
    diluted_shares: float
    beta: float | None = None
    preferred_stock: float = 0.0
    risk_free_rate: float | None = None
    week52_low: float | None = None
    week52_high: float | None = None
    target_low: float | None = None
    target_high: float | None = None

    @property
    def market_cap(self) -> float:
        """Equity market value in millions."""
        return self.price * self.diluted_shares


@dataclass(frozen=True)
class CompanyData:
    """Cleaned company data set consumed by the model."""

    ticker: str
    name: str
    currency: str
    sector: str
    historicals: pd.DataFrame
    market: MarketData
    source: str  # "live" or "sample"
    last_period_end: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def defaults(self) -> CurrencyDefaults:
        """Market parameter defaults for the quote currency."""
        return CURRENCY_DEFAULTS.get(self.currency, CURRENCY_DEFAULTS["USD"])


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def _pick(frame: pd.DataFrame, names: Sequence[str]) -> pd.Series:
    """Coalesce the first available value per period across candidate row names."""
    result = pd.Series(np.nan, index=frame.columns, dtype=float)
    for name in names:
        if name in frame.index:
            row = frame.loc[name]
            if isinstance(row, pd.DataFrame):  # duplicated label
                row = row.iloc[0]
            result = result.fillna(pd.to_numeric(row, errors="coerce"))
    return result


def _latest(row: pd.Series) -> float | None:
    """Most recent value in a row, skipping missing periods."""
    values = row.dropna()
    if values.empty:
        return None
    values.index = pd.to_datetime(values.index)
    return float(values.sort_index().iloc[-1])


def _strip_da(costs: Mapping[str, pd.Series], da: pd.Series) -> dict[str, pd.Series]:
    """Remove embedded D&A from functional costs, pro rata to positive cost lines.

    Filers include D&A within COGS, SG&A and R&D. Stripping it out lets D&A sit on
    its own line while EBIT still equals operating income from the source.
    """
    weights = {key: value.clip(lower=0) for key, value in costs.items()}
    total = sum(weights.values()).replace(0, np.nan)
    return {key: costs[key] - da * (weights[key] / total).fillna(0) for key in costs}


def clean_financials(
    income: pd.DataFrame, balance: pd.DataFrame, cashflow: pd.DataFrame, scale: float = 1.0
) -> tuple[pd.DataFrame, str, list[str]]:
    """Map vendor statements to the condensed historical data set.

    Args:
        income: Income statement, line items by period.
        balance: Balance sheet, line items by period.
        cashflow: Cash flow statement, line items by period.
        scale: Multiplier applied to every value (for example ``1e-6``).

    Returns:
        Tuple of (historicals indexed by :data:`HISTORICAL_LINES` with integer
        fiscal-year columns, last period end, warnings).

    Raises:
        DataFetchError: If fewer than two usable fiscal years are available.
    """
    notes: list[str] = []
    if income.empty or balance.empty:
        raise DataFetchError("Income statement or balance sheet is empty.")

    frames = []
    for raw in (income, balance, cashflow):
        frame = raw.copy()
        frame.columns = pd.to_datetime(frame.columns)
        frames.append(frame.sort_index(axis=1))
    inc, bal, cfs = frames

    usable = [
        period for period in inc.columns.intersection(bal.columns)
        if pd.notna(_pick(inc, ["Total Revenue", "Operating Revenue"]).get(period))
        and pd.notna(_pick(bal, ["Total Assets"]).get(period))
    ]
    periods = pd.DatetimeIndex(usable)
    periods = periods[~pd.Index(periods.year).duplicated(keep="last")]
    if len(periods) < MIN_HISTORICAL_YEARS:
        raise DataFetchError(f"Only {len(periods)} usable fiscal year(s) of statements.")

    inc, bal, cfs = (frame.reindex(columns=periods) * scale for frame in (inc, bal, cfs))

    def opt(frame: pd.DataFrame, *names: str) -> pd.Series:
        return _pick(frame, names).fillna(0.0)

    def debt(term: str) -> pd.Series:
        # The combined line can be blank when a company has leases but no borrowings.
        parts = opt(bal, f"{term} Debt") + opt(bal, f"{term} Capital Lease Obligation")
        return _pick(bal, [f"{term} Debt And Capital Lease Obligation"]).fillna(parts)

    out: dict[str, pd.Series] = {}

    # Income statement -------------------------------------------------------
    revenue = _pick(inc, ["Total Revenue", "Operating Revenue"])
    da_raw = _pick(
        cfs, ["Depreciation And Amortization", "Depreciation Amortization Depletion"]
    ).fillna(_pick(inc, ["Reconciled Depreciation"]))
    if da_raw.isna().any():
        notes.append("D&A was not reported for every year; missing years are set to zero.")
    da = da_raw.fillna(0.0)
    interest_raw = _pick(inc, ["Interest Expense", "Interest Expense Non Operating"])
    interest_expense = interest_raw.fillna(0.0).abs()
    interest_income = opt(inc, "Interest Income", "Interest Income Non Operating")
    ebit = _pick(inc, ["Operating Income", "Total Operating Income As Reported", "EBIT"])
    pretax = _pick(inc, ["Pretax Income"]).fillna(ebit - interest_expense + interest_income)
    ebit = ebit.fillna(pretax + interest_expense - interest_income)
    if ebit.isna().any():
        raise DataFetchError("Operating income is not available.")
    # For companies that publish no operating income, Yahoo Finance derives one and can leave
    # ordinary costs out of it. A large cost there in every year belongs with operating costs.
    left_out = opt(inc, "Other Non Operating Income Expenses")
    share = (left_out / revenue).iloc[-MAX_HISTORICAL_YEARS:]
    if _pick(inc, ["Total Operating Income As Reported"]).isna().all() and (
            share.max() < -RECURRING_COST):
        ebit = ebit + left_out
        notes.append(
            f"Yahoo Finance leaves recurring costs of about {-share.mean():.0%} of revenue out of "
            "operating income. They are included in operating costs here."
        )

    rnd = opt(inc, "Research And Development")
    cogs_raw = _pick(inc, ["Cost Of Revenue", "Reconciled Cost Of Revenue"])
    reported_sga = opt(inc, "Selling General And Administration")
    if cogs_raw.isna().any():
        notes.append(
            "Cost of revenue was not reported for every year; it is derived as total "
            "operating costs less R&D and SG&A."
        )
    cogs = cogs_raw.fillna(revenue - ebit - rnd - reported_sga)
    costs = _strip_da({"cogs": cogs, "rnd": rnd, "sga": revenue - cogs - rnd - ebit}, da)

    out.update(revenue=revenue, da=da, **costs)
    out["interest_expense"] = interest_expense
    out["interest_income"] = interest_income
    out["other_nonoperating"] = pretax - ebit + interest_expense - interest_income
    out["taxes"] = opt(inc, "Tax Provision")
    share = (out["other_nonoperating"] / revenue).iloc[-MAX_HISTORICAL_YEARS:]
    largest = share.abs().idxmax()
    if abs(share[largest]) > LARGE_NONOPERATING:
        notes.append(
            f"{'Income' if share[largest] > 0 else 'Costs'} outside operating income equaled "
            f"{abs(share[largest]):.0%} of revenue in FY{largest.year}. The forecast leaves such "
            "items out. Check the company's filings in case they are misclassified."
        )

    # Balance sheet ----------------------------------------------------------
    total_assets = _pick(bal, ["Total Assets"])
    cash = opt(
        bal, "Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"
    )
    receivables = opt(bal, "Accounts Receivable", "Receivables")
    inventory = opt(bal, "Inventory")
    ppe = opt(bal, "Net PPE")
    current_assets = _pick(bal, ["Current Assets"])
    payables = opt(bal, "Accounts Payable", "Payables")
    st_debt, lt_debt = debt("Current"), debt("Long Term")
    if pd.isna(interest_raw.iloc[-1]) and st_debt.iloc[-1] + lt_debt.iloc[-1] > 0:
        notes.append(
            f"Interest expense was not reported separately for FY{periods[-1].year}, so the "
            "default cost of debt is an estimate."
        )
    current_liabilities = _pick(bal, ["Current Liabilities"])
    if current_assets.isna().any() or current_liabilities.isna().any():
        notes.append(
            "No classified balance sheet (common for banks and insurers); unidentified "
            "items are shown as non-current."
        )
    current_assets = current_assets.fillna(cash + receivables + inventory)
    current_liabilities = current_liabilities.fillna(payables + st_debt)

    minority = opt(bal, "Minority Interest")
    equity = _pick(bal, ["Stockholders Equity", "Common Stock Equity"])
    if equity.isna().any():
        raise DataFetchError("Shareholders' equity is not available.")
    liabilities = _pick(bal, ["Total Liabilities Net Minority Interest"]).fillna(
        total_assets - equity - minority
    )
    gap = total_assets - liabilities - equity - minority
    if (gap.abs() > 1e-4 * total_assets).any():
        notes.append(
            "Reported totals do not balance by up to "
            f"{gap.abs().max():,.1f}mm; the gap is included in other non-current liabilities."
        )
    retained = opt(bal, "Retained Earnings")

    out.update(
        cash=cash, accounts_receivable=receivables, inventory=inventory,
        other_current_assets=current_assets - cash - receivables - inventory,
        ppe_net=ppe, other_noncurrent_assets=total_assets - current_assets - ppe,
        accounts_payable=payables,
        other_current_liabilities=current_liabilities - payables - st_debt,
        short_term_debt=st_debt, long_term_debt=lt_debt,
        other_noncurrent_liabilities=liabilities + gap - current_liabilities - lt_debt,
        minority_interest=minority, common_stock=equity - retained, retained_earnings=retained,
    )

    # Cash flow --------------------------------------------------------------
    net_income = pretax - out["taxes"]
    reported_income = _pick(
        inc, ["Net Income Including Noncontrolling Interests", "Net Income Continuous Operations"]
    ).iloc[-MAX_HISTORICAL_YEARS:]
    difference = (reported_income - net_income.iloc[-MAX_HISTORICAL_YEARS:]).abs()
    if (difference > 0.01 * reported_income.abs()).any():
        notes.append(
            "Net income is shown as EBT less tax. It differs from the reported figure by up to "
            f"{difference.max():,.0f}mm, usually because of discontinued operations or associates."
        )
    capex = opt(cfs, "Capital Expenditure", "Purchase Of PPE").abs()
    change_in_nwc = -opt(cfs, "Change In Working Capital")
    sbc = opt(cfs, "Stock Based Compensation")
    cfo = _pick(cfs, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
    # The total is missing for companies that report gross cash receipts and payments.
    cfo = cfo.fillna(_pick(cfs, ["Free Cash Flow"]) - _pick(cfs, ["Capital Expenditure"]))
    if cfo.iloc[-MAX_HISTORICAL_YEARS:].isna().any():
        notes.append("Operating cash flow was not reported for every year; it is estimated.")
    cfo = cfo.fillna(net_income + da - change_in_nwc + sbc)
    debt_flow = opt(cfs, "Net Issuance Payments Of Debt")
    dividends = opt(cfs, "Cash Dividends Paid", "Common Stock Dividend Paid").abs()
    equity_flow = _pick(cfs, ["Net Common Stock Issuance"]).fillna(
        opt(cfs, "Issuance Of Capital Stock") + opt(cfs, "Repurchase Of Capital Stock")
    )
    opening = cash.shift(1)
    opening = opening.fillna(
        cash - opt(cfs, "Changes In Cash", "Change In Cash Supplemental As Reported"))
    out.update(
        change_in_nwc=change_in_nwc, stock_compensation=sbc,
        other_operating=cfo - net_income - da + change_in_nwc - sbc,
        capex=capex, net_debt_issuance=debt_flow, dividends=dividends,
        equity_issuance=equity_flow, beginning_cash=opening,
        # Everything else that moved cash and short-term investments in the year.
        other_investing=(cash - opening) - (cfo - capex + debt_flow - dividends + equity_flow),
    )

    table = pd.DataFrame(out).T.loc[list(HISTORICAL_LINES)].astype(float)
    table.columns = [int(period.year) for period in periods]
    table = table.iloc[:, -MAX_HISTORICAL_YEARS:]
    if table.shape[1] < MAX_HISTORICAL_YEARS:
        notes.append(f"Only {table.shape[1]} fiscal years of history were available.")
    if (table.loc["revenue"] <= 0).any():
        raise DataFetchError("Revenue is zero or negative in at least one year.")
    return table, periods[-1].strftime("%Y-%m-%d"), notes


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
def _number(value: Any) -> float | None:
    """Return a finite float or ``None``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _last_close(yf: Any, symbol: str) -> float | None:
    """Latest close for a symbol, or ``None`` when unavailable."""
    try:
        history = yf.Ticker(symbol).history(period="5d")
        return _number(history["Close"].dropna().iloc[-1])
    except Exception as exc:  # network and parsing errors vary by yfinance version
        LOGGER.info("No quote for %s: %s", symbol, exc)
        return None


def _fx_rate(yf: Any, source: str, target: str) -> float:
    """Units of ``target`` per unit of ``source``."""
    if source == target:
        return 1.0
    rate = _last_close(yf, f"{source}{target}=X")
    if rate is None:
        raise DataFetchError(f"No {source}/{target} exchange rate available.")
    return rate


def _statement_rate(
    yf: Any, info: Mapping[str, Any], income: pd.DataFrame, currency: str, notes: list[str]
) -> float:
    """Rate that converts the statements to the quote currency.

    Yahoo Finance sometimes labels statements with the wrong currency. Its trailing revenue
    is in the labeled currency, so if annual revenue differs from it by about the exchange
    rate, the statements are already in the quote currency.
    """
    label = str(info.get("financialCurrency") or currency)
    label = MINOR_UNITS.get(label, label)
    rate = _fx_rate(yf, label, currency)
    annual = _latest(_pick(income, ["Total Revenue", "Operating Revenue"])) or 0.0
    trailing = _number(info.get("totalRevenue")) or 0.0
    ratio = annual / trailing if min(annual, trailing) > 0 else 1.0
    if not 1 / MAX_REVENUE_RATIO < ratio < MAX_REVENUE_RATIO:
        if 0.5 < ratio / rate < 2.0:
            notes.append(
                f"Yahoo Finance labels the statements as {label}, but their revenue shows that "
                f"they are already in {currency}, so they are not converted."
            )
            return 1.0
        notes.append(
            f"Revenue in the last annual statement is {ratio:,.2g} times the trailing figure from "
            "Yahoo Finance. The statements may be out of date or in another currency."
        )
    if rate != 1.0:
        shown = f"{rate:,.4f}" if rate >= 0.1 else f"{rate:.4g}"
        notes.append(
            f"Statements reported in {label} are converted to {currency} at a single "
            f"spot rate of {shown}."
        )
    return rate


def _dilution(income: pd.DataFrame) -> float:
    """Diluted divided by basic average shares in the last fiscal year.

    For a company with several share classes, such as Visa, the two averages can cover
    different classes. Basic and diluted EPS cover the same class, so their ratio is used if
    it is much lower. EPS is rounded, so it is not precise enough to be the main measure.
    """
    basic_eps, diluted_eps = _pick(income, ["Basic EPS"]), _pick(income, ["Diluted EPS"])
    ratio = _latest(_pick(income, ["Diluted Average Shares"])
                    / _pick(income, ["Basic Average Shares"])) or 1.0
    by_eps = _latest((basic_eps / diluted_eps)[diluted_eps.abs() >= 0.5])
    if by_eps is not None and ratio - by_eps > 0.05:
        ratio = by_eps
    return ratio if 1.0 <= ratio <= MAX_DILUTION else 1.0


def _resolve_shares(
    info: Mapping[str, Any], price: float, average: float | None, dilution: float,
    notes: list[str],
) -> float:
    """Diluted shares today: the current count multiplied by last year's dilution.

    Args:
        info: Yahoo Finance summary data.
        price: Price per share in the quote currency.
        average: Diluted average shares over the last fiscal year.
        dilution: Diluted divided by basic shares, from :func:`_dilution`.
        notes: Receives a note when the statements and the current count disagree.

    The average itself is not used because it misses later buybacks, issues and splits, and
    it counts ordinary shares even when the quote is for an ADR.
    """
    market_cap = _number(info.get("marketCap"))
    # "sharesOutstanding" covers one class only, so it is the last resort.
    current = (_number(info.get("impliedSharesOutstanding"))
               or (market_cap / price if market_cap else None)
               or _number(info.get("sharesOutstanding")))
    if not current:
        if not average:
            raise DataFetchError("Share count is not available.")
        notes.append("The share count is the average for the last fiscal year, not today's.")
        return average
    shares = current * dilution
    if average and abs(average / shares - 1) > 0.05:
        notes.append(
            f"The model uses {shares / MILLION:,.0f}mm diluted shares, based on the current count. "
            f"The average in the statements is {average / MILLION:,.0f}mm; the two differ because "
            "of buybacks, new shares, a split, share classes or an ADR ratio."
        )
    return shares


def _weekly_returns(yf: Any, symbol: str) -> pd.Series | None:
    """Five years of returns by ISO week, or ``None`` when unavailable."""
    try:
        closes = yf.Ticker(symbol).history(period="5y", interval="1wk")["Close"].dropna()
        closes.index = closes.index.strftime("%G-%V")
    except Exception as exc:  # network and parsing errors vary by yfinance version
        LOGGER.info("No price history for %s: %s", symbol, exc)
        return None
    return closes[~closes.index.duplicated(keep="last")].pct_change().dropna()


def regression_beta(stock: pd.Series | None, index: pd.Series | None) -> float | None:
    """Slope of stock returns on index returns, or ``None`` with too little history."""
    if stock is None or index is None:
        return None
    paired = pd.concat([stock, index], axis=1, join="inner").dropna()
    if len(paired) < MIN_BETA_WEEKS:
        return None
    covariance = np.cov(paired.to_numpy(dtype=float).T)
    return float(covariance[0, 1] / covariance[1, 1]) if covariance[1, 1] > 0 else None


def _resolve_beta(
    yf: Any, symbol: str, currency: str, info: Mapping[str, Any], notes: list[str]
) -> float | None:
    """Published beta for US companies, calculated beta for all others.

    Yahoo Finance publishes one beta per company and repeats it for every listing. For US
    companies it matches a five-year monthly beta against the S&P 500. For others it is often
    near zero and fits neither the S&P 500 nor the home index.
    """
    published = _number(info.get("beta"))
    usable = published is not None and published > 0
    domestic = info.get("country") == "United States"
    if usable and domestic:
        return published
    caution = "" if domestic else " Its betas for companies outside the US are often unreliable."
    if currency in BENCHMARKS:
        benchmark, benchmark_name = BENCHMARKS[currency]
        calculated = regression_beta(_weekly_returns(yf, symbol), _weekly_returns(yf, benchmark))
        if calculated is not None and calculated > 0:
            source = "no beta." if published is None else f"{published:.2f}.{caution}"
            notes.append(
                f"Beta of {calculated:.2f} is calculated from up to five years of weekly returns "
                f"against the {benchmark_name}. Yahoo Finance publishes {source}"
            )
            return calculated
    if usable:
        notes.append(
            f"The {published:.2f} beta comes from Yahoo Finance because there is too little price "
            f"history for the stock or its home index to calculate one.{caution}"
        )
        return published
    notes.append("No usable beta is available, so 1.00 is assumed. Enter a beta or use peers.")
    return None


def _no_statements(symbol: str) -> str:
    """Explain a symbol without statements, with the most likely fix."""
    name, _, suffix = symbol.partition(".")
    if suffix in ("A", "B", "C"):
        hint = f"Share classes use a hyphen, so try {name}-{suffix}."
    elif suffix:
        hint = "Another listing of the company may have them."
    else:
        hint = ("Funds and indexes have none, and listings outside the US need a suffix, such as "
                "TCS.NS.")
    return f"Yahoo Finance has no financial statements for this symbol. {hint}"


def fetch_live(ticker: str) -> CompanyData:
    """Fetch and clean a company from Yahoo Finance.

    Raises:
        DataFetchError: On any network, rate-limit, or data-quality failure.
    """
    symbol = ticker.strip().upper()
    if not symbol:
        raise DataFetchError("Ticker is blank.")
    try:
        import yfinance as yf
    except ImportError as exc:
        raise DataFetchError("yfinance is not installed.") from exc

    try:
        handle = yf.Ticker(symbol)
        income, balance, cashflow = handle.income_stmt, handle.balance_sheet, handle.cashflow
        info: Mapping[str, Any] = handle.info or {}
        if income is None or balance is None or cashflow is None or income.empty:
            raise DataFetchError(_no_statements(symbol))

        quoted_in = str(info.get("currency") or "")
        if not quoted_in:
            raise DataFetchError(f"No quote currency returned for {symbol}.")
        currency = MINOR_UNITS.get(quoted_in, quoted_in)
        unit = 0.01 if quoted_in in MINOR_UNITS else 1.0

        def per_share(key: str) -> float | None:
            value = _number(info.get(key))
            return value * unit if value else None

        price = per_share("currentPrice") or per_share("regularMarketPrice")
        price = price or (_last_close(yf, symbol) or 0.0) * unit
        if not price:
            raise DataFetchError(f"No market price returned for {symbol}.")

        unit_notes: list[str] = []
        if quoted_in != currency:
            unit_notes.append(
                f"Prices quoted in {quoted_in} are shown in {currency} "
                f"(100 {quoted_in} = 1 {currency})."
            )
        fx = _statement_rate(yf, info, income, currency, unit_notes)
        table, period_end, notes = clean_financials(income, balance, cashflow, fx / MILLION)
        notes += unit_notes

        average = _latest(_pick(income, ["Diluted Average Shares"]))
        shares = _resolve_shares(info, price, average, _dilution(income), notes)
        preferred = _pick(balance, ["Preferred Stock", "Preferred Stock Equity"]).fillna(0.0)
        treasury = _last_close(yf, "^TNX") if currency == "USD" else None

        sector = str(info.get("sector") or "Unknown")
        if sector == "Financial Services":
            notes.append(
                "Unlevered DCF is not appropriate for most banks and insurers, where debt is "
                "an operating item. Use a dividend discount or excess return model."
            )
        if currency not in CURRENCY_DEFAULTS:
            notes.append(
                f"There are no local defaults for {currency}. The risk-free rate and equity risk "
                "premium are US values, and so is the tax rate if it shows "
                f"{CURRENCY_DEFAULTS['USD'].statutory_tax_rate:.0%}. Replace them before relying "
                "on the result."
            )
        market = MarketData(
            price=price, diluted_shares=shares / MILLION,
            beta=_resolve_beta(yf, symbol, currency, info, notes),
            preferred_stock=float(preferred.get(pd.Timestamp(period_end), 0.0)) * fx / MILLION,
            risk_free_rate=treasury / 100 if treasury else None,
            week52_low=per_share("fiftyTwoWeekLow"), week52_high=per_share("fiftyTwoWeekHigh"),
            target_low=per_share("targetLowPrice"), target_high=per_share("targetHighPrice"),
        )
        return CompanyData(
            ticker=symbol, name=str(info.get("longName") or symbol), currency=currency,
            sector=sector, historicals=table, market=market, source="live",
            last_period_end=period_end, warnings=notes,
        )
    except DataFetchError:
        raise
    except Exception as exc:  # yfinance raises many unrelated exception types
        if type(exc).__name__ == "YFRateLimitError":
            raise DataFetchError(
                "Yahoo Finance is limiting requests. Try again in a few minutes.") from exc
        raise DataFetchError(f"{type(exc).__name__}: {exc}") from exc


def load_sample(path: Path | str = SAMPLE_PATH) -> CompanyData:
    """Load the bundled fictional company from CSV."""
    raw = pd.read_csv(path)
    periods = [column for column in raw.columns if column not in ("statement", "line_item")]

    def section(code: str) -> pd.DataFrame:
        rows = raw[raw["statement"] == code].set_index("line_item")[periods]
        return rows.apply(pd.to_numeric, errors="coerce")

    table, period_end, notes = clean_financials(section("IS"), section("BS"), section("CF"))
    meta = raw[raw["statement"] == "MARKET"].set_index("line_item")[periods[-1]]
    market = MarketData(
        price=float(meta["Price"]), diluted_shares=float(meta["Diluted Shares"]),
        beta=float(meta["Beta"]), preferred_stock=float(meta["Preferred Stock"]),
        week52_low=float(meta["52 Week Low"]), week52_high=float(meta["52 Week High"]),
    )
    return CompanyData(
        ticker=SAMPLE_TICKER, name=str(meta["Name"]), currency=str(meta["Currency"]),
        sector=str(meta["Sector"]), historicals=table, market=market, source="sample",
        last_period_end=period_end, warnings=notes,
    )


def sample_fallback(ticker: str, reason: DataFetchError) -> CompanyData:
    """Return the sample company with a warning that names the failed ticker."""
    LOGGER.warning("Falling back to sample data for %s: %s", ticker, reason)
    sample = load_sample()
    sample.warnings.insert(
        0,
        f"Live data for {ticker.strip().upper() or 'this ticker'} is unavailable: "
        f"{str(reason).rstrip('.')}. "
        f"Every figure shown belongs to the sample company, {sample.name}.",
    )
    return sample


def get_company_data(ticker: str) -> CompanyData:
    """Return live data, or the bundled sample with an explicit warning on failure."""
    if ticker.strip().upper() == SAMPLE_TICKER:
        return load_sample()
    try:
        return fetch_live(ticker)
    except DataFetchError as exc:
        return sample_fallback(ticker, exc)
