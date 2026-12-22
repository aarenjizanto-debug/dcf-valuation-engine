# DCF Valuation Engine

A linked three-statement forecast and discounted cash flow model in Python, with a Streamlit interface and an Excel export that keeps its formulas live.

Enter a ticker and the app loads three years of financials from Yahoo Finance, projects five years of income statement, balance sheet and cash flow, computes WACC, and values the equity with both the perpetuity growth and exit multiple methods. Every assumption can be changed in the sidebar. The download is a working model, not a table of pasted values.

## Highlights

- **The balance sheet is not plugged.** Cash comes only from the cash flow statement, and every other line rolls forward from its own schedule. Assets less liabilities and equity must be 0.00 in all eight years.
- **The workbook is live.** Bear, Base and Bull are driven by one selector cell, and both sensitivity tables are ordinary formulas rather than static values or data tables.
- **Python and Excel are reconciled.** The tests recalculate the exported workbook from its own formulas and compare more than 450 cells with the engine, for every scenario and for each optional setting.
- **Calculation and interface are separate.** Nothing in `src/` imports Streamlit.
- **Yahoo Finance data is checked before it is used.** Pence quotes, ADRs, multiple share classes, foreign or mislabeled statement currencies and unreliable betas are all handled, and material adjustments are listed in the app.
- **Offline use is explicit.** If Yahoo Finance is unavailable, the app loads a fictional sample company and says so at the top of the page.

## Quick start

Requires Python 3.11 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest tests/test_model.py
streamlit run app.py
```

Try `MSFT`, `AAPL`, `TCS.NS` or `RELIANCE.NS`. Enter `SAMPLE` for the bundled company, which needs no network.

The engine also works without the interface:

```python
from src.data_fetcher import get_company_data
from src.excel_exporter import export_to_file
from src.sensitivity import default_inputs, run_valuation

company = get_company_data("MSFT")
inputs = default_inputs(company)
run = run_valuation(company, inputs)

print(run.dcf.gordon.implied_price, run.dcf.exit_multiple.implied_price)
export_to_file("model.xlsx", company, inputs)
```

## Architecture

```mermaid
flowchart LR
    Y[Yahoo Finance] --> F[data_fetcher.py]
    C[sample_company.csv] --> F
    F --> S[statements.py]
    F --> W[wacc.py]
    S --> D[dcf.py]
    W --> D
    D --> N[sensitivity.py]
    N --> A[app.py]
    N --> X[excel_exporter.py]
    X --> A
```

```text
dcf-valuation-engine/
  app.py                 Streamlit interface: inputs, tables, charts, download
  requirements.txt
  src/
    data_fetcher.py      Yahoo Finance ingestion, CSV fallback, cleaning, currency conversion
    statements.py        Three-statement forecast and supporting schedules
    wacc.py              CAPM, Hamada relevering, cost of debt, WACC
    dcf.py               UFCF, terminal value, equity bridge, reasonableness warnings
    sensitivity.py       Scenarios and two-way price tables
    excel_exporter.py    Formula-driven workbook
  tests/test_model.py    Accounting, valuation, ingestion and Excel tests
  data/sample_company.csv
  .streamlit/config.toml Dark theme
```

## Methodology

### Three-statement model

| Item | Driver |
|---|---|
| Revenue | Growth rate for each year |
| COGS, SG&A, R&D, D&A, stock-based compensation | Percentage of revenue |
| CapEx | Percentage of revenue, moving in a straight line from the first-year rate to the final-year rate |
| Receivables | DSO × revenue / 365 |
| Inventory and payables | DIO and DPO × COGS / 365 |
| PP&E | Beginning + CapEx − D&A |
| Debt | Beginning + issuance − repayment, with repayment limited to the balance |
| Interest | Beginning balances by default; average balances optional |
| Retained earnings | Beginning + net income − dividends |
| Cash | Ending cash from the cash flow statement |

Interest on average cash is circular: cash affects interest, which affects net income, which affects cash. The engine solves it by fixed-point iteration, and the exported workbook turns on iterative calculation only when this option is used.

Companies report D&A inside COGS and operating expenses. The model removes it from those lines in proportion to their size and shows it separately, so EBIT still equals the operating income from Yahoo Finance, which leaves out special charges. Gross margin is therefore higher than the published figure.

### Cost of capital

```math
K_e = R_f + \beta_L \times ERP \qquad \beta_L = \beta_U \left[1 + (1-T)\frac{D}{E}\right]
```

```math
WACC = \frac{E}{D+E}K_e + \frac{D}{D+E}K_d(1-T)
```

Beta can be observed, typed in, or relevered from peer unlevered betas. Equity is at market value and debt at book value.

### Valuation

```math
UFCF = EBIT(1-T) + D\&A - CapEx - \Delta NWC
```

```math
TV_{growth} = \frac{UFCF_5(1+g)}{WACC-g} \qquad TV_{multiple} = EBITDA_5 \times Multiple
```

```math
Equity = \sum PV(UFCF) + PV(TV) - Debt - Minority\ Interest - Preferred + Cash
```

With the mid-year convention on, cash flows and the perpetuity terminal value are discounted from mid-year (4.5 years for year five). The exit multiple represents a sale at year end, so it is always discounted for five full years. The model also reports the exit multiple implied by the perpetuity method, and the growth rate implied by the exit multiple.

### Scenarios

| Shift against base | Bear | Base | Bull |
|---|---:|---:|---:|
| Revenue growth, per year | −3.0% | 0.0% | +3.0% |
| EBITDA margin | −2.0% | 0.0% | +2.0% |
| WACC | +1.0% | 0.0% | −0.5% |

All shifts can be edited in the app and in the workbook.

## Excel workbook

Tabs: Summary, Assumptions, Income Statement, Balance Sheet, Cash Flow, WACC, DCF, Sensitivity.

| Font | Meaning |
|---|---|
| Blue | Hardcoded input |
| Black | Formula on the same sheet |
| Green | Formula that reads another sheet |

The Summary tab has five PASS / FAIL checks. Its scenario snapshot holds values from the time of export; everything else recalculates. The file also stores the result of every formula, so previews and Protected View show the right figures. In Protected View, choose **Enable Editing** to change inputs.

## Live data

Yahoo Finance figures need some interpretation before they fit a model. The app does the following and lists material changes under "About this data".

| Issue | Treatment |
|---|---|
| Price quoted in pence, cents or agorot | Converted to the main currency unit, to match market capitalization and the statements |
| Statements reported in another currency | Converted to the quote currency at the current spot rate |
| Statements labeled with the wrong currency | Detected by comparing annual with trailing revenue; left unconverted if they are already in the quote currency |
| Diluted shares in the statements are a yearly average | Today's share count is multiplied by last year's ratio of diluted to basic shares, which also covers buybacks, ADRs and multiple share classes |
| Published betas are often unreliable for companies outside the US | US companies use the published beta. Others use five years of weekly returns against the main index for the quote currency (24 currencies) |
| Combined debt line blank for a company that only has leases | Rebuilt from the separate borrowing and lease lines |
| Operating cash flow missing for companies that report gross receipts and payments | Rebuilt as free cash flow plus CapEx |
| Recurring costs of 5% of revenue or more left out of operating income | Included in operating costs, unless the company publishes its own operating income |
| Other items outside operating income above 10% of revenue | Left out of the forecast, with a warning |
| Interest expense not reported | Cost of debt is estimated from the risk-free rate |
| Net income includes discontinued operations or associates | Shown as EBT less tax, with the size of the difference |

The beta rule comes from a check of 93 listings in December 2026. For 42 US companies, the published beta was within 0.20 of a five-year monthly beta against the S&P 500. For 32 listings outside the US, it differed from the home-index beta by 0.50 at the median, and several published values were negative.

## Default assumptions

Defaults are starting points to be reviewed, not forecasts.

| Input | Default |
|---|---|
| Revenue growth | Historical CAGR, limited to −5% to 20%, fading half way to terminal growth by year five |
| Margins, D&A, working-capital days | Three-year average |
| CapEx | Three-year average in year one, moving to D&A plus terminal growth on net PP&E by year five |
| Tax rate | Average effective rate. The statutory rate is used if the average is below 5%, or above 45% without being that high every year. Some oil producers do pay such rates, which are limited to 90% |
| Beta | Published beta for US companies, otherwise calculated as described above |
| Cost of debt | Latest interest expense / total debt, or the risk-free rate + 1.5% |
| Interest yield on cash | Latest interest income / cash, limited to 6%, or the risk-free rate if not reported |
| Risk-free rate | Live 10-year Treasury yield for USD; otherwise 4.25% (USD) or 6.75% (INR) |
| Equity risk premium | 4.75% (USD) or 7.00% (INR) |
| Terminal growth | 2.5% (USD) or 4.5% (INR) |
| Exit multiple | Current EV/EBITDA, limited to 5x to 20x |

Other currencies start from the US values and show a warning.

CapEx fades because the perpetuity method treats year five as permanent. Holding an investment peak forever would understate value, and holding CapEx below D&A forever would overstate it.

## Tests

```bash
pytest tests/test_model.py -v
```

The suite covers:

- balance checks for every year and scenario, plus 200 randomized sets of assumptions
- roll-forwards for cash, PP&E, debt and equity, and historicals that tie to the source data
- WACC and DCF results against hand calculations and a closed-form growing perpetuity
- ingestion with a stubbed Yahoo Finance client: currency units, labels and conversion, share counts, beta, misplaced or missing lines and offline fallback
- workbook recalculation, stored results, live inputs, font colors, borders and frozen panes

## Limitations

- The valuation date is the last fiscal year end. There is no stub period, so the result is not rolled forward to today.
- Other current and non-current items are held flat. Growth in items such as deferred revenue is therefore not captured in cash flow.
- Stock-based compensation is treated as a real cost and is not added back to UFCF.
- Total debt includes lease liabilities when Yahoo Finance reports them that way. Cash includes short-term investments.
- Minority interest is deducted at book value, and its share of future earnings is not separated.
- The model does not suit banks and insurers. The app warns when it detects one.
- Companies with a large finance arm, such as car makers, carry debt that funds customer loans. That debt distorts both WACC and net debt.
- Yahoo Finance data is unofficial and can be incomplete. Check important inputs against company filings.

This project is for education and demonstration. It is not investment advice.
