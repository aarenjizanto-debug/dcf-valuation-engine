"""Cost of capital: CAPM, Hamada relevering, cost of debt and WACC."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.data_fetcher import CompanyData


@dataclass(frozen=True)
class WACCInputs:
    """Inputs to the WACC build.

    ``beta`` is the observed or manually entered levered beta. When
    ``peer_unlevered_betas`` is not empty, their average is relevered at the target's
    own capital structure and used instead. ``wacc_override`` replaces the computed
    WACC. ``scenario_delta`` is added last, whichever route is used.
    """

    risk_free_rate: float
    equity_risk_premium: float
    beta: float
    pretax_cost_of_debt: float
    tax_rate: float
    market_cap: float
    total_debt: float
    peer_unlevered_betas: tuple[float, ...] = ()
    wacc_override: float | None = None
    scenario_delta: float = 0.0


@dataclass(frozen=True)
class WACCResult:
    """WACC and each intermediate step."""

    levered_beta: float
    unlevered_beta: float
    cost_of_equity: float
    pretax_cost_of_debt: float
    after_tax_cost_of_debt: float
    equity_weight: float
    debt_weight: float
    computed_wacc: float
    wacc: float


def unlever_beta(levered: float, tax_rate: float, debt_to_equity: float) -> float:
    """Hamada: ``Bu = Bl / (1 + (1 - T) * D/E)``."""
    return levered / (1 + (1 - tax_rate) * debt_to_equity)


def relever_beta(unlevered: float, tax_rate: float, debt_to_equity: float) -> float:
    """Hamada: ``Bl = Bu * (1 + (1 - T) * D/E)``."""
    return unlevered * (1 + (1 - tax_rate) * debt_to_equity)


def cost_of_equity(risk_free_rate: float, levered_beta: float, premium: float) -> float:
    """CAPM: ``Ke = Rf + Bl * ERP``."""
    return risk_free_rate + levered_beta * premium


def mean_beta(betas: Sequence[float]) -> float:
    """Average of peer unlevered betas."""
    if not betas:
        raise ValueError("At least one peer beta is required.")
    return float(np.mean(betas))


def compute_wacc(inputs: WACCInputs) -> WACCResult:
    """Compute WACC from market inputs.

    Raises:
        ValueError: If equity value is not positive or the resulting WACC is not positive.
    """
    if inputs.market_cap <= 0:
        raise ValueError("Market capitalization must be positive.")
    if inputs.total_debt < 0:
        raise ValueError("Total debt cannot be negative.")
    leverage = inputs.total_debt / inputs.market_cap
    if inputs.peer_unlevered_betas:
        unlevered = mean_beta(inputs.peer_unlevered_betas)
        levered = relever_beta(unlevered, inputs.tax_rate, leverage)
    else:
        levered = inputs.beta
        unlevered = unlever_beta(levered, inputs.tax_rate, leverage)

    capital = inputs.market_cap + inputs.total_debt
    equity_weight, debt_weight = inputs.market_cap / capital, inputs.total_debt / capital
    equity_cost = cost_of_equity(inputs.risk_free_rate, levered, inputs.equity_risk_premium)
    debt_cost = inputs.pretax_cost_of_debt * (1 - inputs.tax_rate)
    computed = equity_weight * equity_cost + debt_weight * debt_cost
    base = computed if inputs.wacc_override is None else inputs.wacc_override
    wacc = base + inputs.scenario_delta
    if wacc <= 0:
        raise ValueError(f"WACC must be positive; the inputs give {wacc:.2%}.")
    return WACCResult(
        levered_beta=levered, unlevered_beta=unlevered, cost_of_equity=equity_cost,
        pretax_cost_of_debt=inputs.pretax_cost_of_debt, after_tax_cost_of_debt=debt_cost,
        equity_weight=equity_weight, debt_weight=debt_weight, computed_wacc=computed, wacc=wacc,
    )


def default_wacc_inputs(
    company: CompanyData, tax_rate: float, pretax_cost_of_debt: float
) -> WACCInputs:
    """Market-based starting inputs. A missing beta defaults to 1.0."""
    h, market = company.historicals, company.market
    return WACCInputs(
        risk_free_rate=round(market.risk_free_rate or company.defaults.risk_free_rate, 4),
        equity_risk_premium=company.defaults.equity_risk_premium,
        beta=round(market.beta, 3) if market.beta and market.beta > 0 else 1.0,
        pretax_cost_of_debt=pretax_cost_of_debt, tax_rate=tax_rate,
        market_cap=market.market_cap,
        total_debt=float(h.loc["short_term_debt"].iloc[-1] + h.loc["long_term_debt"].iloc[-1]),
    )
