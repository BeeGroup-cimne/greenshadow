# -*- coding: utf-8 -*-
"""Monte Carlo win rates (plan §7.6)."""

import numpy as np
import pandas as pd
import pytest

from greenshadow.parcel_pv import Economics, _annuities, monte_carlo_draws, win_rates


def test_draws():
    economics = Economics()
    draws = monte_carlo_draws(2000, economics, seed=1)
    assert set(draws) == {"cost", "price", "response"}
    assert draws["cost"].min() >= 0 and draws["cost"].max() <= 1
    assert 30.0 <= draws["price"].min() and draws["price"].max() <= 54.0
    assert np.median(draws["response"]) < 0.4     # mode at the central response
    again = monte_carlo_draws(2000, economics, seed=1)
    assert np.array_equal(draws["price"], again["price"])


def test_annuities():
    economics = Economics(discount_rate=0.0, lifetime_years=10, degradation_per_year=0.0)
    assert _annuities(economics) == (10.0, 10.0)


def _table():
    # A cheap-to-build, price-sensitive PV field; a robust agrivoltaic plant
    # whose crop may suffer; a third that never wins.
    return pd.DataFrame({
        "scenario": ["field", "agri", "poor"],
        "npv_eur": [100_000.0, 90_000.0, -50_000.0],
        "npv_eur_low": [-50_000.0, 60_000.0, -80_000.0],
        "npv_eur_high": [250_000.0, 120_000.0, -20_000.0],
        "energy_mwh": [2000.0, 500.0, 400.0],
        "agri_margin_eur_year": [0.0, 3000.0, 0.0],
        "agri_margin_low_eur_year": [0.0, 2000.0, 0.0],
        "feasible": [False, True, False],
    })


def test_win_rates():
    economics = Economics()
    draws = monte_carlo_draws(400, economics, seed=3)
    rate, compliant = win_rates(_table(), draws, economics)
    assert rate.sum() == pytest.approx(1.0)
    assert 0.2 < rate[0] < 0.9 and 0.1 < rate[1] < 0.8 and rate[2] == 0.0
    # Among the feasible, the agrivoltaic plant always wins.
    assert compliant[1] == 1.0 and np.isnan(compliant[0])
    # Without uncertainty the central ranking wins every draw.
    fixed = {"cost": np.full(10, 0.5), "price": np.full(10, 40.0), "response": np.zeros(10)}
    rate, _ = win_rates(_table(), fixed, economics)
    assert rate.tolist() == [1.0, 0.0, 0.0]
    # Dear costs everywhere: the robust one wins.
    dear = dict(fixed, cost=np.ones(10))
    assert win_rates(_table(), dear, economics)[0].tolist() == [0.0, 1.0, 0.0]


def test_unconnected_scenarios_never_win():
    table = _table()
    table.loc[0, ["npv_eur", "npv_eur_low", "npv_eur_high"]] = np.nan
    rate, _ = win_rates(table, monte_carlo_draws(100, Economics()), Economics())
    assert np.isnan(rate[0]) and rate[1] == 1.0
