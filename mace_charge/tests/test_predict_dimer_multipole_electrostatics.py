import numpy as np
import pytest

from scripts.predict_dimer_multipole_electrostatics import (
    evaluate_atomic_pair,
    parse_monomer_charges,
    quadrupole_6d_to_matrix,
)


def test_parse_two_monomer_charges():
    assert np.array_equal(parse_monomer_charges("0 -1", 2), [0.0, -1.0])
    assert np.array_equal(
        parse_monomer_charges(np.array([1, 0]), 2), [1.0, 0.0]
    )


def test_quadrupole_component_order():
    matrix = quadrupole_6d_to_matrix(np.arange(6.0))
    assert np.array_equal(
        matrix,
        [[0.0, 1.0, 2.0], [1.0, 3.0, 4.0], [2.0, 4.0, 5.0]],
    )


def test_charge_charge_energy_in_atomic_units():
    multipole_a = np.zeros(10)
    multipole_b = np.zeros(10)
    multipole_a[0] = 2.0
    multipole_b[0] = -3.0
    terms = evaluate_atomic_pair(
        np.array([0.0, 0.0, 0.0]),
        multipole_a,
        np.array([0.0, 0.0, 2.0]),
        multipole_b,
    )
    assert terms["qq"] == pytest.approx(-3.0)
    assert sum(value for name, value in terms.items() if name != "qq") == 0.0


def test_atomic_pair_energy_is_symmetric_on_monomer_swap():
    rng = np.random.default_rng(7)
    position_a = rng.normal(size=3)
    position_b = rng.normal(size=3) + 3.0
    multipole_a = rng.normal(size=10)
    multipole_b = rng.normal(size=10)
    terms_ab = evaluate_atomic_pair(
        position_a, multipole_a, position_b, multipole_b
    )
    terms_ba = evaluate_atomic_pair(
        position_b, multipole_b, position_a, multipole_a
    )
    assert terms_ab == pytest.approx(terms_ba)
