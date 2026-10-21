from pathlib import Path

import numpy as np
import pytest

from scripts.predict_dimer_multipole_electrostatics_ensemble import (
    enforce_charge,
    make_quadrupoles_traceless,
    normalized_weights,
    resolve_model_paths,
)


def test_equal_and_custom_weights_are_normalized():
    assert np.allclose(normalized_weights(None, 3), [1 / 3, 1 / 3, 1 / 3])
    assert np.allclose(normalized_weights([1, 2, 1], 3), [0.25, 0.5, 0.25])
    with pytest.raises(ValueError):
        normalized_weights([1, 2], 3)


def test_charge_projection_enforces_requested_total():
    projected = enforce_charge(np.array([0.2, -0.4, 0.1]), -1.0)
    assert projected.sum() == pytest.approx(-1.0, abs=1e-15)
    assert np.allclose(projected - np.array([0.2, -0.4, 0.1]), -0.3)


def test_quadrupole_projection_is_traceless_and_preserves_off_diagonals():
    quadrupoles = np.array([[3.0, 0.2, 0.3, 6.0, 0.4, 9.0]])
    projected = make_quadrupoles_traceless(quadrupoles)
    assert projected[0, 0] + projected[0, 3] + projected[0, 5] == pytest.approx(0.0)
    assert np.array_equal(projected[:, [1, 2, 4]], quadrupoles[:, [1, 2, 4]])


def test_model_glob_is_sorted_and_deduplicated(tmp_path: Path):
    (tmp_path / "b.model").touch()
    (tmp_path / "a.model").touch()
    paths = resolve_model_paths(
        [str(tmp_path / "*.model"), str(tmp_path / "a.model")]
    )
    assert [path.name for path in paths] == ["a.model", "b.model"]
