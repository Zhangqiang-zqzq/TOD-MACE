"""Public TOD-MACE package API."""

import os
from pathlib import Path
from runpy import run_path

from .__version__ import __version__

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

# Reuse the bundled MACE calculator package for imports under todmace.calculators.
_PROJECT_DIR = Path(__file__).resolve().parents[2]
_MACE_PACKAGE_DIR = _PROJECT_DIR / "mace_charge" / "mace"
if _MACE_PACKAGE_DIR.is_dir() and str(_MACE_PACKAGE_DIR) not in __path__:
    __path__.append(str(_MACE_PACKAGE_DIR))

_API_FILE = Path(__file__).resolve().parent / "todmace_eda.py"
_API_NAMESPACE = None


def TODMACEInteractionPredictor(
    dimer,
    method="DM-EDA",
    *,
    print_atomic_multipoles=False,
    print_multipole_terms=False,
    device="auto",
    cpu_threads=None,
    cache_models=True,
):
    """Predict DM-EDA or SAPT0 interaction energies for a dimer."""
    global _API_NAMESPACE
    if _API_NAMESPACE is None:
        _API_NAMESPACE = run_path(str(_API_FILE))
    return _API_NAMESPACE["TODMACEInteractionPredictor"](
        dimer,
        method=method,
        print_atomic_multipoles=print_atomic_multipoles,
        print_multipole_terms=print_multipole_terms,
        device=device,
        cpu_threads=cpu_threads,
        cache_models=cache_models,
    )


__all__ = ["TODMACEInteractionPredictor", "__version__"]
