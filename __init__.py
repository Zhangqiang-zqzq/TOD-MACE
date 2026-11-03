"""Project-level TOD-MACE import facade."""

from pathlib import Path
from runpy import run_path
import os

# Reuse the TOD-MACE and bundled MACE packages under the public ``todmace`` name.
_PROJECT_DIR = Path(__file__).resolve().parent
_TODMACE_PACKAGE_DIR = _PROJECT_DIR / "tod_mace" / "todmace"
_MACE_PACKAGE_DIR = _PROJECT_DIR / "mace_charge" / "mace"
__path__ = [str(_TODMACE_PACKAGE_DIR), str(_MACE_PACKAGE_DIR)]
__version__ = run_path(str(_TODMACE_PACKAGE_DIR / "__version__.py"))["__version__"]

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

_API_FILE = _TODMACE_PACKAGE_DIR / "todmace_eda.py"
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
