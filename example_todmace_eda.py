#!/usr/bin/env python3
"""Example: predict a water-dimer DM-EDA energy with MACE multipoles + TOD-MACE."""

from pathlib import Path
import sys


WORK_ROOT = Path(__file__).resolve().parent
TODMACE_REPO = WORK_ROOT / "tod-mace"
if not TODMACE_REPO.is_dir():
    raise FileNotFoundError(
        "Expected the TOD-MACE checkout beside this script at "
        f"{TODMACE_REPO}"
    )

# The workflow helpers and the importable `todmace` package live in this checkout.
sys.path.insert(0, str(TODMACE_REPO))

from todmace_eda_api import TODMACEInteractionPredictor  # noqa: E402
from todmace_model_config import MACE_MULTIPOLE_ROOT, MODELS  # noqa: E402


dimer = """
0 1
O  0.000000  0.000000  0.000000
H  0.758602  0.000000  0.504284
H  0.260455  0.000000 -0.872893
--
0 1
O  3.000000  0.500000  0.000000
H  3.758602  0.500000  0.504284
H  3.260455  0.500000 -0.872893
units angstrom
"""


predictor = TODMACEInteractionPredictor(
    MODELS,
    mace_root=MACE_MULTIPOLE_ROOT,
    device="auto",  # auto, cpu, or cuda
    d3_method="b3lyp-d3bj",
)

prediction = predictor.predict(
    dimer,
    required_monomer_states=((0, 1), (0, 1)),
    print_atomic_multipoles=True,
    print_multipole_terms=True,
    print_multipole_uncertainty=False,
    multipole_terms=("qq", "qmu", "qQ", "mumu", "muQ", "QQ"),
    return_atomic_multipoles=False,
    return_uncertainty=False,
    return_details=False,
)

print("\nPrediction (kcal/mol):")
for component, energy in prediction.items():
    print(f"  {component:>6s}: {energy: .8f}")
