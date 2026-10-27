"""Public import entry point for the TOD-MACE project API."""
from pathlib import Path
from runpy import run_path

_namespace = run_path(str(Path(__file__).resolve().with_name("__init__.py")))
__version__ = _namespace["__version__"]
__path__ = _namespace["__path__"]
TODMACEInteractionPredictor = _namespace["TODMACEInteractionPredictor"]

__all__ = ["TODMACEInteractionPredictor", "__version__"]