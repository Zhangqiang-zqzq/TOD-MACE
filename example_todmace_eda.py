import todmace

dimer = """
0 1
O   -0.95633265   -0.12063836    0.00000000
H   -1.30753517    0.76970327    0.00000000
H    0.00000000    0.00000000    0.00000000
--
0 1
O    2.34190213    0.00000000    0.00000000
H    2.65386646   -0.49684729   -0.75856100
H    2.65386646   -0.49684729    0.75856100
units angstrom
"""

results = todmace.TODMACEInteractionPredictor(
    dimer,
    method="DM-EDA",  # or "SAPT0"
    device="auto",  # set to "cpu" to force CPU inference
    cpu_threads=4,  # used only when the resolved device is CPU
    cache_models=True,  # reuse loaded models across predictions in this process
)
prediction, uncertainty, atomic_multipoles, multipolar_electrostatic = results
print(prediction)
