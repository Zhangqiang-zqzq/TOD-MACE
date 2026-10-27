# Physically informed prior data: store mapping from atomic number Z to sqrt(epsilon)
# References
# (1) H. J. Böhm and R. Ahlrichs. J. Chem. Phys. 1982, 77 (4), 2028-2034.
# (2) Koga, T.; Tatewaki, H.; Thakkar, A.J. Phys. Rev. A. 1993, 47, 4510–4512.
import torch
ORBITAL_SQRT_EPS = {
    1: 0.7071,   # H
    2: 0.9581,   # He
    3: 0.4427,   # Li
    4: 0.5561,   # Be
    5: 0.5567,   # B
    6: 0.6380,   # C
    7: 0.7134,   # N
    8: 0.7849,   # O
    9: 0.8538,   # F
    10: 0.9220,  # Ne
    11: 0.4267,  # Na
    12: 0.5031,  # Mg
    13: 0.4584,  # Al
    14: 0.5451,  # Si
    15: 0.5925,  # P
    16: 0.6535,  # S
    17: 0.7113,  # Cl
    18: 0.7681,  # Ar
    19: 0.3841,  # K
    20: 0.4425,  # Ca
    21: 0.5862,  # Sc
    22: 0.6638,  # Ti
    23: 0.7139,  # V
    24: 0.6112,  # Cr
    25: 0.7993,  # Mn
    26: 0.8043,  # Fe
    27: 0.8218,  # Co
    28: 0.8408,  # Ni
    29: 0.7009,  # Cu
    30: 0.8846,  # Zn
    31: 0.4530,  # Ga
    32: 0.5359,  # Ge
    33: 0.6125,  # As
    34: 0.6827,  # Se
    35: 0.6761,  # Br
    36: 0.7240,  # Kr
    53: 0.6350,  # I
    54: 0.6762,  # Xe
}

def get_orbital_energies(atomic_numbers):
    """
#   Automatically extract and sort the corresponding atomic highest occupied orbital energies sqrt(epsilon)
#   according to the list of atomic numbers contained in the model .
    """
    energies = []
    for z in atomic_numbers:
        z_int = int(z)
        if z_int not in ORBITAL_SQRT_EPS:
            raise ValueError(f"The physical prior for element Z={z_int} has not yet been defined.")
        energies.append(ORBITAL_SQRT_EPS[z_int])
    return torch.tensor(energies, dtype=torch.get_default_dtype())

