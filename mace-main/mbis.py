import psi4
import numpy as np

psi4.set_memory("3 GB")
psi4.set_num_threads(1)

mol = psi4.geometry("""
0 1
N        3.42639864       0.08009997       3.92179844
C        2.70009892       1.17659953       4.31249829
C        2.66419894       2.07559918       3.25559870
C        3.38639865       1.50879940       2.20019912
C        3.85049847       0.27379989       2.63129895
H        3.61789856      -0.73749971       4.49189821
H        2.27369909       1.21859952       5.30849789
H        2.16829914       3.04039879       3.24679871
H        3.55169859       1.95469922       1.22519951
H        4.44489823      -0.48539981       2.13549915
units angstrom
symmetry c1
no_reorient
no_com
""")

# AP-Net atomic-property training level.
energy, wfn = psi4.energy("b3lyp/def2-tzvp", return_wfn=True)

# Requesting MBIS_CHARGES also generates atomic MBIS dipoles and quadrupoles.
psi4.oeprop(wfn, "MBIS_CHARGES")

natoms = mol.natom()
symbols = [mol.symbol(i) for i in range(natoms)]

# Psi4 stores molecular coordinates internally in bohr; write Angstrom here.
coordinates = (
    np.asarray(mol.geometry().to_array())
    * psi4.constants.bohr2angstroms
)
charges = np.asarray(
    wfn.array_variable("MBIS CHARGES")
).reshape(natoms, 1)
dipoles = np.asarray(
    wfn.array_variable("MBIS DIPOLES")
).reshape(natoms, 3)
# Psi4 versions expose MBIS quadrupoles either as the six unique
# components (xx, xy, xz, yy, yz, zz) or as flattened 3x3 tensors.
quadrupoles_raw = np.asarray(
    wfn.array_variable("MBIS QUADRUPOLES")
).reshape(natoms, -1)
if quadrupoles_raw.shape[1] == 6:
    quadrupoles = quadrupoles_raw
elif quadrupoles_raw.shape[1] == 9:
    quadrupoles_full = quadrupoles_raw.reshape(natoms, 3, 3)
    quadrupoles = np.asarray([
        [q[0, 0], q[0, 1], q[0, 2], q[1, 1], q[1, 2], q[2, 2]]
        for q in quadrupoles_full
    ])
else:
    raise ValueError(
        "Unexpected MBIS QUADRUPOLES shape: "
        f"{quadrupoles_raw.shape}; expected 6 or 9 components per atom"
    )
multipoles = np.concatenate([charges, dipoles, quadrupoles], axis=1)

output_file = "mbis_00001_MBIS_multipoles.txt"
with open(output_file, "w", encoding="utf-8") as handle:
    handle.write("# MBIS multipoles\n")
    handle.write("# Entry: b1nHb21cccc1\n")
    handle.write("# Method: HF/cc-pVDZ\n")
    handle.write(f"# Energy_hartree: {energy:.16f}\n")
    handle.write(
        "# Units: coordinates=angstrom, charge=e, "
        "dipole=e*bohr, quadrupole=e*bohr^2\n"
    )
    handle.write(
        "# Element x y z Charge Dipole_x Dipole_y Dipole_z "
        "Qxx Qxy Qxz Qyy Qyz Qzz\n"
    )
    for i in range(natoms):
        values = [
            coordinates[i, 0],
            coordinates[i, 1],
            coordinates[i, 2],
            *multipoles[i],
        ]
        handle.write(
            f"{symbols[i]:<3s} "
            + " ".join(f"{value:.10f}" for value in values)
            + "\n"
        )

print(f"MBIS results saved to {output_file}")
