# Atomic Charge and Multipole Prediction (MBIS)

This project adds a dedicated **Atomic_Charge_Multipoles_MACE** model to MACE. Given atomic species and 3D coordinates, it predicts per-atom MBIS charges, atomic dipoles, and atomic quadrupoles. The model is trained for multipole label.

## Preparing the Data

Use extended XYZ files that can be read by ASE. Each file may contain multiple structures. Every structure must provide:

- Per-atom arrays: **mbis_charge** (1 value), **dipole** (3 components), and **quadrupole** (6 components).
- The structure-level net charge in the second-line metadata as **total_charge**. This is used to constrain the sum of predicted atomic charges.
- Atomic species and 3D coordinates.

The second-line **Properties** declaration must include the species, coordinates, and the per-atom labels. Its form is:

**Properties=species:S:1:pos:R:3:mbis_charge:R:1:dipole:R:3:quadrupole:R:6**

Each atom row contains, in order, the element, x/y/z coordinates, charge, three dipole components, and six quadrupole components. The quadrupole component order is **xx, xy, xz, yy, yz, zz**. Frame metadata should include a value such as **total_charge=-1**. **multiplicity** may be included as additional metadata, but is not required by this model. Use consistent units, sign conventions, and component ordering across all data splits. The multipole labels are per-atom properties, not structure-level values.

If your XYZ files use different label names, set **--charge_key**, **--dipole_key**, and **--quadrupole_key** accordingly. Energy and force labels are not required for multipole-only training.

> **Quadrupole limitation:** The current data-loading pipeline removes the trace from each reference quadrupole, and the model predicts a traceless tensor (the three diagonal components sum to zero). Although the input format contains six components, the model does not learn or output the full traceful quadrupole. Supporting the full MBIS quadrupole requires adding a separate trace output to the model.

## Training

Run the example from the `mace_charge` directory. If MACE is not installed in the active environment, install it from the repository root with `python -m pip install -e ..`. Adjust the data filenames and device as needed.

~~~bash
python -W ignore -u -m mace.cli.run_train \
    --name="b3_seed_42_charge_32chanel" \
    --train_file="batch_b3lyp_train.xyz" \
    --valid_file="batch_b3lyp_validation.xyz" \
    --test_file="batch_b3lyp_test.xyz" \
    --model="Atomic_Charge_Multipoles_MACE" \
    --loss="multipole" \
    --charge_key="mbis_charge" \
    --dipole_key="dipole" \
    --quadrupole_key="quadrupole" \
    --hidden_irreps="32x0e + 32x1o + 32x2e" \
    --error_table="Charge and Multipole" \
    --max_num_epochs=500 \
    --device="cuda"
~~~

The charge, dipole, and quadrupole loss weights default to 1.0. The selected error table reports MAE and RMSE; energy labels and `E0s` are not required for this multipole-only model. By default, the final model is saved as `<name>.model` in the current directory.

## Prediction

### Evaluate multipole errors with an ensemble

This script compares ensemble predictions with reference MBIS charges, dipoles, and quadrupoles in the test XYZ. It reports MAE, RMSE, and R², and saves plots, metric and uncertainty CSV files, and a predicted XYZ. Run it from the `mace_charge` directory:

~~~bash
python scripts/plot_mbis_multipole_errors_ensemble.py \
    --models ./train1.model \
            ./train2.model \
            ./train3.model \
    --input ./test.xyz \
    --device cuda \
    --batch-size 96 \
    --output-prefix mbis_test
~~~

### Dimer electrostatics for downstream TOD-MACE calculations

To simplify the preparation of dimer data for subsequent TOD-MACE workflows, this script combines ensemble model loading with dimer validation and preprocessing. It checks fragment IDs and requested monomer charges, enforces charge conservation after ensemble averaging, and calculates multipolar electrostatic terms. The output extended XYZ retains the dimer metadata and adds predicted atomic charges and electrostatic terms. 
~~~bash
python -u scripts/predict_dimer_charge_electrostatics_ensemble.py \
    --models \
        ./train1.model \
        ./train2.model \
        ./train.model \
    --input ./EDA.xyz \
    --index ":" \
    --device cuda \
    --progress-every 1000 \
    --output EDA_input.xyz \
~~~
