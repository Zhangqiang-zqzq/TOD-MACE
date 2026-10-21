# Atomic Charge and Multipole Prediction (MBIS)

This project adds a dedicated **Atomic_Charge_Multipoles_MACE** model to MACE. Given atomic species and 3D coordinates, it predicts per-atom MBIS charges, atomic dipoles, and atomic quadrupoles. The model is trained for multipole labels; it does not predict total energies or atomic forces.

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

Run the command from the **mace-main** directory. If this checkout is not yet installed in the active Python environment, install it with **pip install -e .**. The example uses separate training, validation, and test files:

~~~bash
python -W ignore -u -m mace.cli.run_train \
    --name="b3_seed_42_charge_32chanel" \
    --train_file="batch_b3lyp_train.xyz" \
    --valid_file="batch_b3lyp_validation.xyz" \
    --test_file="batch_b3lyp_test.xyz" \
    --model="Atomic_Charge_Multipoles_MACE" \
    --loss="multipole" \
    --charge_weight=1.0 \
    --dipole_weight=1.0 \
    --quadrupole_weight=1.0 \
    --charge_key="mbis_charge" \
    --dipole_key="dipole" \
    --quadrupole_key="quadrupole" \
    --hidden_irreps="32x0e + 32x1o + 32x2e" \
    --error_table="Charge and Multipole" \
    --r_max=5.0 \
    --batch_size=64 \
    --valid_batch_size=64 \
    --max_num_epochs=2500 \
    --num_workers=4 \
    --pin_memory=True \
    --default_dtype="float32" \
    --E0s="{1:0.0,6:0.0,7:0.0,8:0.0,9:0.0,15:0.0,16:0.0,17:0.0,35:0.0}" \
    --scaling="no_scaling" \
    --optimizer="adamw" \
    --weight_decay=1e-4 \
    --lr=0.0005 \
    --scheduler="cosine" \
    --warmup_epochs=10 \
    --t_max=500 \
    --ema \
    --ema_decay=0.995 \
    --seed=42 \
    --device="cuda"
~~~

The three loss weights control the relative contributions of the charge, dipole, and quadrupole losses. **--error_table="Charge and Multipole"** reports MAE and RMSE for these properties. This model does not train on energy labels, so **E0s** does not affect multipole predictions.

By default, the final model is saved in the current directory as **b3_seed_42_charge_32chanel.model**. Logs, checkpoints, and training results are written to **logs/**, **checkpoints/**, and **results/**, respectively. This example uses **max_num_epochs=2500**, **warmup_epochs=10**, and **t_max=500**. The cosine learning rate reaches its minimum after 500 scheduler steps following warm-up and then rises again. To use a single decay over the rest of training, omit **--t_max** (the default is the total number of epochs minus the warm-up epochs) or set it to **2490**.

## Prediction

The repository includes **scripts/predict_multipoles.py**. The prediction input only needs atomic species, coordinates, and the structure-level **total_charge**; multipole reference labels are not required. The script selects one structure with **--index** and writes the predictions to a new extended XYZ file:

~~~bash
python scripts/predict_multipoles.py \
    --model="./b3_seed_42_charge_32chanel.model" \
    --input="batch_b3lyp_test.xyz" \
    --index=0 \
    --output="predicted_multipoles.xyz" \
    --device="cuda"
~~~

The output file contains the per-atom arrays **pred_mbis_charge**, **pred_mbis_dipole**, and **pred_mbis_quadrupole**. The script also reports the predicted total charge and checks the quadrupole trace. To predict another structure from the same file, change **--index**. Use **cpu** if CUDA is unavailable.
