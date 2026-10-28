# TOD-MACE

**TOD-MACE (Topologically Decoupled MACE)** is a research implementation for predicting intermolecular interaction energies and energy-decomposition components with an E(3)-equivariant message-passing model. It extends the MACE framework with topology-aware separation of intramolecular and intermolecular environments, optional atomic-charge features, and alternative intermolecular radial bases.

This repository combines the TOD-MACE source, a MACE-based atomic-multipole predictor, an end-to-end multipole-corrected energy-decomposition analysis (EDA) example, and documentation.

## Workflow overview

The diagram summarizes the workflow from two molecular fragments through the topology-decoupled representation, multipole electrostatics, and predicted EDA components.

![TOD-MACE multipole-corrected EDA workflow](assets/TOD-MACE-workflow.png)

The example combines the contributions as follows:

$$
\begin{aligned}
\Delta E^{\mathrm{int}} &= \Delta E^{\mathrm{es}} + \Delta E^{\mathrm{exrep}} + \Delta E^{\mathrm{pol}} + \Delta E^{\mathrm{corr}}.
\end{aligned}
$$

## Model overview

When topology decoupling is enabled, per-atom molecule identifiers (`mol_ids`) distinguish intramolecular from intermolecular edges. The model can predict an energy label from extended XYZ or HDF5 datasets, including individual energy-decomposition terms. Supported intermolecular radial-basis options include `PIEB` and `Bessel`; atomic charges can also be supplied as node features.

Setting `--topology_decoupling=NO` reduces TOD-MACE to a flexible MACE variant in which the cutoff radius and radial-basis type can be specified independently for each interaction layer.

## Installation

Python 3.10 or 3.11 is recommended; the MACE package supports Python 3.9 or later. Install a PyTorch build that matches your operating system and CUDA setup using the [official PyTorch selector](https://pytorch.org/get-started/locally/).

```bash
conda create -n todmace python=3.10 -y
conda activate todmace
python -m pip install --upgrade pip
# Install the compatible PyTorch build selected for your system.
```

From the repository root, install the local TOD-MACE distribution (including its bundled MACE source) and the D3 Python interface:

```bash
python -m pip install -e .
conda install -c conda-forge dftd3-python
```

The project distribution is named `todmace`. The bundled MACE library is installed from `mace/` and remains importable as `mace`. The root-level `todmace.py` facade loads the TOD-MACE implementation from `tod_mace/`. When running commands from the repository root, no additional `PYTHONPATH` setting is needed. Check the imports with:

```bash
python -c "import torch, e3nn, mace, todmace; from dftd3.interface import DispersionModel; print('Imports OK; CUDA:', torch.cuda.is_available())"
```

## Atomic multipole training and datasets

For details on how to train the atomic multipole model, see [mace_charge/README.md](mace_charge/README.md).

All atomic datasets and energy decomposition analysis (EDA) datasets used in this project can be obtained from [XMU data repository](https://xacsdrive.xmu.edu.cn/f/e11791a0d52a4435ba5/).

## Data format

Training, validation, and test inputs can be extended XYZ (`.xyz`) or HDF5 (`.h5`) files supported by the data loader. Set `--energy_key` to the reference energy field used as the target.

For topology-decoupled training (`--topology_decoupling=YES`), each configuration must contain a per-atom `mol_ids` array (or the field specified by `--mol_ids_key`). If atomic-charge features are enabled, provide the per-atom array named by `--atomic_charge_key`, for example `pred_mbis_charge`. Evaluation inputs must include all model-specific features used during training. Ensure that target values and units are consistent across splits.

## Training

The following command is a starting template for a single energy component. Replace the file paths and target key with values from your dataset. Run it from the repository root.

```bash
python -m todmace.cli.run_train \
  --name="TODMACE_component" \
  --train_file="/path/to/train" \
  --valid_file="/path/to/valid" \
  --test_file="/path/to/test" \
  --energy_key="YOUR_ENERGY_KEY" \
  --model="TODMACE" \
  --topology_decoupling="YES" \
  --inter_types="PIEB" \
  --r_max_intra=5.0 \
  --r_max_inter=8.0 \
  --batch_size=16 \
  --max_num_epochs=250 \
  --device="cuda"
```

For atomic-charge features, add:
```bas
--use_atomic_charge="YES" --atomic_charge_key="pred_mbis_charge"
```

For the matched no-topology ablation, set `--topology_decoupling="NO"`. Use `python -m todmace.cli.run_train --help` to review all options; example hyperparameters are not universal recommendations.

## Evaluation

The `todmace.cli.eval_configs` utility is available for evaluating a single trained MACE or TOD-MACE model on extended XYZ configurations. It writes the predicted energy and forces to a new extended XYZ file. Run it from the repository root:

```bash
python -m todmace.cli.eval_configs \
  --configs="/path/to/configurations.xyz" \
  --model="/path/to/model.model" \
  --output="predictions.xyz" \
  --device="cuda"
```

For topology-decoupled models, each configuration must include a per-atom `mol_ids` array. If the model uses atomic-charge features, also provide the per-atom charge array (by default `pred_mbis_charge`; change its name with `--atomic_charge_key`). Models using a monomer-charge feature instead require the configuration-level `charge` field. Supply the features used when the model was trained. Run `python -m todmace.cli.eval_configs --help` from the repository root to see all options.

This command evaluates one model checkpoint. Use `todmace.TODMACEInteractionPredictor` for the combined DM-EDA or SAPT0 interaction-energy decomposition.

## Multipole-corrected EDA example

After installing the dependencies and placing the required model files in their configured directories, run this example from the repository root:

```python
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
    method="SAPT0",  # or "DM-EDA"
)
prediction, uncertainty, atomic_multipoles, multipolar_electrostatic = results
print(prediction)
```
The output should look like this:

```python
# DM-EDA
dm_eda_prediction = {
    "ES": -4.652841353208618,
    "EXREP": 2.0946417649586992,
    "POL": -0.7375388344128926,
    "CORR": -1.1282487427879466,
    "Total": -4.423987165450758,
}

# SAPT0
sapt0_prediction = {
    "ELST": -4.42702497511446,
    "EXCH": 1.7189744313557942,
    "IND": -0.6266575654347737,
    "DISP": -0.8094244217563762,
    "Total": -4.144132530949816,
}
```

## Citation

If you use TOD-MACE, please cite the relevant MACE publications and cite a TOD-MACE manuscript or publication when its bibliographic record is available. See the [ACEsuit/MACE repository](https://github.com/ACEsuit/mace) for the upstream implementation and project information.

```bibtex
@inproceedings{Batatia2022mace,
  title={{MACE}: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields},
  author={Ilyes Batatia and David Peter Kovacs and Gregor N. C. Simm and Christoph Ortner and Gabor Csanyi},
  booktitle={Advances in Neural Information Processing Systems},
  editor={Alice H. Oh and Alekh Agarwal and Danielle Belgrave and Kyunghyun Cho},
  year={2022},
  url={https://openreview.net/forum?id=YPpSngE-ZU}
}

@misc{Batatia2022Design,
  title={The Design Space of E(3)-Equivariant Atom-Centered Interatomic Potentials},
  author={Batatia, Ilyes and Batzner, Simon and Kov{\'a}cs, D{\'a}vid P{\'e}ter and Musaelian, Albert and Simm, Gregor N. C. and Drautz, Ralf and Ortner, Christoph and Kozinsky, Boris and Cs{\'a}nyi, G{\'a}bor},
  year={2022},
  number={arXiv:2205.06643},
  eprint={2205.06643},
  eprinttype={arxiv},
  doi={10.48550/arXiv.2205.06643},
  archiveprefix={arXiv}
}
```

## License and acknowledgements

The upstream MACE MIT License and its copyright notice are retained in [`LICENSE.md`](LICENSE.md). [`MIT.md`](MIT.md) provides the license link used by source comments. These notices do not replace the terms that may apply to third-party code, datasets, or model weights. TOD-MACE is an independent research project and is not an official ACEsuit release.
