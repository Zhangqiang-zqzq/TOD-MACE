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

When topology decoupling is enabled, the per-atom molecule identifier field mol_ids distinguishes intramolecular from intermolecular edges. The model can predict an energy label from extended XYZ or HDF5 datasets, including individual energy-decomposition terms. Supported intermolecular radial-basis options include PIEB and Bessel; atomic charges can also be supplied as node features.

Setting --topology_decoupling=NO reduces TOD-MACE to a flexible MACE variant in which the cutoff radius and radial-basis type can be specified independently for each interaction layer.

## Installation

Python 3.10 or 3.11 is recommended; the bundled MACE package supports Python 3.9 or later. Both MACE and TOD-MACE can run in the same environment. Choose a PyTorch build that matches your operating system and CUDA setup with the [official PyTorch selector](https://pytorch.org/get-started/locally/).

From the repository root, create the environment and install TOD-MACE and the D3 Python interface. The pinned NumPy and DFT-D3 wheels below support Python 3.9 or later and Linux systems with glibc 2.17 or later:

```bash
conda create -n todmace python=3.10 -y
conda activate todmace
python -m pip install --upgrade pip
# Run the PyTorch installation command from the selector here.
python -m pip install --only-binary=:all: --no-cache-dir "numpy==2.0.2" "dftd3==1.3.0"
python -m pip install -e .
```

The binary-only option prevents pip from falling back to a local Fortran build. This is especially useful on CentOS 7 and other glibc 2.17 systems. DFT-D3 1.4.0 wheels require a newer glibc, whereas DFT-D3 1.3.0 provides Python 3.9 and Python 3.10 wheels compatible with glibc 2.17. NumPy 2.0.2 also satisfies the NumPy 2 requirement of current matscipy releases while retaining Python 3.9 and glibc 2.17 support.

The project distribution is named todmace. The bundled MACE library is installed from mace_charge/ and remains importable as mace. The root-level todmace.py facade loads the TOD-MACE implementation from tod_mace/. When running commands from the repository root, no additional PYTHONPATH setting is needed. Check the imports with:

```bash
python -m pip check
python -c "import numpy, torch, e3nn, mace, todmace; from dftd3.interface import DispersionModel, RationalDampingParam; print('Imports OK; NumPy:', numpy.__version__, 'CUDA:', torch.cuda.is_available())"
```

## Atomic multipole training and datasets

For details on how to train the atomic multipole model, see [mace_charge/README.md](mace_charge/README.md).

All atomic datasets and energy decomposition analysis (EDA) datasets used in this project can be obtained from [XMU data repository](https://xacsdrive.xmu.edu.cn/f/2d134d108e474f47b561/).

## Data format

Training, validation, and test data can be provided as extended XYZ files with the .xyz extension or as HDF5 files with the .h5 extension. Set the --energy_key option to the reference energy field used as the target.

For topology-decoupled training (--topology_decoupling=YES), each configuration must contain a per-atom mol_ids array (or the field specified by --mol_ids_key). If atomic-charge features are enabled, provide the per-atom array named by --atomic_charge_key, for example pred_mbis_charge. Evaluation inputs must include all model-specific features used during training. Ensure that target values and units are consistent across splits.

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
```bash
--use_atomic_charge="YES" --atomic_charge_key="pred_mbis_charge"
```

For the matched no-topology ablation, set --topology_decoupling="NO". Use python -m todmace.cli.run_train --help to review all options; example hyperparameters are not universal recommendations.

## Testing EDA example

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
    method="DM-EDA",  # or "SAPT0"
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

The upstream MACE MIT License and its copyright notice are retained in [LICENSE.md](LICENSE.md). [MIT.md](MIT.md) provides the license link used by source comments. These notices do not replace the terms that may apply to third-party code, datasets, or model weights. TOD-MACE is an independent research project and is not an official ACEsuit release.
