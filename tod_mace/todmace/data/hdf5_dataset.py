from glob import glob
import os
from typing import List

import h5py
from torch.utils.data import ConcatDataset, Dataset

from todmace.data.atomic_data import AtomicData
from todmace.data.utils import Configuration
from todmace.tools.utils import AtomicNumberTable


class HDF5Dataset(Dataset):
    def __init__(
        self, file_path, r_max, z_table, atomic_dataclass=AtomicData, **kwargs
    ):
        super(HDF5Dataset, self).__init__()  # pylint: disable=super-with-arguments
        self.file_path = file_path
        self._file = None
        self._file_pid = None
        file_format = self.file.attrs.get("todmace_hdf5_format", "legacy")
        if isinstance(file_format, bytes):
            file_format = file_format.decode("utf-8")
        self.is_packed = str(file_format).startswith("packed_")
        if self.is_packed:
            self.batch_size = None
            self.length = int(self.file.attrs["num_configs"])
        else:
            batch_key = list(self.file.keys())[0]
            self.batch_size = len(self.file[batch_key].keys())
            self.length = len(self.file.keys()) * self.batch_size
        self.r_max = r_max
        self.z_table = z_table
        self.atomic_dataclass = atomic_dataclass
        try:
            self.drop_last = bool(self.file.attrs["drop_last"])
        except KeyError:
            self.drop_last = False
        self.kwargs = kwargs

    @property
    def file(self):
        current_pid = os.getpid()
        if self._file is None or self._file_pid != current_pid:
            # DataLoader workers may inherit the parent's dataset with fork.
            # Never reuse an h5py handle opened by another process.
            self._file = h5py.File(self.file_path, "r")
            self._file_pid = current_pid
        return self._file

    def __getstate__(self):
        _d = dict(self.__dict__)

        # An opened h5py.File cannot be pickled, so we must exclude it from the state
        _d["_file"] = None
        _d["_file_pid"] = None
        return _d

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if index < 0:
            index += self.length
        if index < 0 or index >= self.length:
            raise IndexError(index)
        if self.is_packed:
            return self._get_packed(index)

        # compute the index of the batch
        batch_index = index // self.batch_size
        config_index = index % self.batch_size
        grp = self.file["config_batch_" + str(batch_index)]
        subgrp = grp["config_" + str(config_index)]

        properties = {}
        property_weights = {}
        for key in subgrp["properties"]:
            properties[key] = unpack_value(subgrp["properties"][key][()])
        for key in subgrp["property_weights"]:
            property_weights[key] = unpack_value(subgrp["property_weights"][key][()])

        config = Configuration(
            atomic_numbers=subgrp["atomic_numbers"][()],
            positions=subgrp["positions"][()],
            properties=properties,
            weight=unpack_value(subgrp["weight"][()]),
            property_weights=property_weights,
            config_type=unpack_value(subgrp["config_type"][()]),
            pbc=unpack_value(subgrp["pbc"][()]),
            cell=unpack_value(subgrp["cell"][()]),
        )
        if config.head is None:
            config.head = self.kwargs.get("head")
        atomic_data = self.atomic_dataclass.from_config(
            config,
            z_table=self.z_table,
            cutoff=self.r_max,
            heads=self.kwargs.get("heads", ["Default"]),
            **{k: v for k, v in self.kwargs.items() if k != "heads"},
        )
        return atomic_data

    def _get_packed(self, index):
        start = int(self.file["atom_offsets"][index])
        stop = int(self.file["atom_offsets"][index + 1])
        properties = {}
        for name, group in self.file["properties"].items():
            if not bool(group["present"][index]):
                continue
            layout = group.attrs["layout"]
            if isinstance(layout, bytes):
                layout = layout.decode("utf-8")
            if layout == "atom":
                prop_start = int(group["offsets"][index])
                prop_stop = int(group["offsets"][index + 1])
                properties[name] = group["values"][prop_start:prop_stop]
            else:
                properties[name] = group["values"][index]

        requested_energy_key = self.kwargs.get("energy_key")
        stored_energy_key = self.file.attrs.get("energy_source_key")
        if isinstance(stored_energy_key, bytes):
            stored_energy_key = stored_energy_key.decode("utf-8")
        metadata_path = f"metadata/info/{requested_energy_key}"
        if requested_energy_key and metadata_path in self.file:
            metadata_group = self.file[metadata_path]
            if not bool(metadata_group["present"][index]):
                raise KeyError(
                    f"Configuration {index} has no '{requested_energy_key}' value."
                )
            properties["energy"] = metadata_group["values"][index]
        elif (
            requested_energy_key
            and stored_energy_key
            and requested_energy_key != stored_energy_key
        ):
            if metadata_path not in self.file:
                raise KeyError(
                    f"Requested energy_key '{requested_energy_key}', but this packed "
                    f"HDF5 was created with energy_key '{stored_energy_key}' and does "
                    "not contain the requested key in metadata. Re-preprocess with "
                    "--preserve_all_info=true."
                )

        property_weights = {
            name: float(dataset[index])
            for name, dataset in self.file["property_weights"].items()
        }
        cell = (
            self.file["cell"][index]
            if bool(self.file["cell_present"][index])
            else None
        )
        pbc = (
            self.file["pbc"][index]
            if bool(self.file["pbc_present"][index])
            else None
        )
        config_type = unpack_value(self.file["config_type"][index])
        head = unpack_value(self.file["head"][index])
        config = Configuration(
            atomic_numbers=self.file["atomic_numbers"][start:stop],
            positions=self.file["positions"][start:stop],
            properties=properties,
            weight=float(self.file["weight"][index]),
            property_weights=property_weights,
            config_type=config_type,
            pbc=pbc,
            cell=cell,
            head=head,
        )
        atomic_data = self.atomic_dataclass.from_config(
            config,
            z_table=self.z_table,
            cutoff=self.r_max,
            heads=self.kwargs.get("heads", ["Default"]),
            **{k: v for k, v in self.kwargs.items() if k != "heads"},
        )
        return atomic_data


def dataset_from_sharded_hdf5(
    files: List, z_table: AtomicNumberTable, r_max: float, **kwargs
):
    files = sorted(glob(files + "/*.h5") + glob(files + "/*.hdf5"))
    datasets = []
    for file in files:
        datasets.append(HDF5Dataset(file, z_table=z_table, r_max=r_max, **kwargs))
    full_dataset = ConcatDataset(datasets)
    return full_dataset


def unpack_value(value):
    value = value.decode("utf-8") if isinstance(value, bytes) else value
    return None if str(value) == "None" else value
