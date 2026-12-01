from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from hydra.utils import instantiate
from lightning import LightningDataModule
from omegaconf import DictConfig
from sklearn.model_selection import StratifiedGroupKFold
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, Subset, WeightedRandomSampler


if TYPE_CHECKING:
    from collections.abc import Iterable

    from lymph_nodes.typing import Metadata, TileEmbeddingsInput


class ConcatDatasetWithMetadata(ConcatDataset):
    def __init__(self, datasets: list) -> None:
        super().__init__(datasets)
        self.datasets = datasets

    @property
    def labels(self) -> np.ndarray:
        return np.concatenate([ds.labels for ds in self.datasets])

    @property
    def groups(self) -> np.ndarray:
        return np.concatenate([ds.groups for ds in self.datasets])

    @property
    def tile_group_ids(self) -> np.ndarray:
        group_ids = []
        for dataset_idx, ds in enumerate(self.datasets):
            group_ids.extend([dataset_idx] * len(ds))
        return np.array(group_ids, dtype=np.int8)


class DataModule(LightningDataModule):
    def __init__(
        self,
        batch_size: int,
        num_workers: int = 0,
        kfold_splits: int | None = None,
        k: int | None = None,
        pos_weight: float = 1.0,
        sampler_num_samples: int | None = None,
        use_5class_sampler: bool = False,
        pos_weight_5class: float = 0.5,
        fnbrno_brownish_weight: float = 0.15,
        mmci_brownish_weight: float = 0.15,
        fnbrno_non_brownish_weight: float = 0.1,
        mmci_non_brownish_weight: float = 0.1,
        **datasets: DictConfig,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.kfold_splits = kfold_splits
        self.k = k
        self.pos_weight = pos_weight
        self.sampler_num_samples = sampler_num_samples
        self.use_5class_sampler = use_5class_sampler
        self.pos_weight_5class = pos_weight_5class
        self.fnbrno_brownish_weight = fnbrno_brownish_weight
        self.mmci_brownish_weight = mmci_brownish_weight
        self.fnbrno_non_brownish_weight = fnbrno_non_brownish_weight
        self.mmci_non_brownish_weight = mmci_non_brownish_weight
        self.datasets_cfg = datasets

    def setup(self, stage: str) -> None:
        match stage:
            case "fit" | "validate":
                if self.use_5class_sampler and "train_pos" in self.datasets_cfg:
                    ds_pos = instantiate(self.datasets_cfg["train_pos"])
                    ds_fnbrno_brownish = instantiate(
                        self.datasets_cfg["train_fnbrno_brownish"]
                    )
                    ds_mmci_brownish = instantiate(
                        self.datasets_cfg["train_mmci_brownish"]
                    )
                    ds_fnbrno_non_brownish = instantiate(
                        self.datasets_cfg["train_fnbrno_non_brownish"]
                    )
                    ds_mmci_non_brownish = instantiate(
                        self.datasets_cfg["train_mmci_non_brownish"]
                    )

                    dataset = ConcatDatasetWithMetadata(
                        [
                            ds_pos,
                            ds_fnbrno_brownish,
                            ds_mmci_brownish,
                            ds_fnbrno_non_brownish,
                            ds_mmci_non_brownish,
                        ]
                    )
                else:
                    dataset = instantiate(self.datasets_cfg["train"])

                if self.kfold_splits is not None:
                    assert self.k is not None

                    sgkf = StratifiedGroupKFold(
                        n_splits=self.kfold_splits,
                        shuffle=True,
                        random_state=42,
                    )

                    indices = np.arange(len(dataset))
                    splits = list(
                        sgkf.split(
                            indices,
                            dataset.labels,
                            dataset.groups,
                        )
                    )

                    train_idx, val_idx = splits[self.k - 1]

                    self.train = Subset(dataset, train_idx)
                    self.val = Subset(dataset, val_idx)
                else:
                    self.train = dataset
                    self.val = instantiate(self.datasets_cfg["val"])

                if self.use_5class_sampler:
                    self._train_sampler = _build_weighted_sampler_5class(
                        self.train,
                        self.pos_weight_5class,
                        self.fnbrno_brownish_weight,
                        self.mmci_brownish_weight,
                        self.fnbrno_non_brownish_weight,
                        self.mmci_non_brownish_weight,
                        self.sampler_num_samples,
                    )
                else:
                    self._train_sampler = _build_weighted_sampler(
                        self.train, self.pos_weight, self.sampler_num_samples
                    )

            case "test":
                self.test = instantiate(self.datasets_cfg["test"])
            case "predict":
                if "predict" in self.datasets_cfg:
                    self.predict = instantiate(self.datasets_cfg["predict"])
                else:
                    self.predict = None

    def train_dataloader(self) -> Iterable[TileEmbeddingsInput]:
        return DataLoader(
            self.train,
            batch_size=self.batch_size,
            sampler=self._train_sampler,
            drop_last=True,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
            persistent_workers=self.num_workers > 0,
            prefetch_factor=4 if self.num_workers > 0 else None,
            pin_memory=True,
        )

    def val_dataloader(self) -> Iterable[TileEmbeddingsInput]:
        return DataLoader(
            self.val,
            batch_size=self.batch_size * 4,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
            persistent_workers=self.num_workers > 0,
            prefetch_factor=4 if self.num_workers > 0 else None,
            pin_memory=True,
        )

    def test_dataloader(self) -> Iterable[TileEmbeddingsInput]:
        return DataLoader(
            self.test,
            batch_size=self.batch_size,
            collate_fn=collate_fn,
            num_workers=self.num_workers,
        )

    def predict_dataloader(self) -> Iterable[TileEmbeddingsInput] | None:
        if self.predict is None:
            return None
        return DataLoader(
            self.predict,
            batch_size=self.batch_size,
            collate_fn=collate_fn,
            num_workers=self.num_workers,
        )


def _build_weighted_sampler(
    dataset: Subset | Any,
    pos_weight: float,
    num_samples: int | None,
) -> WeightedRandomSampler:
    """Build a WeightedRandomSampler that oversamples the minority class."""
    if isinstance(dataset, Subset):
        labels = np.asarray(dataset.dataset.labels)[dataset.indices]
    else:
        labels = np.asarray(dataset.labels)

    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos

    w_pos = (1.0 / n_pos) * pos_weight if n_pos > 0 else 0.0
    w_neg = 1.0 / n_neg if n_neg > 0 else 0.0

    sample_weights = torch.tensor(
        np.where(labels == 1, w_pos, w_neg),
        dtype=torch.float32,
    )
    del labels

    if num_samples is None:
        num_samples = len(sample_weights)

    return WeightedRandomSampler(
        sample_weights,
        num_samples=num_samples,
        replacement=True,
    )


def _build_weighted_sampler_3class(
    dataset: Subset | Any,
    pos_weight: float,
    brownish_weight: float,
    non_brownish_weight: float,
    num_samples: int | None,
) -> WeightedRandomSampler:
    """Build a WeightedRandomSampler for 3-class balanced sampling."""
    if isinstance(dataset, Subset):
        group_ids = np.asarray(dataset.dataset.tile_group_ids)[dataset.indices]
    else:
        group_ids = np.asarray(dataset.tile_group_ids)

    n_pos = int((group_ids == 0).sum())
    n_brownish = int((group_ids == 1).sum())
    n_non_brownish = int((group_ids == 2).sum())

    w_pos = (pos_weight / n_pos) if n_pos > 0 else 0.0
    w_brownish = (brownish_weight / n_brownish) if n_brownish > 0 else 0.0
    w_non_brownish = (
        (non_brownish_weight / n_non_brownish) if n_non_brownish > 0 else 0.0
    )

    sample_weights = torch.tensor(
        np.where(
            group_ids == 0,
            w_pos,
            np.where(group_ids == 1, w_brownish, w_non_brownish),
        ),
        dtype=torch.float32,
    )

    if num_samples is None:
        num_samples = len(sample_weights)

    return WeightedRandomSampler(
        sample_weights,
        num_samples=num_samples,
        replacement=True,
    )


def _build_weighted_sampler_5class(
    dataset: Subset | Any,
    pos_weight: float,
    fnbrno_brownish_weight: float,
    mmci_brownish_weight: float,
    fnbrno_non_brownish_weight: float,
    mmci_non_brownish_weight: float,
    num_samples: int | None,
) -> WeightedRandomSampler:
    """Build a WeightedRandomSampler for 5-class balanced sampling with institute separation."""
    if isinstance(dataset, Subset):
        group_ids = np.asarray(dataset.dataset.tile_group_ids)[dataset.indices]
    else:
        group_ids = np.asarray(dataset.tile_group_ids)

    n_pos = int((group_ids == 0).sum())
    n_fnbrno_brownish = int((group_ids == 1).sum())
    n_mmci_brownish = int((group_ids == 2).sum())
    n_fnbrno_non_brownish = int((group_ids == 3).sum())
    n_mmci_non_brownish = int((group_ids == 4).sum())

    w_pos = (pos_weight / n_pos) if n_pos > 0 else 0.0
    w_fnbrno_brownish = (
        (fnbrno_brownish_weight / n_fnbrno_brownish) if n_fnbrno_brownish > 0 else 0.0
    )
    w_mmci_brownish = (
        (mmci_brownish_weight / n_mmci_brownish) if n_mmci_brownish > 0 else 0.0
    )
    w_fnbrno_non_brownish = (
        (fnbrno_non_brownish_weight / n_fnbrno_non_brownish)
        if n_fnbrno_non_brownish > 0
        else 0.0
    )
    w_mmci_non_brownish = (
        (mmci_non_brownish_weight / n_mmci_non_brownish)
        if n_mmci_non_brownish > 0
        else 0.0
    )

    sample_weights = torch.tensor(
        np.select(
            [
                group_ids == 0,
                group_ids == 1,
                group_ids == 2,
                group_ids == 3,
                group_ids == 4,
            ],
            [
                w_pos,
                w_fnbrno_brownish,
                w_mmci_brownish,
                w_fnbrno_non_brownish,
                w_mmci_non_brownish,
            ],
        ),
        dtype=torch.float32,
    )

    if num_samples is None:
        num_samples = len(sample_weights)

    return WeightedRandomSampler(
        sample_weights,
        num_samples=num_samples,
        replacement=True,
    )


def collate_fn(
    batch: list[tuple[Tensor, Tensor, Metadata]],
) -> tuple[Tensor, Tensor, list[Metadata]]:
    inputs, labels, metadatas = zip(*batch, strict=False)
    return torch.stack(inputs), torch.stack(labels), list(metadatas)
