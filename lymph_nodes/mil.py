import torch
import torch.nn as nn
from lightning import LightningModule
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAUROC,
    BinaryF1Score,
    BinaryRecall,
    BinarySpecificity,
)

from lymph_nodes.mil_types import TileEmbeddingsInput
from lymph_nodes.modeling.aggregators import (
    ABMILAggregator,
    CLAMAggregator,
    MaxPoolingAggregator,
    TransMILAggregator,
)


_MIL_TYPES = ("max_pooling", "abmil", "transmil", "clam")


def _input_dim_for_foundation(foundation: str) -> int:
    match foundation:
        case "prov-gigapath" | "uni2_h":
            return 1536
        case "uni":
            return 1024
        case "virchow" | "virchow2":
            return 2560
        case _:
            raise ValueError(f"Unknown foundation model: {foundation}")


class LymphNodesMIL(LightningModule):
    def __init__(
        self,
        mil_type: str = "abmil",
        foundation: str = "prov-gigapath",
        lr: float = 1e-4,
        pos_weight: float = 1.0,
        bag_weight: float = 0.7,
        input_dim: int | None = None,
        max_bag_size: int | None = 10000,
        metrics_threshold: float = 0.5,
    ):
        """Initializes the attention MIL module for lymph nodes."""
        super().__init__()
        self.save_hyperparameters()

        if mil_type not in _MIL_TYPES:
            raise ValueError(f"mil_type must be one of {_MIL_TYPES}, got '{mil_type}'")

        if input_dim is None:
            input_dim = _input_dim_for_foundation(foundation)

        self.lr = lr
        self.mil_type = mil_type
        self.bag_weight = bag_weight
        self.max_bag_size = max_bag_size
        self.metrics_threshold = metrics_threshold

        match mil_type:
            case "max_pooling":
                self.aggregator = MaxPoolingAggregator()
            case "abmil":
                self.aggregator = ABMILAggregator(input_dim)
            case "transmil":
                self.aggregator = TransMILAggregator(input_dim)
            case "clam":
                self.aggregator = CLAMAggregator(input_dim)

        self.classifier = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(input_dim, 1))
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))

        metrics = MetricCollection(
            {
                "AUC": BinaryAUROC(),
                "accuracy": BinaryAccuracy(threshold=metrics_threshold),
                "sensitivity": BinaryRecall(threshold=metrics_threshold),
                "specificity": BinarySpecificity(threshold=metrics_threshold),
                "F1": BinaryF1Score(threshold=metrics_threshold),
            }
        )

        self.train_metrics = metrics.clone(prefix="train/")
        self.val_metrics = metrics.clone(prefix="val/")
        self.test_metrics = metrics.clone(prefix="test/")

    def forward(self, x):
        mask = x.abs().sum(dim=-1) > 1e-6  # (B, N)
        M, A = self.aggregator(x, mask)
        logits = self.classifier(M).squeeze(-1)
        return logits, A

    def training_step(self, batch: TileEmbeddingsInput, batch_idx: int):
        features, label, _ = batch

        if self.max_bag_size and features.size(1) > self.max_bag_size:
            chunks = features.split(self.max_bag_size, dim=1)
            valid_chunks = []

            for c in chunks:
                if (c.abs().sum(dim=-1) > 1e-6).any():
                    valid_chunks.append(c)

            if not valid_chunks:
                valid_chunks = [chunks[0]]
            idx = torch.randint(0, len(valid_chunks), (1,)).item()
            features = valid_chunks[idx]

        logits, A = self(features)
        bag_loss = self.criterion(logits, label.float())

        if self.mil_type == "clam":
            inst_loss = self.aggregator.compute_instance_loss(features, A, label)
            loss = bag_loss + self.bag_weight * inst_loss
            self.log(
                "train/instance_loss",
                inst_loss,
                on_step=True,
                on_epoch=True,
                batch_size=len(label),
            )
        else:
            loss = bag_loss

        self.log(
            "train/loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(label),
        )

        probs = torch.sigmoid(logits)
        if probs.dim() == 0:
            probs = probs.unsqueeze(0)
        if label.dim() == 0:
            label = label.unsqueeze(0)

        self.train_metrics.update(probs, label.long())
        self.log_dict(self.train_metrics, on_step=False, on_epoch=True)

        return loss

    def _evaluate_chunks(self, features):
        chunks = features.split(self.max_bag_size, dim=1)
        logits_sum = torch.zeros(features.size(0), device=features.device)
        valid_chunk_count = torch.zeros(features.size(0), device=features.device)
        A_list = []

        for chunk in chunks:
            chunk_mask = chunk.abs().sum(dim=-1) > 1e-6  # (B, N_chunk)
            has_valid = chunk_mask.any(dim=-1)  # (B,)

            if not has_valid.any():
                A_list.append(
                    torch.zeros(chunk.size(0), chunk.size(1), device=chunk.device)
                )
                continue

            chunk_logits, chunk_A = self(chunk)

            logits_sum += torch.where(
                has_valid, chunk_logits, torch.zeros_like(chunk_logits)
            )
            valid_chunk_count += has_valid.float()

            chunk_A = torch.where(
                has_valid.unsqueeze(1), chunk_A, torch.zeros_like(chunk_A)
            )
            A_list.append(chunk_A)

        logits = logits_sum / valid_chunk_count.clamp(min=1.0)

        fallback_logits, _ = self(chunks[0])
        logits = torch.where(valid_chunk_count > 0, logits, fallback_logits)

        attention_weights = torch.cat(A_list, dim=1)

        return logits, attention_weights

    def validation_step(self, batch: TileEmbeddingsInput, batch_idx: int):
        features, label, _ = batch

        if self.max_bag_size and features.size(1) > self.max_bag_size:
            logits, _ = self._evaluate_chunks(features)
        else:
            logits, _ = self(features)

        loss = self.criterion(logits, label.float())
        probs = torch.sigmoid(logits)

        if probs.dim() == 0:
            probs = probs.unsqueeze(0)
        if label.dim() == 0:
            label = label.unsqueeze(0)

        self.val_metrics.update(probs, label.long())
        self.log("val/loss", loss, prog_bar=True, batch_size=len(label))
        self.log_dict(self.val_metrics, on_step=False, on_epoch=True, prog_bar=True)

    def test_step(self, batch: TileEmbeddingsInput, batch_idx: int):
        features, label, _ = batch

        if self.max_bag_size and features.size(1) > self.max_bag_size:
            logits, _ = self._evaluate_chunks(features)
        else:
            logits, _ = self(features)

        probs = torch.sigmoid(logits)
        if probs.dim() == 0:
            probs = probs.unsqueeze(0)
        if label.dim() == 0:
            label = label.unsqueeze(0)

        self.test_metrics.update(probs, label.long())
        self.log_dict(self.test_metrics, on_step=False, on_epoch=True)

    def predict_step(self, batch: TileEmbeddingsInput, batch_idx: int):
        features, label, metadatas = batch  # metadatas: list[dict] from collate_fn

        if self.max_bag_size and features.size(1) > self.max_bag_size:
            logits, attention_weights = self._evaluate_chunks(features)
        else:
            logits, attention_weights = self(features)

        slide_probs = torch.sigmoid(logits)  # (B,)
        mask = features.abs().sum(dim=-1) > 1e-6  # (B, N_padded)

        out_metadatas = []
        for i, meta in enumerate(metadatas):
            valid = mask[i]  # (N_padded,)
            n_valid = int(valid.sum().item())

            A_i = attention_weights[i].squeeze()

            if A_i.dim() > 1:
                A_i = A_i[0]

            if A_i.shape[0] == valid.shape[0] + 1:
                A_i = A_i[1:]

            out_metadatas.append(
                {
                    "slide_id": meta["slide_id"],
                    "tile_x": meta["tile_x"][:n_valid],  # Tensor (N_valid,)
                    "tile_y": meta["tile_y"][:n_valid],  # Tensor (N_valid,)
                    "probs": A_i[valid].cpu(),  # Now strictly 1D Tensor (N_valid,)
                }
            )

        return {
            "slide_probs": slide_probs,
            "metadatas": out_metadatas,
            "labels": label,
        }

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=1e-3)
