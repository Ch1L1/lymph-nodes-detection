import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning import LightningModule
from rationai.mlkit.metrics import LazyMetricDict
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryF1Score,
    BinaryRecall,
    BinaryROC,
    BinarySpecificity,
)


class FocalLoss(nn.Module):
    """Focal loss function for binary classification."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        return (alpha_t * (1.0 - p_t) ** self.gamma * bce).mean()


def _input_dim_for_foundation(foundation: str) -> int:
    match foundation:
        case "prov_gigapath" | "uni2_h":
            return 1536
        case "uni":
            return 1024
        case "virchow" | "virchow2":
            return 2560
        case _:
            raise ValueError(f"Unknown foundation model: {foundation}")


class PatchMLP(LightningModule):
    """Patch-level MLP classifier for tile embeddings."""

    def __init__(
        self,
        foundation: str = "prov-gigapath",
        hidden_dims: list[int] | None = None,
        dropout: float = 0.25,
        lr: float = 1e-4,
        pos_weight: float = 1.0,
        input_dim: int | None = None,
        loss: str = "bce",
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        metrics_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.metrics_threshold = metrics_threshold
        self.save_hyperparameters()

        if input_dim is None:
            input_dim = _input_dim_for_foundation(foundation)

        if hidden_dims is None:
            hidden_dims = [512, 256]

        self.lr = lr

        layers: list[nn.Module] = []
        in_features = input_dim

        layers.append(nn.BatchNorm1d(in_features))

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_features = hidden_dim
        layers.append(nn.Linear(in_features, 1))

        self.mlp = nn.Sequential(*layers)

        if loss == "focal":
            self.criterion: nn.Module = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        else:
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))

        metrics = MetricCollection(
            {
                "AUC": BinaryAUROC(),
                "accuracy": BinaryAccuracy(threshold=metrics_threshold),
                "sensitivity": BinaryRecall(threshold=metrics_threshold),
                "specificity": BinarySpecificity(threshold=metrics_threshold),
                "F1": BinaryF1Score(threshold=metrics_threshold),
                "PR_AUC": BinaryAveragePrecision(),
            }
        )
        self.train_metrics = metrics.clone(prefix="train/")
        self.val_metrics = metrics.clone(prefix="val/")
        self.test_metrics = LazyMetricDict(metrics.clone(prefix="test/"))
        self.test_metrics_collection = metrics.clone(prefix="test/")
        self.val_roc = BinaryROC()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x).squeeze(-1)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        embeddings, labels, _ = batch
        logits = self(embeddings)
        loss = self.criterion(logits, labels)

        self.log(
            "train/loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(labels),
        )

        probs = torch.sigmoid(logits)
        self.train_metrics.update(probs, labels.long())
        self.log_dict(self.train_metrics, on_step=False, on_epoch=True)

        return loss

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validation_step(self, batch: tuple, batch_idx: int) -> None:
        embeddings, labels, _ = batch
        logits = self(embeddings)
        loss = self.criterion(logits, labels)
        self.log("val/loss", loss, prog_bar=True, batch_size=len(labels))

        probs = torch.sigmoid(logits)
        self.val_metrics.update(probs, labels.long())
        self.log_dict(self.val_metrics, on_step=False, on_epoch=True, prog_bar=True)

        self.val_roc.update(probs, labels.long())

    def on_validation_epoch_end(self) -> None:
        _fpr, _tpr, thresholds = self.val_roc.compute()

        target_sensitivity = 0.98
        diff = torch.abs(_tpr - target_sensitivity)
        best_idx = torch.argmin(diff)

        optimal_threshold = thresholds[best_idx].item()

        self.log("val/optimal_threshold", optimal_threshold, sync_dist=True)

    # ------------------------------------------------------------------
    # Test
    # ------------------------------------------------------------------

    def on_test_start(self) -> None:
        """Runs exactly ONCE before the test loop starts."""
        for metric in self.test_metrics_collection.values():
            if hasattr(metric, "threshold"):
                metric.threshold = self.metrics_threshold

        self.test_step_outputs = []

    def test_step(self, batch: tuple, batch_idx: int) -> None:
        """This needs to be AS FAST AS POSSIBLE."""
        embeddings, labels, metadatas = batch
        logits = self(embeddings)
        probs = torch.sigmoid(logits)

        self.test_metrics_collection.update(probs, labels.long())

        self.test_step_outputs.append(
            {
                "probs": probs.detach().cpu(),
                "labels": labels.detach().cpu(),
                "slide_names": [m["slide_name"] for m in metadatas],
            }
        )

    def on_test_epoch_end(self) -> None:
        """Aggregate everything and calculate per-slide metrics ONCE."""
        slide_dict = {}
        for output in self.test_step_outputs:
            for prob, lbl, name in zip(
                output["probs"], output["labels"], output["slide_names"], strict=False
            ):
                if name not in slide_dict:
                    slide_dict[name] = {"probs": [], "labels": []}
                slide_dict[name]["probs"].append(prob)
                slide_dict[name]["labels"].append(lbl)

        for slide_name, data in slide_dict.items():
            slide_probs = torch.stack(data["probs"])
            slide_labels = torch.stack(data["labels"])

            self.test_metrics.update(slide_probs, slide_labels.long(), key=slide_name)

            try:
                for metric in self.test_metrics[slide_name].values():
                    if hasattr(metric, "threshold"):
                        metric.threshold = self.metrics_threshold
            except Exception:
                pass

        for slide_id, metrics_dict in self.test_metrics.compute().items():
            table = {k: v.item() for k, v in metrics_dict.items()}
            self.logger.log_table({"slide_id": slide_id, **table}, "test_metrics.json")

        self.log_dict(
            self.test_metrics_collection,
            on_epoch=True,
            add_dataloader_idx=False,
        )

        self.test_metrics.reset()
        self.val_roc.reset()
        self.test_step_outputs.clear()

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict_step(self, batch: tuple, batch_idx: int) -> dict:
        embeddings, labels, metadatas = batch
        logits = self(embeddings)
        probs = torch.sigmoid(logits)
        return {"probs": probs, "labels": labels, "metadatas": metadatas}

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)
