"""Shared, pure terminal renderers for training lifecycle records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
import math


def _number(value: float | None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        raise ValueError("boolean is not a numeric observation")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("numeric observations must be finite")
    return f"{number:.6g}"


@dataclass(frozen=True)
class EpochSummary:
    task: str
    epoch: int
    total_epochs: int
    optimizer_update: int | None
    train_loss: float | None
    components: Mapping[str, float | None]
    validation: Mapping[str, float | None]
    monitor: str | None
    monitor_value: float | None
    best_epoch: int | None
    best_value: float | None
    lr_groups: Mapping[str, float | None]
    elapsed_seconds: float


class EpochLossAccumulator:
    """Sum applied training objectives without per-step device synchronization."""

    def __init__(self) -> None:
        self._total = None
        self.updates = 0

    def add(self, value) -> None:
        detached = value.detach()
        if self._total is None:
            self._total = detached
        else:
            self._total = self._total + detached.to(dtype=self._total.dtype, device=self._total.device)
        self.updates += 1

    def mean(self) -> float | None:
        if self._total is None or self.updates == 0:
            return None
        number = float((self._total / self.updates).item())
        if not math.isfinite(number):
            raise ValueError("epoch objective mean must be finite")
        return number


def format_epoch_summary(record: EpochSummary) -> str:
    fields = [
        "[Info]", f"{record.task} train: epoch_complete",
        f"epoch={record.epoch}/{record.total_epochs}",
        f"update={record.optimizer_update if record.optimizer_update is not None else 'n/a'}",
        f"loss={_number(record.train_loss)}",
    ]
    for name, value in record.components.items():
        fields.append(f"{name}={_number(value)}")
    for name, value in record.validation.items():
        fields.append(f"{name}={_number(value)}")
    if any(
        value is not None
        for value in (
            record.monitor,
            record.monitor_value,
            record.best_epoch,
            record.best_value,
        )
    ):
        fields.extend(
            [
                f"monitor={record.monitor if record.monitor is not None else 'n/a'}",
                f"monitor_value={_number(record.monitor_value)}",
                f"best_epoch={record.best_epoch if record.best_epoch is not None else 'n/a'}",
                f"best_value={_number(record.best_value)}",
            ]
        )
    for name, value in record.lr_groups.items():
        label = (
            name
            if name == "lr" or name.endswith("_lr")
            else f"{name}_lr"
        )
        fields.append(f"{label}={_number(value)}")
    fields.append(f"elapsed={_number(record.elapsed_seconds)}s")
    return " ".join(fields)


def format_training_start(
    task: str,
    *,
    resuming: bool,
    start_epoch: int,
    total_epochs: int,
    optimizer_update: int | None,
    schedule: str,
    warmup_epochs: float,
    validation_every: int | None,
    monitor: str | None,
    direction: str | None,
    selection: str,
    stopping_policy: str,
    patience_epochs: int | None,
) -> str:
    if selection not in ("monitor", "final_latest"):
        raise ValueError("selection must be 'monitor' or 'final_latest'")
    if selection == "monitor" and (not monitor or not direction):
        raise ValueError("monitor selection requires monitor and direction")
    if selection == "final_latest" and (monitor is not None or direction is not None):
        raise ValueError("final/latest selection has no monitor or direction")
    if stopping_policy not in ("horizon", "patience"):
        raise ValueError("stopping_policy must be 'horizon' or 'patience'")
    if stopping_policy == "patience":
        if not isinstance(patience_epochs, int) or patience_epochs < 1:
            raise ValueError("patience stopping requires a positive patience_epochs")
    elif patience_epochs is not None:
        raise ValueError("horizon stopping has no patience_epochs")
    if not schedule:
        raise ValueError("schedule must be named")
    state = "resumed" if resuming else "started"
    fields = [
        f"[Info] {task} train: {state} epoch={start_epoch}/{total_epochs}",
        f"update={optimizer_update if optimizer_update is not None else 'n/a'}",
        f"schedule={schedule}",
        f"warmup_epochs={_number(warmup_epochs)}",
        f"validation_every={validation_every if validation_every is not None else 'n/a'}",
    ]
    if selection == "monitor":
        fields.extend([f"monitor={monitor}", f"direction={direction}"])
    fields.extend([f"selection={selection}", f"stopping={stopping_policy}"])
    if stopping_policy == "patience":
        fields.append(f"patience_epochs={patience_epochs}")
    return " ".join(fields)


def format_selection(
    task: str,
    *,
    epoch: int,
    monitor: str,
    direction: str,
    value: float,
    checkpoint: Path,
) -> str:
    if not monitor or not direction:
        raise ValueError("selection requires monitor and direction")
    return (
        f"[Info] {task} train: selected_best epoch={epoch} monitor={monitor} "
        f"direction={direction} value={_number(value)} checkpoint={checkpoint}"
    )


def format_training_end(
    task: str,
    *,
    status: str,
    reason: str,
    epoch: int,
    optimizer_update: int | None,
    selection: str,
    monitor: str | None,
    best_epoch: int | None,
    best_value: float | None,
) -> str:
    if selection not in ("monitor", "final_latest"):
        raise ValueError("selection must be 'monitor' or 'final_latest'")
    if selection == "final_latest" and (
        monitor is not None or best_epoch is not None or best_value is not None
    ):
        raise ValueError("final/latest selection has no monitor or best observation")
    if selection == "monitor" and not monitor:
        raise ValueError("monitor selection requires a monitor")
    fields = [
        f"[Info] {task} train: finished status={status} reason={reason}",
        f"epoch={epoch}",
        f"update={optimizer_update if optimizer_update is not None else 'n/a'}",
        f"selection={selection}",
    ]
    if selection == "monitor":
        fields.extend(
            [
                f"monitor={monitor}",
                f"best_epoch={best_epoch if best_epoch is not None else 'n/a'}",
                f"best_value={_number(best_value)}",
            ]
        )
    return " ".join(fields)
