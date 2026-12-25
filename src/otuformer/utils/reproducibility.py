"""Reversible RNG, loader-generator and deterministic-kernel helpers."""

from __future__ import annotations

import inspect
import os
import random
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from functools import wraps

import numpy as np
import torch

_ALLOWED_STATE_KEYS = frozenset({"python", "numpy", "torch", "cuda", "mps"})
_CUDA_WORKSPACES = frozenset({":4096:8", ":16:8"})


def seed_rngs(seed: int) -> None:
    """Seed Python, NumPy and PyTorch's global CPU/CUDA streams."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _valid_tensor_state(value: object, *, label: str) -> torch.Tensor:
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.uint8
        or value.dim() != 1
        or value.numel() == 0
        or value.device.type != "cpu"
    ):
        raise ValueError(f"{label} must be a nonempty 1-D CPU uint8 tensor")
    return value


def _valid_torch_state(value: object, *, label: str) -> torch.Tensor:
    tensor = _valid_tensor_state(value, label=label)
    try:
        torch.Generator().set_state(tensor)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"{label} is not a valid PyTorch RNG state") from exc
    return tensor


def capture_rng_state(device: torch.device | None = None) -> dict[str, object]:
    """Capture Python, NumPy and PyTorch RNG streams for later restoration.

    The default key set keeps the historical ``python/numpy/torch`` (plus
    available ``cuda``) serialized shape. An explicit accelerator device
    additionally captures that device's stream.
    """
    if device is not None and not isinstance(device, torch.device):
        raise TypeError("device must be a torch.device or None")
    state: dict[str, object] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = [item.clone() for item in torch.cuda.get_rng_state_all()]
    elif device is not None and device.type == "cuda":
        raise RuntimeError("CUDA RNG state cannot be captured without CUDA")
    if device is not None and device.type == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS RNG state cannot be captured without MPS")
        state["mps"] = torch.mps.get_rng_state().clone()
    return state


def restore_rng_state(state: Mapping[str, object]) -> None:
    """Validate and restore a mapping produced by :func:`capture_rng_state`.
    """
    if not isinstance(state, Mapping):
        raise ValueError("RNG state must be a mapping")
    unknown = set(state) - _ALLOWED_STATE_KEYS
    missing = {"python", "numpy", "torch"} - set(state)
    if unknown:
        raise ValueError(f"RNG state has unknown keys: {sorted(unknown)}")
    if missing:
        raise ValueError(f"RNG state is missing keys: {sorted(missing)}")

    python_state = state["python"]
    try:
        random.Random().setstate(python_state)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid Python RNG state") from exc
    numpy_state = state["numpy"]
    try:
        np.random.RandomState().set_state(numpy_state)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid NumPy RNG state") from exc
    torch_state = _valid_torch_state(state["torch"], label="torch RNG state")

    cuda_state = state.get("cuda")
    if cuda_state is not None:
        if not isinstance(cuda_state, (list, tuple)) or not cuda_state:
            raise ValueError("cuda RNG state must be a nonempty sequence")
        for index, entry in enumerate(cuda_state):
            _valid_tensor_state(entry, label=f"cuda RNG state[{index}]")
    mps_state = state.get("mps")
    if mps_state is not None:
        _valid_tensor_state(mps_state, label="mps RNG state")
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS RNG state cannot be restored without MPS")

    prior_python = random.getstate()
    prior_numpy = np.random.get_state()
    prior_torch = torch.get_rng_state()
    prior_cuda = None
    if cuda_state is not None and torch.cuda.is_available():
        prior_cuda = torch.cuda.get_rng_state_all()
        if len(cuda_state) != len(prior_cuda):
            raise ValueError(
                "cuda RNG state does not match the available CUDA device count"
            )
        for index, (entry, current) in enumerate(zip(cuda_state, prior_cuda)):
            if entry.numel() != current.numel():
                raise ValueError(
                    f"cuda RNG state[{index}] is not a valid PyTorch RNG state"
                )
    prior_mps = None
    if mps_state is not None:
        prior_mps = torch.mps.get_rng_state()
        if mps_state.numel() != prior_mps.numel():
            raise ValueError("mps RNG state is not a valid PyTorch RNG state")

    try:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if prior_cuda is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        if prior_mps is not None:
            torch.mps.set_rng_state(mps_state)
    except BaseException:
        random.setstate(prior_python)
        np.random.set_state(prior_numpy)
        torch.set_rng_state(prior_torch)
        if prior_cuda is not None:
            torch.cuda.set_rng_state_all(prior_cuda)
        if prior_mps is not None:
            torch.mps.set_rng_state(prior_mps)
        raise

@contextmanager
def isolated_rng(device: torch.device | None = None) -> Iterator[None]:
    """Run a block without leaking RNG changes, including on exceptions."""
    state = capture_rng_state(device)
    try:
        yield
    finally:
        restore_rng_state(state)


def loader_generator(
    seed: int, state: torch.Tensor | None = None
) -> torch.Generator:
    """Create a seeded CPU DataLoader generator, optionally resuming state."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    if state is not None:
        validated = _valid_torch_state(state, label="loader generator state")
        generator.set_state(validated.clone())
    return generator


def seed_dataloader_worker(worker_id: int) -> None:
    """Seed Python and NumPy for a DataLoader worker from PyTorch's base seed."""
    seed = int(torch.initial_seed()) % (2**32)
    random.seed(seed)
    np.random.seed(seed)


REPRODUCIBILITY_SETTINGS_KEYS = frozenset(
    {
        "seed",
        "deterministic",
        "backend",
        "torch_version",
        "batch_size",
        "num_workers",
        "cpu_threads",
        "recovery_boundary",
    }
)


def make_reproducibility_settings(
    *,
    seed: int,
    deterministic: bool,
    backend: str,
    batch_size: int,
    num_workers: int,
    cpu_threads: int | None = None,
) -> dict[str, object]:
    """Build the exact A2 optional reproducibility settings mapping."""
    return validate_reproducibility_settings(
        {
            "seed": seed,
            "deterministic": deterministic,
            "backend": backend,
            "torch_version": torch.__version__,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "cpu_threads": torch.get_num_threads() if cpu_threads is None else cpu_threads,
            "recovery_boundary": "epoch",
        },
        label="reproducibility settings",
    )


def validate_reproducibility_settings(
    value: object, *, label: str = "reproducibility settings"
) -> dict[str, object]:
    """Validate one persisted A2 settings mapping without fabricating fields."""
    if not isinstance(value, Mapping) or set(value) != REPRODUCIBILITY_SETTINGS_KEYS:
        raise ValueError(
            f"{label} must contain exactly {sorted(REPRODUCIBILITY_SETTINGS_KEYS)}"
        )
    for key in ("seed", "batch_size", "num_workers", "cpu_threads"):
        item = value[key]
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{label}.{key} must be an integer")
        if item < 0 if key in ("seed", "num_workers") else item < 1:
            raise ValueError(f"{label}.{key} is out of range")
    if not isinstance(value["deterministic"], bool):
        raise ValueError(f"{label}.deterministic must be a boolean")
    for key in ("backend", "torch_version"):
        if not isinstance(value[key], str) or not value[key]:
            raise ValueError(f"{label}.{key} must be non-empty text")
    if value["backend"] not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"{label}.backend must be cpu, cuda or mps")
    if value["recovery_boundary"] != "epoch":
        raise ValueError(f"{label}.recovery_boundary must be 'epoch'")
    return {
        "seed": int(value["seed"]),
        "deterministic": bool(value["deterministic"]),
        "backend": str(value["backend"]),
        "torch_version": str(value["torch_version"]),
        "batch_size": int(value["batch_size"]),
        "num_workers": int(value["num_workers"]),
        "cpu_threads": int(value["cpu_threads"]),
        "recovery_boundary": "epoch",
    }


def validate_loader_rng_state(
    value: object, *, label: str = "loader RNG state"
) -> torch.Tensor:
    return _valid_torch_state(value, label=label)


def validate_rng_tensor_state(
    value: object, *, label: str = "RNG state"
) -> torch.Tensor:
    """Validate serialized RNG bytes without requiring the origin backend."""
    return _valid_tensor_state(value, label=label)


def inherit_replay_options(
    saved_settings: object,
    *,
    requested: Mapping[str, object],
    explicit: set[str] | frozenset[str],
) -> dict[str, object]:
    """Inherit omitted replay options from saved A2 settings; explicit wins."""
    options = dict(requested)
    if not isinstance(saved_settings, Mapping):
        return options
    try:
        saved = validate_reproducibility_settings(saved_settings)
    except ValueError:
        return options
    names = set(explicit)
    aliases = {
        "seed": ("seed",),
        "deterministic": ("deterministic",),
        "batch_size": ("batch_size",),
        "num_workers": ("num_workers",),
        "cpu_threads": ("cpu_threads", "cpus"),
        "device": ("device", "backend"),
    }
    for option, saved_key in (
        ("seed", "seed"),
        ("deterministic", "deterministic"),
        ("batch_size", "batch_size"),
        ("num_workers", "num_workers"),
        ("cpu_threads", "cpu_threads"),
    ):
        if not names.intersection(aliases[option]):
            options[option] = saved[saved_key]
    if not names.intersection(aliases["device"]):
        options["device"] = saved["backend"]
    return options


def validate_runtime_rng_state(
    state: object,
    *,
    label: str = "rng_state",
    backend: str | None = None,
) -> None:
    """Validate saved runtime RNG streams without checking target hardware."""
    if not isinstance(state, Mapping):
        raise ValueError(f"{label} must be a mapping")
    legacy = {key: state[key] for key in _ALLOWED_STATE_KEYS if key in state}
    missing = {"python", "numpy", "torch"} - set(legacy)
    if missing:
        raise ValueError(f"{label} is invalid: missing keys: {sorted(missing)}")
    try:
        random.Random().setstate(legacy["python"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is invalid: invalid Python RNG state") from exc
    try:
        np.random.RandomState().set_state(legacy["numpy"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is invalid: invalid NumPy RNG state") from exc
    try:
        _valid_torch_state(legacy["torch"], label="torch RNG state")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is invalid: {exc}") from exc
    cuda = legacy.get("cuda")
    if cuda is not None:
        if not isinstance(cuda, (list, tuple)) or not cuda:
            raise ValueError(
                f"{label} is invalid: cuda RNG state must be a nonempty sequence"
            )
        for index, entry in enumerate(cuda):
            try:
                validate_rng_tensor_state(
                    entry, label=f"cuda RNG state[{index}]"
                )
            except ValueError as exc:
                raise ValueError(f"{label} is invalid: {exc}") from exc
    if backend == "cuda" and cuda is None:
        raise ValueError(
            f"{label} is missing the CUDA RNG state required for backend 'cuda'"
        )
    mps = legacy.get("mps")
    if mps is not None:
        try:
            validate_rng_tensor_state(mps, label="mps RNG state")
        except ValueError as exc:
            raise ValueError(f"{label} is invalid: {exc}") from exc
    if backend == "mps" and mps is None:
        raise ValueError(
            f"{label} is missing the MPS RNG state required for backend 'mps'"
        )


def prepare_runtime_rng_state_for_target(
    state: object,
    *,
    label: str = "rng_state",
    target_backend: str,
    saved_backend: str | None = None,
    warn: bool = True,
) -> dict[str, object]:
    """Return a target-filtered restore copy after structural validation."""
    validate_runtime_rng_state(state, label=label, backend=saved_backend)
    assert isinstance(state, Mapping)
    copy = {key: state[key] for key in ("python", "numpy", "torch")}
    cuda = state.get("cuda")
    if cuda is not None:
        if target_backend == "cuda":
            copy["cuda"] = cuda
        elif warn:
            print(
                f"[Info] {label}: saved CUDA RNG streams are not applied on "
                f"target device {target_backend!r}; their structure was validated."
            )
    mps = state.get("mps")
    if mps is not None:
        if target_backend == "mps":
            copy["mps"] = mps
        elif warn:
            print(
                f"[Info] {label}: saved MPS RNG stream is not applied on "
                f"target device {target_backend!r}; its structure was validated."
            )
    device = torch.device("mps") if target_backend == "mps" else torch.device("cpu")
    try:
        with isolated_rng(device):
            restore_rng_state(copy)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{label} is invalid: {exc}") from exc
    return copy


def validate_resume_reproducibility(
    saved_settings: object,
    saved_loader: object,
    *,
    current_settings: Mapping[str, object],
    label: str,
) -> tuple[dict[str, object] | None, torch.Tensor | None]:
    """Validate legacy/strict reproducibility settings and loader RNG state."""
    current = validate_reproducibility_settings(
        current_settings, label=f"{label} current reproducibility settings"
    )
    saved_present = saved_settings is not None
    loader_present = saved_loader is not None
    if saved_present != loader_present and not saved_present:
        raise ValueError(
            f"{label} has an incomplete reproducibility payload: loader RNG state "
            "is present without reproducibility settings"
        )
    if not saved_present:
        strict = bool(current["deterministic"])
        if strict:
            raise ValueError(
                f"{label} strict replay requires saved reproducibility settings "
                "and loader RNG state"
            )
        print(
            f"[Warning] {label} has no saved reproducibility settings or loader "
            "RNG state; continuing best-effort with the legacy target-device policy."
        )
        return None, None
    saved = validate_reproducibility_settings(
        saved_settings, label=f"{label} saved reproducibility settings"
    )
    if not loader_present:
        raise ValueError(
            f"{label} has reproducibility settings but no loader RNG state "
            "(expected a saved loader rng_state)"
        )
    loader = validate_loader_rng_state(
        saved_loader, label=f"{label} saved loader RNG state"
    )
    strict = bool(current["deterministic"] or saved["deterministic"])
    conflicts = {
        key: (saved[key], current[key])
        for key in sorted(REPRODUCIBILITY_SETTINGS_KEYS)
        if saved[key] != current[key]
    }
    if conflicts:
        detail = ", ".join(
            f"{key} saved={left!r} current={right!r}"
            for key, (left, right) in conflicts.items()
        )
        if strict:
            raise ValueError(
                f"{label} strict replay conflicts with saved reproducibility "
                f"settings: {detail}"
            )
        print(
            f"[Warning] {label} reproducibility settings differ from the saved "
            f"run ({detail}); continuing best-effort."
        )
    return saved, loader



def resolve_deterministic_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve a strict device without silent accelerator fallback."""
    if isinstance(device, torch.device):
        requested = device.type
    else:
        requested = str(device or "auto").strip().lower()
        if requested not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError(f"unsupported strict device {requested!r}")
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("strict determinism requires an available CUDA device")
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("strict determinism requires an available MPS device")
    return torch.device(requested)


@contextmanager
def deterministic_context(
    enabled: bool, *, device: str | torch.device = "auto"
) -> Iterator[None]:
    """Optional strict deterministic runtime with explicit strict device checks."""
    if not enabled:
        yield
        return
    resolved = resolve_deterministic_device(device)
    with deterministic_runtime(True, device=resolved):
        yield


def preflight_deterministic_runtime(
    enabled: bool, *, device: str | torch.device = "auto"
) -> torch.device | None:
    """Validate strict runtime prerequisites before any output mutation."""
    if not enabled:
        return None
    resolved = resolve_deterministic_device(device)
    with deterministic_runtime(True, device=resolved):
        pass
    return resolved


def deterministic_entry(func: Callable) -> Callable:
    """Wrap a domain entry point from its deterministic/device argument or source."""
    signature = inspect.signature(func)

    @wraps(func)
    def wrapper(*args, **kwargs):
        bound = signature.bind_partial(*args, **kwargs)
        enabled = False
        device: str | torch.device = "auto"
        if "deterministic" in bound.arguments:
            enabled = bool(bound.arguments["deterministic"])
            device = bound.arguments.get("device", "auto") or "auto"
        elif bound.arguments:
            source = next(iter(bound.arguments.values()))
            if isinstance(source, Mapping):
                enabled = bool(source.get("deterministic", False))
                device = source.get("device", "auto") or "auto"
            else:
                enabled = bool(getattr(source, "deterministic", False))
                device = getattr(source, "device", "auto") or "auto"
        with deterministic_context(enabled, device=device):
            return func(*args, **kwargs)

    return wrapper


@contextmanager
def deterministic_runtime(enabled: bool, *, device: torch.device) -> Iterator[None]:
    """Temporarily enable strict PyTorch deterministic kernels, restoring flags."""
    if not isinstance(enabled, bool):
        raise TypeError("enabled must be a boolean")
    if not enabled:
        yield
        return
    if not isinstance(device, torch.device):
        raise TypeError("device must be a torch.device")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("strict CUDA determinism requires an available CUDA device")
        workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if workspace not in _CUDA_WORKSPACES:
            raise RuntimeError(
                "CUDA strict determinism requires CUBLAS_WORKSPACE_CONFIG=:4096:8 "
                "or :16:8 to be set before the process starts; otuformer does "
                "not modify the environment"
            )
    elif device.type == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("strict MPS determinism requires an available MPS device")
    elif device.type != "cpu":
        raise ValueError(f"unsupported strict device {device.type!r}")

    prior_enabled = torch.are_deterministic_algorithms_enabled()
    prior_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    prior_cudnn_deterministic = torch.backends.cudnn.deterministic
    prior_cudnn_benchmark = torch.backends.cudnn.benchmark
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=False)
        yield
    finally:
        torch.use_deterministic_algorithms(
            prior_enabled, warn_only=prior_warn_only
        )
        torch.backends.cudnn.deterministic = prior_cudnn_deterministic
        torch.backends.cudnn.benchmark = prior_cudnn_benchmark
