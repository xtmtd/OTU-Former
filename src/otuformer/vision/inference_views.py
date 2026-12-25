"""Shared base-first square inference view planning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def plan_inference_sizes(
    base_size: int, extra_sizes: Sequence[int], *, patch_size: int
) -> tuple[int, ...]:
    """Return the validated base-first ordered square inference sizes."""
    if isinstance(base_size, bool) or not isinstance(base_size, int):
        raise ValueError("base_size must be a positive integer")
    if isinstance(patch_size, bool) or not isinstance(patch_size, int):
        raise ValueError("patch_size must be a positive integer")
    if base_size <= 0 or patch_size <= 0:
        raise ValueError("base_size and patch_size must be positive")
    if (
        isinstance(extra_sizes, (str, bytes, bytearray, Mapping))
        or not isinstance(extra_sizes, Sequence)
    ):
        raise ValueError("extra_sizes must be an explicit sequence of integers")
    if base_size % patch_size != 0:
        raise ValueError(
            f"base_size {base_size} is not divisible by patch_size {patch_size}"
        )
    sizes = [base_size]
    seen = {base_size}
    for item in extra_sizes:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError("extra_sizes must contain positive integers")
        if item <= 0:
            raise ValueError("extra_sizes must contain positive integers")
        if item in seen:
            raise ValueError(
                f"duplicate inference scale size {item}; sizes must not repeat "
                f"(including base size {base_size})"
            )
        if item % patch_size != 0:
            raise ValueError(
                f"inference scale size {item} is not divisible by patch_size {patch_size}"
            )
        seen.add(item)
        sizes.append(item)
    return tuple(sizes)


__all__ = ["plan_inference_sizes"]
