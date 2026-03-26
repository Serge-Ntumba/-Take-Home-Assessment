from __future__ import annotations

from collections.abc import Iterator
from numbers import Integral

import pandas as pd


def _values_equal(left: object, right: object) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    return bool(left == right)


def iter_chunks_by_series(
    df: pd.DataFrame,
    by: str | pd.Series,
    min_chunk_size: int,
) -> Iterator[pd.DataFrame]:
    """
    Yield DataFrame chunks without splitting contiguous groups of equal values.

    The function uses the greedy strategy implied by the interview task:
    accumulate full groups of equal values until the chunk size becomes
    greater than or equal to ``min_chunk_size`` and then yield that chunk.

    All yielded chunks except possibly the final one have size greater than
    or equal to ``min_chunk_size``. The final chunk may be smaller when there
    are no more rows left.

    Parameters
    ----------
    df:
        Source DataFrame.
    by:
        Column name from ``df`` or a Series aligned with ``df``.
        The values must already be sorted in non-decreasing order so that the
        same value cannot reappear in a later chunk.
    min_chunk_size:
        Minimum desired chunk size. Must be a positive integer.
    """
    if (
        isinstance(min_chunk_size, bool)
        or not isinstance(min_chunk_size, Integral)
        or min_chunk_size <= 0
    ):
        raise ValueError("min_chunk_size must be a positive integer")

    if isinstance(by, str):
        if by not in df.columns:
            raise KeyError(f"Column {by!r} is not present in the DataFrame")
        series = df[by]
    else:
        if len(by) != len(df):
            raise ValueError("Series length must match the DataFrame length")
        series = by

    if df.empty:
        return

    if not series.is_monotonic_increasing:
        raise ValueError(
            "Series must be sorted in non-decreasing order for non-overlapping chunking"
        )

    values = series.to_numpy(copy=False)
    total_rows = len(values)
    chunk_start = 0
    group_start = 0
    current_chunk_size = 0

    for index in range(1, total_rows + 1):
        reached_end = index == total_rows
        changed_value = not reached_end and not _values_equal(values[index], values[index - 1])
        if not reached_end and not changed_value:
            continue

        group_end = index
        current_chunk_size += group_end - group_start

        if current_chunk_size >= min_chunk_size:
            yield df.iloc[chunk_start:group_end]
            chunk_start = group_end
            current_chunk_size = 0

        group_start = group_end

    if chunk_start < total_rows:
        yield df.iloc[chunk_start:total_rows]
