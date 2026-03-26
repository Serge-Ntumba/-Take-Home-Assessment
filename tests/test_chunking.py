import pandas as pd
import pytest

from chunking import iter_chunks_by_series


def build_frame(group_sizes: list[int]) -> pd.DataFrame:
    timestamps = []
    payload = []
    base = pd.Timestamp("2023-01-01 00:00:01")

    for offset, group_size in enumerate(group_sizes):
        current_timestamp = base + pd.Timedelta(seconds=offset)
        for _ in range(group_size):
            timestamps.append(current_timestamp)
            payload.append(len(payload))

    return pd.DataFrame({"dt": timestamps, "payload": payload})


@pytest.mark.parametrize("min_chunk_size", [1, 2])
def test_contest_example_for_thresholds_one_and_two(min_chunk_size: int) -> None:
    df = build_frame([2, 3, 1])

    chunks = list(iter_chunks_by_series(df, "dt", min_chunk_size))

    assert [len(chunk) for chunk in chunks] == [2, 3, 1]
    assert [chunk["dt"].nunique() for chunk in chunks] == [1, 1, 1]


@pytest.mark.parametrize("min_chunk_size", [3, 4, 5])
def test_contest_example_for_thresholds_three_to_five(min_chunk_size: int) -> None:
    df = build_frame([2, 3, 1])

    chunks = list(iter_chunks_by_series(df, "dt", min_chunk_size))

    assert [len(chunk) for chunk in chunks] == [5, 1]
    for chunk in chunks[:-1]:
        assert len(chunk) >= min_chunk_size
    assert chunks[0]["dt"].tolist() == df.iloc[:5]["dt"].tolist()
    assert chunks[1]["dt"].tolist() == df.iloc[5:]["dt"].tolist()


@pytest.mark.parametrize("min_chunk_size", [6, 7])
def test_returns_whole_frame_when_threshold_is_large(min_chunk_size: int) -> None:
    df = build_frame([2, 3, 1])

    chunks = list(iter_chunks_by_series(df, "dt", min_chunk_size))

    assert len(chunks) == 1
    pd.testing.assert_frame_equal(chunks[0].reset_index(drop=True), df.reset_index(drop=True))


def test_group_larger_than_threshold_is_not_split() -> None:
    df = build_frame([4, 2, 1])

    chunks = list(iter_chunks_by_series(df, "dt", 3))

    assert [len(chunk) for chunk in chunks] == [4, 3]
    assert chunks[0]["dt"].nunique() == 1


def test_last_chunk_can_be_smaller_than_target_size() -> None:
    df = build_frame([2, 3, 1])

    chunks = list(iter_chunks_by_series(df, "dt", 5))

    assert len(chunks[-1]) == 1


def test_concatenated_chunks_restore_original_dataframe_without_date_overlap() -> None:
    df = build_frame([2, 1, 3, 2, 1])
    min_chunk_size = 3

    chunks = list(iter_chunks_by_series(df, "dt", min_chunk_size))
    restored = pd.concat(chunks, ignore_index=True)

    pd.testing.assert_frame_equal(restored, df.reset_index(drop=True))
    for chunk in chunks[:-1]:
        assert len(chunk) >= min_chunk_size
    for left, right in zip(chunks, chunks[1:]):
        assert left["dt"].max() < right["dt"].min()


def test_empty_dataframe_returns_no_chunks() -> None:
    df = pd.DataFrame({"dt": pd.Series(dtype="datetime64[ns]")})

    assert list(iter_chunks_by_series(df, "dt", 1)) == []


@pytest.mark.parametrize("invalid_size", [0, -1, 1.5, "2", True])
def test_invalid_chunk_size_raises_value_error(invalid_size: object) -> None:
    df = build_frame([1, 1])

    with pytest.raises(ValueError, match="positive integer"):
        list(iter_chunks_by_series(df, "dt", invalid_size))


def test_missing_column_raises_key_error() -> None:
    df = pd.DataFrame({"x": [1, 2]})

    with pytest.raises(KeyError, match="not present"):
        list(iter_chunks_by_series(df, "dt", 1))


def test_accepts_external_series_of_same_length() -> None:
    df = pd.DataFrame({"payload": range(6)})
    by = pd.Series(
        [
            pd.Timestamp("2023-01-01 00:00:01"),
            pd.Timestamp("2023-01-01 00:00:01"),
            pd.Timestamp("2023-01-01 00:00:02"),
            pd.Timestamp("2023-01-01 00:00:02"),
            pd.Timestamp("2023-01-01 00:00:02"),
            pd.Timestamp("2023-01-01 00:00:03"),
        ]
    )

    chunks = list(iter_chunks_by_series(df, by, 3))

    assert [len(chunk) for chunk in chunks] == [5, 1]


def test_series_length_mismatch_raises_value_error() -> None:
    df = pd.DataFrame({"payload": range(3)})
    by = pd.Series(
        [
            pd.Timestamp("2023-01-01 00:00:01"),
            pd.Timestamp("2023-01-01 00:00:02"),
        ]
    )

    with pytest.raises(ValueError, match="length must match"):
        list(iter_chunks_by_series(df, by, 1))


def test_unsorted_series_raises_value_error() -> None:
    df = pd.DataFrame(
        {
            "dt": [
                pd.Timestamp("2023-01-01 00:00:02"),
                pd.Timestamp("2023-01-01 00:00:01"),
                pd.Timestamp("2023-01-01 00:00:03"),
            ]
        }
    )

    with pytest.raises(ValueError, match="sorted"):
        list(iter_chunks_by_series(df, "dt", 2))
