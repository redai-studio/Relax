# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise lazy reads and row identity on real Parquet files."""

import pytest


def test_streaming_parquet_lazy_reads_only_requested_groups(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from relax.utils.data.streaming_dataset import StreamingReader

    rows = [{"nested": [{"num": i}], "binary": bytes([i])} for i in range(7)]
    path = tmp_path / "part.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=3)
    monkeypatch.setenv("RELAX_PARQUET_LAZY_READ", "1")
    reads = []
    read = pq.ParquetFile.read_row_group

    def observe(file, group, *args, **kwargs):
        reads.append(group)
        return read(file, group, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", observe)
    reader = StreamingReader(str(path), with_source=True)
    assert len(reader) == len(rows)
    assert not reads
    wanted = [6, 2, 0, 2]
    batch = list(reader.iter_batch(wanted))
    assert [(i, dict(row), row.source_row_id) for i, row in batch] == [(i, rows[i], str(i)) for i in wanted]
    assert reads == [2, 0]
    assert reader[3] == rows[3]
    assert set(reads) == {0, 1, 2}


@pytest.mark.parametrize("lazy", ["0", "1"])
def test_streaming_parquet_batch_respects_file_slice(tmp_path, monkeypatch, lazy):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from relax.utils.data.streaming_dataset import StreamingReader

    path = tmp_path / "sliced.parquet"
    pq.write_table(pa.table({"n": [0, 1, 2, 3]}), path, row_group_size=2)
    monkeypatch.setenv("RELAX_PARQUET_LAZY_READ", lazy)
    reader = StreamingReader(f"{path}@[1:3]", with_source=True)
    assert [(row["n"], row.source_row_id) for _, row in reader.iter_batch([1, 0])] == [(2, "2"), (1, "1")]
    with pytest.raises(IndexError):
        list(reader.iter_batch([2]))

    empty = StreamingReader(f"{path}@[:0]", with_source=True)
    assert len(empty) == 0
    with pytest.raises(IndexError):
        list(empty.iter_batch([0]))


def test_streaming_parquet_lazy_keeps_shard_and_row_identity(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from relax.utils.data.streaming_dataset import CompositeStreamingReader

    paths = []
    for part in range(2):
        path = tmp_path / f"part-{part}.parquet"
        pq.write_table(pa.table({"n": [part * 3 + i for i in range(3)]}), path, row_group_size=2)
        paths.append(str(path))
    monkeypatch.setenv("RELAX_PARQUET_LAZY_READ", "1")
    reader = CompositeStreamingReader(paths, row_slice=slice(1, 6, 2), with_source=True)
    assert len(reader) == 3
    rows = [reader[i] for i in [1, 0, 2]]
    assert [(r["n"], r.source_path, r.source_row_id) for r in rows] == [
        (3, paths[1], "0"),
        (1, paths[0], "1"),
        (5, paths[1], "2"),
    ]
