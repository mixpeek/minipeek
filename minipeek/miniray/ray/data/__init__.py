"""ray.data in one process: a Dataset is a pandas DataFrame with lazy steps; map_batches runs each batch in order.

Covers what Mixpeek's pipelines call: from_items, from_pandas, from_arrow, read_parquet, read_datasource; map,
map_batches (functions and callable classes, ActorPoolStrategy, fn_constructor_kwargs, batch_format pandas or numpy
or pyarrow), flat_map, filter, materialize, take_all, take, iter_batches, iter_rows, to_pandas, count, schema,
repartition, write_datasink. Classes passed to map_batches are constructed once, as one actor would be.
"""
from __future__ import annotations

import inspect
from typing import Any, Callable, Iterable

import pandas as pd


class ActorPoolStrategy:
    def __init__(self, *a, size: int | None = None, min_size: int | None = None, max_size: int | None = None, **kw):
        self.size = size or min_size or 1


class DataContext:
    _current = None

    def __init__(self):
        self.execution_options = type("E", (), {"resource_limits": None, "verbose_progress": False,
                                                 "preserve_order": True})()
        self.target_max_block_size = 128 * 1024 * 1024
        self.use_push_based_shuffle = False
        self.enable_progress_bars = False

    @classmethod
    def get_current(cls):
        if cls._current is None:
            cls._current = DataContext()
        return cls._current


def _to_df(batch: Any) -> pd.DataFrame:
    if isinstance(batch, pd.DataFrame):
        return batch
    if isinstance(batch, dict):
        return pd.DataFrame({k: list(v) for k, v in batch.items()})
    try:
        import pyarrow as pa

        if isinstance(batch, pa.Table):
            return batch.to_pandas()
    except ImportError:
        pass
    if isinstance(batch, list):
        return pd.DataFrame(batch)
    raise TypeError(f"map_batches returned {type(batch).__name__}")


def _from_df(df: pd.DataFrame, fmt: str | None):
    if fmt in (None, "default", "pandas"):
        return df
    if fmt == "numpy":
        return {c: df[c].to_numpy() for c in df.columns}
    if fmt == "pyarrow":
        import pyarrow as pa

        return pa.Table.from_pandas(df, preserve_index=False)
    raise ValueError(f"batch_format {fmt!r}")


class Dataset:
    def __init__(self, df: pd.DataFrame, steps: list | None = None):
        self._df, self._steps = df, list(steps or [])

    # --- transforms (lazy, as Ray's are) ---
    def map_batches(self, fn, *, batch_size: int | None = "default", batch_format: str | None = "default",
                    fn_args=(), fn_kwargs=None, fn_constructor_args=(), fn_constructor_kwargs=None, compute=None,
                    concurrency=None, zero_copy_batch=False, **ray_opts) -> "Dataset":
        return Dataset(self._df, self._steps + [("batches", fn, batch_size, batch_format, fn_args, fn_kwargs or {},
                                                 fn_constructor_args, fn_constructor_kwargs or {})])

    def map(self, fn, *, fn_args=(), fn_kwargs=None, fn_constructor_args=(), fn_constructor_kwargs=None, **kw):
        return Dataset(self._df, self._steps + [("map", fn, fn_args, fn_kwargs or {}, fn_constructor_args,
                                                 fn_constructor_kwargs or {})])

    def flat_map(self, fn, *, fn_args=(), fn_kwargs=None, fn_constructor_args=(), fn_constructor_kwargs=None, **kw):
        return Dataset(self._df, self._steps + [("flat_map", fn, fn_args, fn_kwargs or {}, fn_constructor_args,
                                                 fn_constructor_kwargs or {})])

    def filter(self, fn=None, *, expr=None, fn_constructor_args=(), fn_constructor_kwargs=None, **kw):
        return Dataset(self._df, self._steps + [("filter", fn, (), {}, fn_constructor_args, fn_constructor_kwargs or {})])

    def repartition(self, *a, **kw):
        return self

    def random_shuffle(self, *a, **kw):
        return Dataset(self._run().sample(frac=1.0).reset_index(drop=True))

    def limit(self, n: int):
        return Dataset(self._run().head(n))

    def union(self, *others):
        return Dataset(pd.concat([self._run()] + [o._run() for o in others], ignore_index=True))

    # --- execution ---
    @staticmethod
    def _callable(fn, cargs, ckw):
        return fn(*cargs, **ckw) if inspect.isclass(fn) else fn

    def _run(self) -> pd.DataFrame:
        df = self._df
        for st in self._steps:
            kind = st[0]
            if kind == "batches":
                _, fn, bs, fmt, a, kw, cargs, ckw = st
                f = self._callable(fn, cargs, ckw)
                size = len(df) if bs in (None, "default") or not bs else int(bs)
                parts = []
                for i in range(0, max(len(df), 1), max(size, 1)):
                    b = df.iloc[i: i + size].reset_index(drop=True)
                    if not len(b):
                        continue
                    out = f(_from_df(b, fmt), *a, **kw)
                    if inspect.isgenerator(out):
                        parts += [_to_df(x) for x in out]
                    elif out is not None:
                        parts.append(_to_df(out))
                df = pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0]
            else:
                _, fn, a, kw, cargs, ckw = st
                f = self._callable(fn, cargs, ckw)
                rows = df.to_dict("records")
                if kind == "map":
                    df = pd.DataFrame([f(r, *a, **kw) for r in rows])
                elif kind == "flat_map":
                    df = pd.DataFrame([x for r in rows for x in f(r, *a, **kw)])
                else:
                    df = pd.DataFrame([r for r in rows if f(r)], columns=df.columns)
        return df

    def materialize(self) -> "Dataset":
        return Dataset(self._run())

    def to_pandas(self, limit: int | None = None) -> pd.DataFrame:
        df = self._run()
        return df.head(limit) if limit else df

    def take_all(self, limit: int | None = None) -> list[dict]:
        return self.to_pandas(limit).to_dict("records")

    def take(self, n: int = 20) -> list[dict]:
        return self.to_pandas(n).to_dict("records")

    def take_batch(self, batch_size: int = 20, batch_format: str = "default"):
        return _from_df(self.to_pandas(batch_size), batch_format)

    def iter_rows(self) -> Iterable[dict]:
        yield from self.take_all()

    def iter_batches(self, *, batch_size: int | None = 256, batch_format: str = "default", **kw):
        df = self._run()
        size = batch_size or len(df) or 1
        for i in range(0, len(df), size):
            yield _from_df(df.iloc[i: i + size].reset_index(drop=True), batch_format)

    def count(self) -> int:
        return len(self._run())

    def columns(self) -> list[str]:
        return list(self._run().columns)

    def schema(self):
        return type("Schema", (), {"names": self.columns()})()

    def num_blocks(self) -> int:
        return 1

    def stats(self) -> str:
        return "miniray: one block, in process"

    def write_datasink(self, sink, **kw):
        df = self._run()
        sink.on_write_start() if hasattr(sink, "on_write_start") else None
        res = sink.write([df], _TaskContext()) if hasattr(sink, "write") else None
        sink.on_write_complete([res]) if hasattr(sink, "on_write_complete") else None
        return res


class _TaskContext:
    task_idx = 0
    op_name = "miniray"


class Datasource:
    def get_read_tasks(self, parallelism: int, **kw):
        raise NotImplementedError

    def estimate_inmemory_data_size(self):
        return None


class Datasink:
    def on_write_start(self):
        pass

    def write(self, blocks, ctx):
        raise NotImplementedError

    def on_write_complete(self, results):
        pass


class ReadTask:
    def __init__(self, read_fn: Callable, metadata=None, **kw):
        self._read_fn, self.metadata = read_fn, metadata

    def __call__(self):
        return self._read_fn()


def from_items(items: list, **kw) -> Dataset:
    rows = [x if isinstance(x, dict) else {"item": x} for x in items]
    return Dataset(pd.DataFrame(rows))


def from_pandas(dfs, **kw) -> Dataset:
    return Dataset(pd.concat(dfs, ignore_index=True) if isinstance(dfs, list) else dfs.reset_index(drop=True))


def from_arrow(tables, **kw) -> Dataset:
    tables = tables if isinstance(tables, list) else [tables]
    return Dataset(pd.concat([t.to_pandas() for t in tables], ignore_index=True))


def read_parquet(paths, **kw) -> Dataset:
    paths = paths if isinstance(paths, list) else [paths]
    return Dataset(pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True))


def read_datasource(ds: Datasource, *, parallelism: int = 1, **kw) -> Dataset:
    parts = []
    for t in ds.get_read_tasks(max(1, parallelism)):
        for block in t():
            parts.append(_to_df(block))
    return Dataset(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame())


from . import block  # noqa: E402,F401
