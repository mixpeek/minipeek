"""ray.data.block: a block is a pandas DataFrame here."""
import pandas as pd

Block = pd.DataFrame


class BlockMetadata:
    def __init__(self, num_rows=None, size_bytes=None, schema=None, input_files=None, exec_stats=None, **kw):
        self.num_rows, self.size_bytes, self.schema, self.input_files = num_rows, size_bytes, schema, input_files


class BlockAccessor:
    def __init__(self, block):
        self._b = block if isinstance(block, pd.DataFrame) else _df(block)

    @staticmethod
    def for_block(block):
        return BlockAccessor(block)

    @staticmethod
    def batch_to_block(batch, block_type=None):
        return _df(batch)

    def to_pandas(self):
        return self._b

    def to_arrow(self):
        import pyarrow as pa

        return pa.Table.from_pandas(self._b, preserve_index=False)

    def num_rows(self):
        return len(self._b)

    def iter_rows(self, public_row_format=True):
        yield from self._b.to_dict("records")

    def size_bytes(self):
        return int(self._b.memory_usage(deep=True).sum())


def _df(x):
    from . import _to_df

    return _to_df(x)
