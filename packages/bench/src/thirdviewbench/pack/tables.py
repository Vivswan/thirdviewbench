"""The archive's two tables, written through pyarrow under the schemas the contract derives.

The writer's configuration is fixed, so two packs of one run write one byte sequence: Parquet 2.6,
zstd, row groups of ROW_GROUP rows, dictionary encoding and statistics on, and the Arrow schema in
the file's metadata. pyarrow was a dependency already, the embeddings file's reader and writer,
so no other writer was weighed.
"""

import pyarrow as pa
import pyarrow.parquet as pq

from thirdviewbench.contracts.pack import Column, Scalar

# What each column kind is stored as.
ARROW_TYPES: dict[Scalar, pa.DataType] = {
    "string": pa.string(),
    "int64": pa.int64(),
    "float64": pa.float64(),
    "bool": pa.bool_(),
}

# The rows per row group: a reader takes a group whole, and a reply may run to kilobytes.
ROW_GROUP = 4096

# The Parquet format version written.
VERSION = "2.6"

# The compression every column is written under.
COMPRESSION = "zstd"


def schema_of(columns: list[Column]) -> pa.Schema:
    """The Arrow schema of the derived columns, each field nullable as its column is."""

    return pa.schema(
        [
            pa.field(column.name, ARROW_TYPES[column.kind], nullable=column.nullable)
            for column in columns
        ]
    )


def table_bytes(rows: list[dict[str, object]], columns: list[Column]) -> bytes:
    """The rows as one Parquet file's bytes under the derived schema, in the rows' order."""

    table = pa.Table.from_pylist(rows, schema=schema_of(columns))
    sink = pa.BufferOutputStream()
    pq.write_table(
        table,
        sink,
        row_group_size=ROW_GROUP,
        version=VERSION,
        compression=COMPRESSION,
        use_dictionary=True,
        write_statistics=True,
    )

    return sink.getvalue().to_pybytes()
