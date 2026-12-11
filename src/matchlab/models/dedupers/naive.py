"""A deduplication methodology based on a deterministic set of conditions."""

from typing import ClassVar

import polars as pl
from pydantic import Field
from sqlglot import exp

from matchlab.core.duckdb import connect
from matchlab.models.dedupers.base import Deduper


def _column(table: str, name: str) -> str:
    """`table.name`, with `name` quoted so it can only ever be a column name."""
    return exp.column(name, table=table, quoted=True).sql(dialect="duckdb")


class NaiveDeduper(Deduper):
    """Groups records that match exactly on every field in `unique_fields`."""

    version: ClassVar[int] = 1

    unique_fields: list[str] = Field(
        description="A list of fields that will form a unique, deduplicated record"
    )

    _id_dtype: pl.DataType

    def prepare(self, data: pl.DataFrame) -> None:
        """No preparation needed."""
        pass

    def dedupe(self, data: pl.DataFrame) -> pl.DataFrame:
        """Deduplicate the dataframe. Every match scores 1.0."""
        self._id_dtype = data[self.id].dtype

        df = data.clone()

        join_clause = []
        for field in self.unique_fields:
            join_clause.append(f"{_column('l', field)} = {_column('r', field)}")
        join_clause_compiled = " and ".join(join_clause)

        # Add a row index so a genuine duplicate row (identical values, different
        # index) isn't discarded as a self-match.
        df = df.with_row_index("_unique_e4003b")

        # If `id` isn't unique per row (for example, after unnesting an array of
        # keys), two different rows can still share the same left_id/right_id value.
        # Drop those pairs too.
        sql = f"""
            select distinct on (list_sort([raw.left_id, raw.right_id]))
                raw.left_id,
                raw.right_id,
                1.0 as score
            from (
                select
                    {_column("l", self.id)} as left_id,
                    {_column("r", self.id)} as right_id
                from
                    df l
                inner join df r on
                    (
                        {join_clause_compiled}
                    ) and
                        l._unique_e4003b != r._unique_e4003b
            ) raw
                where raw.left_id != raw.right_id;
        """

        with connect() as connection:
            connection.register("df", df)
            pairs = connection.sql(sql).pl()

        return pairs.with_columns(
            [
                pl.col("left_id").cast(self._id_dtype),
                pl.col("right_id").cast(self._id_dtype),
                pl.col("score").cast(pl.Float32),
            ]
        )
