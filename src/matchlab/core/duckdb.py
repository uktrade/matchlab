"""Open DuckDB connections that cannot reach outside themselves.

Every DuckDB connection matchlab opens runs SQL it didn't write. That SQL might be a
`Clean` expression, a comparison, Splink settings, or whatever a store file holds. With
DuckDB's defaults, that SQL can read and write local files, make network requests and
load extensions. Opening every connection through `connect` stops all three. Locking the
configuration means the SQL can't undo that either.
"""

from collections.abc import Iterable, Mapping
from pathlib import Path

import duckdb

_HARDENED = {
    "enable_external_access": False,
    "autoload_known_extensions": False,
    "autoinstall_known_extensions": False,
    "lock_configuration": True,
}


def connect(
    database: str | Path = ":memory:",
    *,
    config: Mapping[str, str] | None = None,
    allowed_directories: Iterable[str | Path] = (),
) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection with external access off and its configuration locked.

    The connection can't read or write files, other than its own database and temp
    directory. It can't make network requests or load extensions.

    Args:
        database: A database file, or `:memory:`.
        config: Extra DuckDB settings, such as `memory_limit` or `temp_directory`.
            Once the connection is open, its settings can't change, so these must be
            given here.
        allowed_directories: Directories the connection may still read and write.

    Raises:
        ValueError: If `config` tries to set one of the hardening settings.
    """
    overridden = set(config or {}) & set(_HARDENED)
    if overridden:
        raise ValueError(
            f"{', '.join(sorted(overridden))} can't be set: matchlab locks it down on "
            "every DuckDB connection."
        )

    connection = duckdb.connect(
        str(database),
        config={
            **(config or {}),
            "autoload_known_extensions": False,
            "autoinstall_known_extensions": False,
        },
    )
    # DuckDB accepts `allowed_directories` only after the database has started and
    # before external access is off. These three statements must run in this order.
    connection.execute(
        "SET allowed_directories = ?", [[str(d) for d in allowed_directories]]
    )
    connection.execute("SET enable_external_access = false")
    connection.execute("SET lock_configuration = true")
    return connection
