from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]


class SQLiteExecutor:
    dialect = "sqlite"

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def run(self, sql: str) -> QueryResult:
        cur = self.conn.execute(sql)
        return QueryResult([d[0] for d in cur.description], [tuple(r) for r in cur.fetchall()])


class DatabricksWarehouseExecutor:
    """Runs read-only SQL through the SQL Statement Execution API (works in notebooks, Apps and locally)."""
    dialect = "databricks"

    def __init__(self, warehouse_id: str, catalog: str, schema: str, client=None):
        if client is None:
            from databricks.sdk import WorkspaceClient
            client = WorkspaceClient()
        self.w, self.warehouse_id, self.catalog, self.schema = client, warehouse_id, catalog, schema

    def run(self, sql: str) -> QueryResult:
        resp = self.w.statement_execution.execute_statement(
            statement=sql, warehouse_id=self.warehouse_id, catalog=self.catalog, schema=self.schema,
            wait_timeout="30s")
        state = resp.status.state.value if resp.status and resp.status.state else "UNKNOWN"
        if state != "SUCCEEDED":
            msg = resp.status.error.message if resp.status and resp.status.error else state
            raise RuntimeError(msg)
        cols = [c.name for c in resp.manifest.schema.columns]
        rows = [tuple(r) for r in (resp.result.data_array or [])] if resp.result else []
        return QueryResult(cols, rows)
