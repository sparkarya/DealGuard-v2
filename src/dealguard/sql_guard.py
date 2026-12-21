"""Static validation of LLM-generated SQL before it touches a warehouse."""
from __future__ import annotations

import sqlglot
from sqlglot import exp

from .data import BLOCKED_COLUMNS, TABLES


DENY_FUNCS = {"load_extension", "readfile", "writefile", "sleep", "pg_sleep", "read_files", "http_request", "ai_query",
              "reflect", "java_method", "try_reflect", "input_file_name", "current_user", "session_user", "system"}


class SQLGuardError(ValueError):
    pass


_FORBIDDEN = tuple(
    getattr(exp, n) for n in
    ("Insert", "Update", "Delete", "Drop", "Create", "Alter", "Merge", "Command", "TruncateTable", "Grant", "Set", "Use", "Copy")
    if hasattr(exp, n)
)


def validate_sql(sql: str, dialect: str = "databricks", max_rows: int = 50,
                 allowed_tables: set[str] | None = None, blocked_columns: set[str] | None = None) -> str:
    """Return a safe, LIMIT-capped SQL string or raise SQLGuardError."""
    allowed = {t.lower() for t in (allowed_tables or set(TABLES))}
    blocked = {c.lower() for c in (blocked_columns if blocked_columns is not None else BLOCKED_COLUMNS)}
    sql = (sql or "").strip().rstrip(";").strip()
    if not sql:
        raise SQLGuardError("empty SQL")
    try:
        stmts = sqlglot.parse(sql, read=dialect)
    except sqlglot.errors.ParseError as e:
        raise SQLGuardError(f"parse error: {str(e)[:200]}") from e
    if len(stmts) != 1 or stmts[0] is None:
        raise SQLGuardError("exactly one statement is allowed")
    tree = stmts[0]
    if not isinstance(tree, (exp.Select, exp.Union)):
        raise SQLGuardError("only SELECT statements are allowed")
    if any(tree.find(f) for f in _FORBIDDEN):
        raise SQLGuardError("write or DDL operations are not allowed")

    for fn in tree.find_all(exp.Func):
        name = (fn.name if isinstance(fn, exp.Anonymous) else fn.sql_name()).lower()
        if name in DENY_FUNCS:
            raise SQLGuardError(f"function not allowed: {name}")

    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    tables = list(tree.find_all(exp.Table))
    for t in tables:
        if t.args.get("db") or t.args.get("catalog"):
            raise SQLGuardError("qualified table names are not allowed")
        name = t.name.lower()
        if name not in allowed and name not in cte_names:
            raise SQLGuardError(f"table not allowed: {t.name}")

    for col in tree.find_all(exp.Column):
        if col.name.lower() in blocked:
            raise SQLGuardError(f"column is blocked (sensitive): {col.name}")
    has_blocked_table = any(
        t.name.lower() == "counterparties" for t in tables)  # the only table carrying a blocked column
    for star in tree.find_all(exp.Star):
        if isinstance(star.parent, exp.Count):
            continue
        if has_blocked_table:
            raise SQLGuardError("SELECT * is not allowed on tables with sensitive columns; list columns explicitly")

    lim = tree.args.get("limit")
    cur = None
    if lim is not None:
        try:
            cur = int(lim.expression.name)
        except (ValueError, AttributeError):
            cur = None
    if cur is None or cur > max_rows:
        tree = tree.limit(max_rows)
    return tree.sql(dialect=dialect)
