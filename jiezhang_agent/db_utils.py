import re
from typing import Any
from urllib.parse import quote_plus

from langchain_community.utilities import SQLDatabase
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlglot import exp, parse_one
from sqlglot.errors import ParseError


BLOCKED_SQL_KEYWORDS = {
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "truncate",
    "create",
    "replace",
    "grant",
    "revoke",
    "call",
    "execute",
    "handler",
    "load",
    "outfile",
    "infile",
    "lock",
    "unlock",
    "set",
    "show",
    "use",
}


def build_mysql_uri(
    mysql_host: str,
    mysql_port: int,
    mysql_user: str,
    mysql_password: str,
    mysql_database: str,
) -> str:
    user = quote_plus(mysql_user)
    password = quote_plus(mysql_password)
    host = mysql_host
    port = mysql_port
    database = quote_plus(mysql_database)
    return f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}?charset=utf8mb4"


def _trim_known_markers(text: str) -> str:
    markers = [
        "\nSQLResult:",
        "\nAnswer:",
        "\nResult:",
        "\nFinal Answer:",
    ]
    out = text
    for marker in markers:
        idx = out.find(marker)
        if idx != -1:
            out = out[:idx]
    return out.strip()


def extract_sql_candidates(raw_sql: str) -> list[str]:
    text = str(raw_sql).strip()
    candidates: list[str] = []

    fence_match = re.search(r"```(?:sql)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        candidates.append(fence_match.group(1).strip())

    sqlquery_match = re.search(
        r"SQLQuery\s*:\s*(.*)",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if sqlquery_match:
        candidates.append(_trim_known_markers(sqlquery_match.group(1).strip()))

    start_match = re.search(r"\b(SELECT|WITH)\b", text, flags=re.IGNORECASE)
    if start_match:
        candidates.append(_trim_known_markers(text[start_match.start() :].strip()))

    candidates.append(text)

    normalized: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        cleaned = item.strip().strip("`").rstrip(";").strip()
        if cleaned and cleaned not in seen:
            normalized.append(cleaned)
            seen.add(cleaned)
    return normalized


def _validate_and_rewrite_sql(sql: str, allowed_tables: set[str], max_limit: int) -> str:
    lowered = sql.lower()

    if "--" in sql or "/*" in sql or "#" in sql:
        raise ValueError("SQL comments are not allowed")

    words = set(re.findall(r"\b[a-z_]+\b", lowered))
    blocked = words.intersection(BLOCKED_SQL_KEYWORDS)
    if blocked:
        raise ValueError(f"Blocked SQL keywords found: {', '.join(sorted(blocked))}")

    if ";" in sql:
        raise ValueError("Multi-statement SQL is not allowed")

    parsed = parse_one(sql, read="mysql")

    if not isinstance(parsed, exp.Select):
        raise ValueError("Only SELECT statements are allowed")

    used_tables = {table.name.lower() for table in parsed.find_all(exp.Table)}
    if not used_tables:
        raise ValueError("No table found in SQL")

    disallowed = used_tables - allowed_tables
    if disallowed:
        raise ValueError(f"Disallowed tables in SQL: {', '.join(sorted(disallowed))}")

    parsed = parsed.limit(max_limit)
    return parsed.sql(dialect="mysql")


def enforce_safe_sql(raw_sql: str, allowed_tables: set[str], max_limit: int) -> tuple[str, str]:
    parse_errors: list[str] = []
    candidates = extract_sql_candidates(raw_sql)

    for candidate in candidates:
        try:
            safe_sql = _validate_and_rewrite_sql(candidate, allowed_tables, max_limit)
            return candidate, safe_sql
        except ParseError as exc:
            parse_errors.append(str(exc))
        except ValueError:
            raise

    error_tail = parse_errors[-1] if parse_errors else "unknown parse error"
    preview = str(raw_sql).strip().replace("\n", "\\n")[:400]
    raise ValueError(
        "Generated SQL cannot be parsed after cleanup. "
        f"Last parser error: {error_tail}. Raw preview: {preview}"
    )


def run_query(engine: Engine, sql: str, max_rows: int) -> list[dict[str, Any]]:
    with engine.connect() as conn:
        result = conn.execute(text(sql))
        rows = result.mappings().fetchmany(max_rows)
    return [dict(row) for row in rows]


def build_db_for_prompt(uri: str, allowed_tables: list[str]) -> SQLDatabase:
    return SQLDatabase.from_uri(
        uri,
        include_tables=allowed_tables,
        sample_rows_in_table_info=2,
    )
