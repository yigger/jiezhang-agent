import json
import re
from datetime import datetime
from decimal import Decimal
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import text
from sqlalchemy.engine import Engine

MONTH_PATTERN = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")

class StatementMonthInput(BaseModel):
    month: str = Field(description="Billing month in YYYY-MM format")

    @field_validator("month")
    @classmethod
    def validate_month(cls, value: str) -> str:
        if not MONTH_PATTERN.match(value):
            raise ValueError("month must be in YYYY-MM format")
        return value


class StatementListInput(BaseModel):
    month: str = Field(description="Billing month in YYYY-MM format")
    limit: int = Field(default=20, ge=1, le=100, description="Max rows to return (1-100)")

    @field_validator("month")
    @classmethod
    def validate_month(cls, value: str) -> str:
        if not MONTH_PATTERN.match(value):
            raise ValueError("month must be in YYYY-MM format")
        return value


def _month_range(month: str) -> tuple[str, str]:
    start = datetime.strptime(month, "%Y-%m")
    if start.month == 12:
        end = datetime(start.year + 1, 1, 1)
    else:
        end = datetime(start.year, start.month + 1, 1)
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def _json_default(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime,)):
        return value.isoformat()
    return str(value)


def _run_month_summary_query(engine: Engine, current_user_id: int, month: str) -> dict[str, Any]:
    start_date, end_date = _month_range(month)
    sql = text(
        """
        SELECT
            COALESCE(SUM(amount), 0) AS total_amount,
            COALESCE(AVG(amount), 0) AS avg_amount
        FROM statements
        WHERE user_id = :user_id
          AND created_at >= :start_date
          AND created_at < :end_date
        """
    )
    params = {"user_id": current_user_id, "start_date": start_date, "end_date": end_date}
    with engine.connect() as conn:
        row = conn.execute(sql, params).mappings().first()
    if row is None:
        return {"month": month, "total_amount": 0, "avg_amount": 0}
    return {"month": month, **dict(row)}


def _run_month_list_query(engine: Engine, current_user_id: int, month: str, limit: int) -> list[dict[str, Any]]:
    start_date, end_date = _month_range(month)
    safe_limit = max(1, min(int(limit), 100))
    sql = text(
        f"""
        SELECT
            id,
            created_at,
            amount,
            description
        FROM statements
        WHERE user_id = :user_id
          AND created_at >= :start_date
          AND created_at < :end_date
        ORDER BY created_at DESC
        LIMIT {safe_limit}
        """
    )
    params = {"user_id": current_user_id, "start_date": start_date, "end_date": end_date}
    with engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(row) for row in rows]


def build_statement_tools(engine: Engine, current_user_id: int) -> list[Any]:
    """
    Build safe bill-query tools for the current user only.

    Security rule:
    - `current_user_id` is injected by server-side auth context.
    - LLM never controls user_id.
    """
    if current_user_id <= 0:
        raise ValueError("current_user_id must be a positive integer")

    @tool("get_my_statement_month_summary", args_schema=StatementMonthInput)
    def get_my_statement_month_summary(month: str) -> str:
        """Get current user's monthly statement summary."""
        result = _run_month_summary_query(engine, current_user_id=current_user_id, month=month)
        return json.dumps(result, ensure_ascii=False, default=_json_default)

    @tool("list_my_statement_transactions", args_schema=StatementListInput)
    def list_my_statement_transactions(month: str, limit: int = 20) -> str:
        """List current user's statement transactions for a month."""
        rows = _run_month_list_query(
            engine,
            current_user_id=current_user_id,
            month=month,
            limit=limit,
        )
        payload = {"month": month, "count": len(rows), "items": rows}
        return json.dumps(payload, ensure_ascii=False, default=_json_default)

    return [get_my_statement_month_summary, list_my_statement_transactions]
