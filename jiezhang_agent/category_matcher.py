import json
import re
from dataclasses import dataclass
from typing import Any

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine


BREAKFAST = "\u65e9\u9910"
LUNCH = "\u5348\u9910"
DINNER = "\u665a\u9910"
DRINK = "\u996e\u54c1"
TRAVEL = "\u51fa\u884c"

KEYWORD_RULES: dict[str, list[str]] = {
    BREAKFAST: ["\u5305\u5b50", "\u8c46\u6d46", "\u6cb9\u6761", "\u65e9\u996d", BREAKFAST, "\u9984\u5934", "\u714e\u997c"],
    LUNCH: ["\u5348\u996d", LUNCH, "\u5feb\u9910", "\u76d6\u996d"],
    DINNER: ["\u665a\u996d", DINNER, "\u591c\u5bb5", "\u70e7\u70e4"],
    DRINK: ["\u5496\u5561", "\u5976\u8336", "\u679c\u8336", "\u996e\u6599"],
    TRAVEL: ["\u5730\u94c1", "\u516c\u4ea4", "\u6253\u8f66", "\u6ef4\u6ef4", "\u9ad8\u94c1", "\u706b\u8f66"],
}


@dataclass(frozen=True)
class CategoryCandidate:
    category_id: int
    category_name: str
    parent_id: int | None
    level: int | None
    score: float
    reason: str


def _safe_identifier(name: str) -> str:
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
        raise ValueError(f"Unsafe SQL identifier: {name}")
    return name


def parse_expense_input(raw_input: str) -> tuple[str, float | None]:
    content = raw_input.strip()
    amount_match = re.search(r"(-?\d+(?:\.\d+)?)\s*$", content)
    amount = float(amount_match.group(1)) if amount_match else None
    desc = content[: amount_match.start()].strip() if amount_match else content
    desc = re.sub(r"\s+", "", desc)
    return desc, amount


def _pick_column(columns: set[str], candidates: list[str]) -> str | None:
    for item in candidates:
        if item in columns:
            return item
    return None


def _load_catalog(
    engine: Engine,
    category_table: str = "categories",
    alias_table: str = "category_aliases",
) -> list[dict[str, Any]]:
    category_table = _safe_identifier(category_table)
    alias_table = _safe_identifier(alias_table)

    inspector = inspect(engine)
    table_names = set(inspector.get_table_names())
    if category_table not in table_names:
        raise ValueError(f"Category table '{category_table}' does not exist")

    category_cols = {col["name"] for col in inspector.get_columns(category_table)}
    id_col = _pick_column(category_cols, ["id", "category_id"])
    name_col = _pick_column(category_cols, ["name", "category_name", "title"])
    if not id_col or not name_col:
        raise ValueError(f"{category_table} requires id/name-like columns")
    parent_col = _pick_column(category_cols, ["parent_id", "pid"])
    level_col = _pick_column(category_cols, ["level", "category_level"])

    select_parts = [f"{id_col} AS category_id", f"{name_col} AS category_name"]
    if parent_col:
        select_parts.append(f"{parent_col} AS parent_id")
    else:
        select_parts.append("NULL AS parent_id")
    if level_col:
        select_parts.append(f"{level_col} AS level")
    else:
        select_parts.append("NULL AS level")

    sql = text(f"SELECT {', '.join(select_parts)} FROM {category_table}")
    with engine.connect() as conn:
        rows = conn.execute(sql).mappings().all()

    alias_map: dict[int, list[str]] = {}
    if alias_table in table_names:
        alias_cols = {col["name"] for col in inspector.get_columns(alias_table)}
        alias_cat_id_col = _pick_column(alias_cols, ["category_id", "cat_id"])
        alias_name_col = _pick_column(alias_cols, ["alias", "keyword", "name"])
        if alias_cat_id_col and alias_name_col:
            alias_sql = text(
                f"SELECT {alias_cat_id_col} AS category_id, {alias_name_col} AS alias_name "
                f"FROM {alias_table}"
            )
            with engine.connect() as conn:
                alias_rows = conn.execute(alias_sql).mappings().all()
            for row in alias_rows:
                cid = int(row["category_id"])
                alias = str(row["alias_name"]).strip()
                if alias:
                    alias_map.setdefault(cid, []).append(alias)

    catalog: list[dict[str, Any]] = []
    for row in rows:
        cid = int(row["category_id"])
        catalog.append(
            {
                "category_id": cid,
                "category_name": str(row["category_name"]).strip(),
                "parent_id": int(row["parent_id"]) if row["parent_id"] is not None else None,
                "level": int(row["level"]) if row["level"] is not None else None,
                "aliases": alias_map.get(cid, []),
            }
        )
    return catalog


def _score_category(desc: str, amount: float | None, item: dict[str, Any]) -> CategoryCandidate:
    name = str(item["category_name"])
    name_compact = re.sub(r"\s+", "", name.lower())
    desc_lower = desc.lower()

    score = 0.0
    reasons: list[str] = []

    if name_compact and name_compact in desc_lower:
        score += 6
        reasons.append("name_match")

    for alias in item.get("aliases", []):
        alias_compact = re.sub(r"\s+", "", str(alias).lower())
        if not alias_compact:
            continue
        if alias_compact == desc_lower:
            score += 8
            reasons.append(f"alias_exact:{alias}")
        elif alias_compact in desc_lower:
            score += 5
            reasons.append(f"alias_contains:{alias}")

    for target_name, words in KEYWORD_RULES.items():
        if target_name not in name:
            continue
        if any(word in desc for word in words):
            score += 7
            reasons.append(f"keyword_rule:{target_name}")
            if amount is not None and target_name == BREAKFAST and amount <= 40:
                score += 1
                reasons.append("amount_hint:small_breakfast")

    return CategoryCandidate(
        category_id=int(item["category_id"]),
        category_name=name,
        parent_id=item.get("parent_id"),
        level=item.get("level"),
        score=score,
        reason="|".join(reasons) if reasons else "weak_match",
    )


def _llm_rerank(
    llm: Any,
    raw_input: str,
    desc: str,
    amount: float | None,
    candidates: list[CategoryCandidate],
) -> int | None:
    payload = [
        {
            "category_id": item.category_id,
            "category_name": item.category_name,
            "score": item.score,
            "reason": item.reason,
        }
        for item in candidates
    ]
    prompt = (
        "You are a transaction categorizer. Choose the best category from candidates.\n"
        'Return strict JSON only: {"best_category_id": 123, "reason": "one sentence"}\n'
        "Do not output any extra text.\n\n"
        f"Raw input: {raw_input}\n"
        f"Description: {desc}\n"
        f"Amount: {amount}\n"
        f"Candidates: {json.dumps(payload, ensure_ascii=False)}\n"
    )
    response = llm.invoke(prompt)
    content = str(getattr(response, "content", response)).strip()
    match = re.search(r"\{.*\}", content, flags=re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    try:
        return int(parsed.get("best_category_id"))
    except (TypeError, ValueError):
        return None


def infer_category(
    engine: Engine,
    raw_input: str,
    top_k: int = 5,
    llm: Any | None = None,
    use_llm_rerank: bool = False,
    category_table: str = "categories",
    alias_table: str = "category_aliases",
) -> dict[str, Any]:
    desc, amount = parse_expense_input(raw_input)
    if not desc:
        raise ValueError("Input description is empty")

    catalog = _load_catalog(engine, category_table=category_table, alias_table=alias_table)
    if not catalog:
        raise ValueError("No category rows found")

    candidates = [_score_category(desc=desc, amount=amount, item=item) for item in catalog]
    candidates.sort(key=lambda x: x.score, reverse=True)
    top = candidates[: max(1, top_k)]

    if use_llm_rerank and llm is not None and top:
        picked_id = _llm_rerank(llm=llm, raw_input=raw_input, desc=desc, amount=amount, candidates=top)
        if picked_id is not None:
            for idx, item in enumerate(top):
                if item.category_id == picked_id:
                    top.insert(0, top.pop(idx))
                    break

    best = top[0]
    confidence = min(0.99, max(0.05, best.score / 12.0))

    return {
        "input": raw_input,
        "parsed": {"description": desc, "amount": amount},
        "best_match": {
            "category_id": best.category_id,
            "category_name": best.category_name,
            "parent_id": best.parent_id,
            "level": best.level,
            "confidence": round(confidence, 4),
            "reason": best.reason,
        },
        "candidates": [
            {
                "category_id": item.category_id,
                "category_name": item.category_name,
                "score": round(item.score, 3),
                "reason": item.reason,
            }
            for item in top
        ],
    }
