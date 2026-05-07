import argparse
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from db_utils import build_db_for_prompt, build_mysql_uri, enforce_safe_sql, run_query
try:
    # LangChain v1: legacy chains moved to langchain-classic.
    from langchain_classic.chains import create_sql_query_chain
except ImportError:
    # Backward compatibility for older LangChain.
    from langchain.chains import create_sql_query_chain
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI
from sqlalchemy import create_engine


@dataclass(frozen=True)
class Settings:
    mysql_host: str
    mysql_port: int
    mysql_user: str
    mysql_password: str
    mysql_database: str
    allowed_tables: list[str]
    max_limit: int
    max_return_rows: int
    llm_provider: str
    openai_model: str
    deepseek_model: str


def load_settings() -> Settings:
    load_dotenv(override=True)

    allowed_tables_raw = os.getenv("ALLOWED_TABLES", "")
    allowed_tables = [name.strip() for name in allowed_tables_raw.split(",") if name.strip()]
    if not allowed_tables:
        raise ValueError("ALLOWED_TABLES is required, e.g. users,orders")

    required = {
        "MYSQL_HOST": os.getenv("MYSQL_HOST"),
        "MYSQL_USER": os.getenv("MYSQL_USER"),
        "MYSQL_PASSWORD": os.getenv("MYSQL_PASSWORD"),
        "MYSQL_DATABASE": os.getenv("MYSQL_DATABASE"),
    }
    missing = [k for k, v in required.items() if not v]
    if missing:
        raise ValueError(f"Missing required env vars: {', '.join(missing)}")

    return Settings(
        mysql_host=required["MYSQL_HOST"] or "",
        mysql_port=int(os.getenv("MYSQL_PORT", "3306")),
        mysql_user=required["MYSQL_USER"] or "",
        mysql_password=required["MYSQL_PASSWORD"] or "",
        mysql_database=required["MYSQL_DATABASE"] or "",
        allowed_tables=allowed_tables,
        max_limit=int(os.getenv("MAX_LIMIT", "200")),
        max_return_rows=int(os.getenv("MAX_RETURN_ROWS", "200")),
        llm_provider=os.getenv("LLM_PROVIDER", "deepseek").strip().lower(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-5.4"),
        deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro"),
    )


def build_llm(settings: Settings):
    if settings.llm_provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return ChatOpenAI(model=settings.openai_model, temperature=0)

    if not os.getenv("DEEPSEEK_API_KEY"):
        raise ValueError("DEEPSEEK_API_KEY is required when LLM_PROVIDER=deepseek")
    return ChatDeepSeek(model=settings.deepseek_model, temperature=0)


def answer_question(question: str) -> None:
    settings = load_settings()
    uri = build_mysql_uri(
        mysql_host=settings.mysql_host,
        mysql_port=settings.mysql_port,
        mysql_user=settings.mysql_user,
        mysql_password=settings.mysql_password,
        mysql_database=settings.mysql_database,
    )

    llm = build_llm(settings)
    db_for_prompt = build_db_for_prompt(uri, settings.allowed_tables)
    query_chain = create_sql_query_chain(llm, db_for_prompt)

    generated = query_chain.invoke({"question": question})
    draft_sql, safe_sql = enforce_safe_sql(
        raw_sql=str(generated),
        allowed_tables={t.lower() for t in settings.allowed_tables},
        max_limit=settings.max_limit,
    )

    engine = create_engine(uri, pool_pre_ping=True)
    rows = run_query(engine, safe_sql, settings.max_return_rows)

    print("[Question]")
    print(question)
    print("\n[Generated SQL]")
    print(draft_sql)
    print("\n[Executed SQL]")
    print(safe_sql)
    print("\n[Rows]")
    print(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe MySQL retrieval with LangChain")
    parser.add_argument("question", help="Natural-language question")
    args = parser.parse_args()
    answer_question(args.question)


if __name__ == "__main__":
    main()
