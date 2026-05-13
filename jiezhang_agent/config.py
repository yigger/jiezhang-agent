import os
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI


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


def build_llm(settings: Settings, for_tools: bool = False):
    if settings.llm_provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return ChatOpenAI(model=settings.openai_model, temperature=0)

    if not os.getenv("DEEPSEEK_API_KEY"):
        raise ValueError("DEEPSEEK_API_KEY is required when LLM_PROVIDER=deepseek")
    if for_tools:
        # DeepSeek thinking mode + tools requires replaying reasoning_content on follow-up turns.
        # Some client stacks may not consistently preserve it, causing 400 errors.
        return ChatDeepSeek(
            model=settings.deepseek_model,
            temperature=0,
            extra_body={"thinking": {"type": "disabled"}},
        )
    return ChatDeepSeek(model=settings.deepseek_model, temperature=0)

