# LangChain + MySQL production-safe template

## 1) Install dependencies

```bash
uv sync
```

## 2) Configure env

Copy `.env.example` to `.env`, then fill your real keys and MySQL config.

Important: `MYSQL_USER` should be a **read-only** account.

## 3) Run

```bash
uv run python main.py "上个月新增用户数是多少？"
```
or:
```bash
uv run python -m jiezhang_agent.cli "上个月新增用户数是多少？"
```

Tool-calling mode (statement-only, recommended for billing):

```bash
uv run python main.py "帮我总结 2026-04 的账单" --use-tools --user-id 12345
```

Category inference mode (e.g. map "包子 25" to a category):

```bash
uv run python main.py "包子 25" --infer-category
```

With optional LLM rerank:

```bash
uv run python main.py "包子 25" --infer-category --llm-rerank
```

## Security controls included

- Read-only DB account (must be enforced in MySQL privileges)
- Table allowlist via `ALLOWED_TABLES`
- Only `SELECT` allowed
- Blocks dangerous SQL keywords and comments
- Blocks multi-statement SQL
- Enforces `LIMIT` upper bound (`MAX_LIMIT`)
- Row fetch upper bound (`MAX_RETURN_ROWS`)

## Notes

- This template uses LangChain to generate SQL, then validates SQL before execution.
- For stricter production environments, add query audit logs and manual approval on sensitive intents.

## Statement tools (recommended for production)

Use prebuilt tools instead of free-form SQL when querying billing data:

```python
from jiezhang_agent.db_utils import build_mysql_uri
from sqlalchemy import create_engine
from jiezhang_agent.statement_tools import build_statement_tools
from langchain_openai import ChatOpenAI

engine = create_engine(build_mysql_uri(...), pool_pre_ping=True)
tools = build_statement_tools(engine=engine, current_user_id=12345)  # from auth context

llm = ChatOpenAI(model="gpt-5.4", temperature=0).bind_tools(tools)
```

## Project structure

```text
jiezhang_agent/
  __init__.py
  cli.py
  config.py
  service.py
  db_utils.py
  statement_tools.py
  category_matcher.py
main.py
README.md
pyproject.toml
```

Tool names:
- `get_my_statement_month_summary`
- `list_my_statement_transactions`

Security:
- `user_id` is NOT a tool argument; it is injected server-side.
- SQL uses parameter binding and read-only templates.
- If using DeepSeek with tool-calling, this project disables DeepSeek thinking mode
  in tool flow to avoid `reasoning_content must be passed back` API errors.
