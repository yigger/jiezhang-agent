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
