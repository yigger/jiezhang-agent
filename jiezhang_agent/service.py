import json

from langchain_core.messages import HumanMessage, ToolMessage
try:
    # LangChain v1: legacy chains moved to langchain-classic.
    from langchain_classic.chains import create_sql_query_chain
except ImportError:
    # Backward compatibility for older LangChain.
    from langchain.chains import create_sql_query_chain
from sqlalchemy import create_engine

from jiezhang_agent.config import Settings, build_llm
from jiezhang_agent.db_utils import build_db_for_prompt, build_mysql_uri, enforce_safe_sql, run_query
from jiezhang_agent.statement_tools import build_statement_tools


def render_natural_language_from_json(question: str, tool_payloads: list[dict[str, object]], llm) -> str:
    payload_json = json.dumps(tool_payloads, ensure_ascii=False, default=str)
    prompt = (
        "你是账单助手。基于工具返回的JSON数据，用中文输出简洁、准确的自然语言结论。\n"
        "要求：\n"
        "1) 分析数据，最终按照5个要点总结；\n"
        "2) 第一个是整体概况\n"
        "3) 第二个是支出分类分析\n"
        "4) 第三个是大额支出 TOP 5\n"
        "5) 第四个是账单时间分布\n"
        "6) 第五个是值得关注的点\n"
        "7) 不要编造JSON里不存在的数据。\n\n"
        f"用户问题：{question}\n"
        f"工具JSON：{payload_json}\n"
    )
    return str(llm.invoke(prompt).content).strip()


def answer_question(question: str, settings: Settings) -> None:
    uri = build_mysql_uri(
        mysql_host=settings.mysql_host,
        mysql_port=settings.mysql_port,
        mysql_user=settings.mysql_user,
        mysql_password=settings.mysql_password,
        mysql_database=settings.mysql_database,
    )

    llm = build_llm(settings, for_tools=False)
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


def answer_with_statement_tools(
    question: str,
    user_id: int,
    settings: Settings,
    show_json: bool = False,
) -> None:
    uri = build_mysql_uri(
        mysql_host=settings.mysql_host,
        mysql_port=settings.mysql_port,
        mysql_user=settings.mysql_user,
        mysql_password=settings.mysql_password,
        mysql_database=settings.mysql_database,
    )

    engine = create_engine(uri, pool_pre_ping=True)
    llm = build_llm(settings, for_tools=True)

    tools = build_statement_tools(engine=engine, current_user_id=user_id)
    tool_map = {tool_.name: tool_ for tool_ in tools}
    llm_with_tools = llm.bind_tools(tools)

    messages = [HumanMessage(content=question)]
    tool_payloads: list[dict[str, object]] = []
    max_rounds = 6

    for _ in range(max_rounds):
        ai_msg = llm_with_tools.invoke(messages)
        messages.append(ai_msg)

        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            summary_text = render_natural_language_from_json(question, tool_payloads, llm)
            print("[Answer]")
            print(summary_text)
            if show_json:
                print("\n[Tool JSON]")
                print(json.dumps(tool_payloads, ensure_ascii=False, indent=2, default=str))
            return

        for call in tool_calls:
            tool_name = call.get("name")
            args = call.get("args", {})
            call_id = call.get("id", "")

            selected_tool = tool_map.get(tool_name or "")
            if selected_tool is None:
                tool_output = f"ToolError: unknown tool '{tool_name}'"
            else:
                try:
                    tool_output = selected_tool.invoke(args)
                except Exception as exc:
                    tool_output = f"ToolError: {exc}"

            tool_payloads.append(
                {
                    "tool_name": tool_name,
                    "tool_args": args,
                    "tool_output": tool_output,
                }
            )
            messages.append(ToolMessage(content=str(tool_output), tool_call_id=call_id))

    print("[Answer]")
    print("Tool-calling reached max rounds; please refine the question.")

