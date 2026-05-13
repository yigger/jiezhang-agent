from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
try:
    # LangChain v1: legacy chains moved to langchain-classic.
    from langchain_classic.chains import create_sql_query_chain
except ImportError:
    # Backward compatibility for older LangChain.
    from langchain.chains import create_sql_query_chain
from sqlalchemy import create_engine

from jiezhang_agent.config import Settings, build_llm
from jiezhang_agent.db_utils import build_db_for_prompt, build_mysql_uri, enforce_safe_sql, run_query
from jiezhang_agent.memory_store import MemoryStore
from jiezhang_agent.session_store import SessionIdentity, SessionStore
from jiezhang_agent.statement_tools import build_statement_tools


def _build_history_snippet(messages: list[BaseMessage], max_chars: int = 1800) -> str:
    """
    Convert recent messages into a compact plain-text snippet.

    Why we do this:
    - `create_sql_query_chain` receives a single `question` string.
    - We still want conversation continuity, so we fold recent context into the question.
    """
    lines: list[str] = []
    for msg in messages:
        kind = getattr(msg, "type", "")
        if kind not in {"human", "ai"}:
            continue
        prefix = "User" if kind == "human" else "Assistant"
        content = str(getattr(msg, "content", "")).strip().replace("\n", " ")
        if content:
            lines.append(f"{prefix}: {content}")
    snippet = "\n".join(lines)
    return snippet[:max_chars]


def _compose_question_with_context(question: str, history_snippet: str, memory_snippet: str) -> str:
    if not history_snippet and not memory_snippet:
        return question

    parts = [
        "You are answering the latest user question with conversation context.",
    ]
    if memory_snippet:
        parts.append("User profile memory:")
        parts.append(memory_snippet)
    if history_snippet:
        parts.append("Recent conversation:")
        parts.append(history_snippet)
    parts.append("Latest user question:")
    parts.append(question)
    return "\n".join(parts)


def render_natural_language_from_json(question: str, tool_payloads: list[dict[str, object]], llm) -> str:
    payload_json = json.dumps(tool_payloads, ensure_ascii=False, default=str)
    prompt = (
        "You are a billing assistant.\n"
        "Based on tool-returned JSON, produce concise and accurate output in Chinese.\n"
        "Requirements:\n"
        "1) Summarize in exactly 5 bullet points.\n"
        "2) Point 1: overall summary.\n"
        "3) Point 2: spending category analysis.\n"
        "4) Point 3: top 5 large expenses.\n"
        "5) Point 4: time distribution.\n"
        "6) Point 5: notable observations.\n"
        "7) Do not fabricate data not present in JSON.\n\n"
        f"User question: {question}\n"
        f"Tool JSON: {payload_json}\n"
    )
    return str(llm.invoke(prompt).content).strip()


def answer_question(
    question: str,
    settings: Settings,
    session_store: SessionStore | None = None,
    memory_store: MemoryStore | None = None,
    identity: SessionIdentity | None = None,
    history_turns: int = 6,
) -> None:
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

    history_snippet = ""
    memory_snippet = ""
    if session_store and identity:
        recent_messages = session_store.list_recent_langchain_messages(identity, limit=max(1, history_turns * 2))
        history_snippet = _build_history_snippet(recent_messages)
    if memory_store and identity:
        memory_snippet = memory_store.render_memories_for_prompt(identity.tenant_id, identity.user_id, limit=10)

    enriched_question = _compose_question_with_context(question, history_snippet, memory_snippet)

    generated = query_chain.invoke({"question": enriched_question})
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

    # Persist only user question + final result summary as session history.
    if session_store and identity:
        session_store.append_message(identity, role="human", content=question)
        session_store.append_message(
            identity,
            role="ai",
            content=f"Executed SQL: {safe_sql}\nRows: {json.dumps(rows, ensure_ascii=False, default=str)}",
        )


def answer_with_statement_tools(
    question: str,
    user_id: int,
    settings: Settings,
    show_json: bool = False,
    session_store: SessionStore | None = None,
    memory_store: MemoryStore | None = None,
    identity: SessionIdentity | None = None,
    history_turns: int = 6,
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

    memory_block = ""
    history_messages: list[BaseMessage] = []
    if session_store and identity:
        history_messages = session_store.list_recent_langchain_messages(identity, limit=max(1, history_turns * 2))
    if memory_store and identity:
        memory_block = memory_store.render_memories_for_prompt(identity.tenant_id, identity.user_id, limit=10)

    # SystemMessage explains how to use memory without leaking data across users.
    system_content = (
        "You are a billing assistant. Use tool outputs as source of truth and never fabricate.\n"
        "User memories are only style/preferences hints and must not override factual tool results."
    )
    if memory_block:
        system_content += f"\n\nCurrent user memory (this user only):\n{memory_block}"

    messages: list[BaseMessage] = [SystemMessage(content=system_content)]
    messages.extend(history_messages)
    messages.append(HumanMessage(content=question))

    if session_store and identity:
        session_store.append_message(identity, role="human", content=question)

    tool_payloads: list[dict[str, Any]] = []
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
            if session_store and identity:
                session_store.append_message(identity, role="ai", content=summary_text)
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
            tool_message = ToolMessage(content=str(tool_output), tool_call_id=call_id)
            messages.append(tool_message)

            if session_store and identity:
                session_store.append_message(
                    identity,
                    role="tool",
                    content=str(tool_output),
                    meta={"tool_name": tool_name, "tool_args": args, "tool_call_id": call_id},
                )

    print("[Answer]")
    print("Tool-calling reached max rounds; please refine the question.")
    if session_store and identity:
        session_store.append_message(
            identity,
            role="ai",
            content="Tool-calling reached max rounds; please refine the question.",
        )
