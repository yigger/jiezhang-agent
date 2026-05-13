from __future__ import annotations

import argparse
import json


def _parse_memory_kv(raw_pair: str) -> tuple[str, object]:
    if "=" not in raw_pair:
        raise ValueError("memory must use key=value format")
    key, raw_value = raw_pair.split("=", 1)
    key = key.strip()
    raw_value = raw_value.strip()
    if not key:
        raise ValueError("memory key cannot be empty")
    try:
        value = json.loads(raw_value)
    except json.JSONDecodeError:
        value = raw_value
    return key, value


def _print_chat_help() -> None:
    print("[Commands]")
    print("  /exit                Exit chat")
    print("  /session             Show active session info")
    print("  /new                 Start a new session")
    print("  /memory key=value    Save long-term memory for current user")


def main() -> None:
    parser = argparse.ArgumentParser(description="IM-style billing agent chat")
    parser.add_argument("--user-id", type=int, required=True, help="Authenticated user ID (required).")
    parser.add_argument(
        "--tenant-id",
        default="default",
        help="Tenant/organization ID (default: default).",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Continue an existing session by session_id.",
    )
    parser.add_argument(
        "--new-session",
        action="store_true",
        help="Force creating a fresh session.",
    )
    parser.add_argument(
        "--history-turns",
        type=int,
        default=6,
        help="How many recent turns to load as context (default: 6).",
    )
    parser.add_argument(
        "--memory-db",
        default=".data/agent_memory.sqlite3",
        help="SQLite path for session+memory persistence.",
    )
    args = parser.parse_args()

    if args.user_id <= 0:
        parser.error("--user-id must be a positive integer.")

    from jiezhang_agent.config import load_settings
    from jiezhang_agent.memory_store import MemoryStore
    from jiezhang_agent.service import answer_with_statement_tools
    from jiezhang_agent.session_store import SessionIdentity, SessionStore

    settings = load_settings()
    session_store = SessionStore(args.memory_db)
    memory_store = MemoryStore(args.memory_db)

    if args.new_session or not args.session_id:
        active_session_id = session_store.create_session(
            tenant_id=args.tenant_id,
            user_id=args.user_id,
            title="IM Chat",
        )
    else:
        active_session_id = args.session_id
        session_store.assert_session_owner(
            SessionIdentity(
                tenant_id=args.tenant_id,
                user_id=args.user_id,
                session_id=active_session_id,
            )
        )

    identity = SessionIdentity(
        tenant_id=args.tenant_id,
        user_id=args.user_id,
        session_id=active_session_id,
    )

    print("[Chat Started]")
    print(
        json.dumps(
            {
                "tenant_id": args.tenant_id,
                "user_id": args.user_id,
                "session_id": active_session_id,
                "memory_db": args.memory_db,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    _print_chat_help()

    while True:
        try:
            user_text = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Exit]")
            break

        if not user_text:
            continue
        if user_text in {"/exit", "exit", "quit"}:
            print("[Exit]")
            break
        if user_text == "/session":
            print(
                json.dumps(
                    {
                        "tenant_id": identity.tenant_id,
                        "user_id": identity.user_id,
                        "session_id": identity.session_id,
                        "history_turns": args.history_turns,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            continue
        if user_text == "/new":
            new_sid = session_store.create_session(
                tenant_id=args.tenant_id,
                user_id=args.user_id,
                title="IM Chat",
            )
            identity = SessionIdentity(
                tenant_id=args.tenant_id,
                user_id=args.user_id,
                session_id=new_sid,
            )
            print(f"[New Session] {new_sid}")
            continue
        if user_text.startswith("/memory "):
            raw_pair = user_text[len("/memory ") :].strip()
            try:
                memory_key, value = _parse_memory_kv(raw_pair)
                memory_store.upsert_memory(
                    tenant_id=identity.tenant_id,
                    user_id=identity.user_id,
                    memory_key=memory_key,
                    value=value,
                    source="manual_chat_command",
                    confidence=1.0,
                )
                print(f"[Memory Saved] {memory_key}")
            except Exception as exc:
                print(f"[Memory Error] {exc}")
            continue

        answer_with_statement_tools(
            question=user_text,
            user_id=args.user_id,
            settings=settings,
            show_json=False,
            session_store=session_store,
            memory_store=memory_store,
            identity=identity,
            history_turns=args.history_turns,
        )


if __name__ == "__main__":
    main()

