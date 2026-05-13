# Session & Memory Guide (LangChain Agent)

This document explains how session/memory works in this project and why it prevents cross-user data mixing.

## 1) Core Concepts

### 1.1 Session isolation identity

We use three fields to isolate data:

- `tenant_id`: organization/workspace boundary
- `user_id`: user boundary
- `session_id`: conversation boundary

In code, this is represented by:

- `SessionIdentity` in `jiezhang_agent/session_store.py`

Every message read/write is checked against this identity.

### 1.2 Memory layers

- Short-term memory: recent chat messages in one session (`chat_messages`)
- Long-term memory: user profile/preferences across sessions (`user_memories`)
- Business data: records from your real business DB (not chat memory)

## 2) Database Schema (SQLite)

Both session history and user memory are persisted in the same SQLite file (default: `.data/agent_memory.sqlite3`).

### 2.1 `chat_sessions`

- One row per session
- Includes owner (`tenant_id`, `user_id`)

### 2.2 `chat_messages`

- One row per message
- Includes `role` (`human`, `ai`, `tool`, `system`)
- Includes owner fields and `session_id`

### 2.3 `user_memories`

- Primary key: `(tenant_id, user_id, memory_key)`
- Stores user-level memory by key/value

## 3) How runtime flow works

### 3.1 Request in CLI

`jiezhang_agent/cli.py`:

1. Parse args (`--tenant-id`, `--user-id`, `--session-id`, `--new-session`)
2. Build `SessionStore` + `MemoryStore`
3. Create or validate session ownership
4. Start IM loop (`input()`), route user message to `service.py`
5. Allow in-chat commands like `/memory key=value`, `/new`, `/session`, `/exit`

### 3.2 Service before model call

`jiezhang_agent/service.py`:

1. Load recent session messages (`history_turns`)
2. Load user memories
3. Inject these into model input

Tool mode adds a `SystemMessage` with memory block.

### 3.3 Service after model call

1. Persist current user message
2. Persist tool outputs (`role=tool`) if any
3. Persist final assistant answer

## 4) Why this avoids user mixing

The key rule is: every read/write enforces owner identity.

`SessionStore.assert_session_owner(...)` blocks access when:

- Session exists but belongs to another `(tenant_id, user_id)`
- Or session does not exist

So even if someone passes another session id, data cannot be fetched.

## 5) CLI usage examples

### 5.1 Start IM chat

```bash
python main.py --tenant-id team_a --user-id 1001 --new-session
```

### 5.2 Continue an existing session

```bash
python main.py --tenant-id team_a --user-id 1001 --session-id <session_id>
```

### 5.3 In-chat command examples

- `/session` show active session
- `/new` create a new session and continue chatting
- `/memory preferred_currency=CNY` save long-term memory
- `/memory style={"tone":"brief","language":"zh-CN"}` save JSON memory
- `/exit` end chat

## 6) Mapping to LangChain concepts

- `HumanMessage`, `AIMessage`, `SystemMessage`, `ToolMessage` are LangChain message primitives.
- We persist and restore these message types in `SessionStore.list_recent_langchain_messages`.
- Tool calling is done with `llm.bind_tools(tools)`.

If later you want more built-in components, you can migrate to:

- `RunnableWithMessageHistory`
- `SQLChatMessageHistory`

Current project keeps storage explicit first, which is better for learning and debugging.

## 7) Next recommended improvements

1. Add API layer (FastAPI) and extract identity from JWT instead of CLI args.
2. Add TTL/retention policy for old messages.
3. Add summary memory compaction for very long sessions.
4. Add automated tests for cross-user isolation.

## 8) References

1. LangChain docs - RunnableWithMessageHistory  
https://python.langchain.com/docs/how_to/message_history/
2. LangChain API - SQLChatMessageHistory  
https://python.langchain.com/api_reference/community/chat_message_histories/langchain_community.chat_message_histories.sql.SQLChatMessageHistory.html
