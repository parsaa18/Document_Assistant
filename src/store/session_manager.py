import sqlite3

from .chat_histroy import DB_PATH, get_session_history


def init_sessions_table():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)


def create_session(session_id: str, title: str):
    title = title.strip().replace("\n", " ")[:50] or "New Chat"

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO sessions (session_id, title)
            VALUES (?, ?)
            """,
            (session_id, title),
        )


def update_session_activity(session_id: str):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            UPDATE sessions
            SET updated_at = CURRENT_TIMESTAMP
            WHERE session_id = ?
            """,
            (session_id,),
        )


def get_sessions():
    with sqlite3.connect(DB_PATH) as conn:
        return conn.execute("""
            SELECT session_id, title
            FROM sessions
            ORDER BY updated_at DESC
            """).fetchall()


def import_existing_sessions():
    """Import sessions already stored by SQLChatMessageHistory."""
    with sqlite3.connect(DB_PATH) as conn:
        try:
            rows = conn.execute(
                "SELECT DISTINCT session_id FROM chat_messages"
            ).fetchall()
        except sqlite3.OperationalError:
            return

    for (session_id,) in rows:
        history = get_session_history(session_id)

        first_message = next(
            (m.content for m in history.messages if m.type == "human"),
            "Previous Chat",
        )

        create_session(session_id, str(first_message))
