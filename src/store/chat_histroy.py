from pathlib import Path
from dotenv import load_dotenv
import os
from langchain_community.chat_message_histories import SQLChatMessageHistory

load_dotenv()
STORE_DIR = Path(os.getenv("STORE_DIR") or "")

DB_PATH = STORE_DIR / "chat_history.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

CONNECTION_STRING = f"sqlite:///{DB_PATH.as_posix()}"


def get_session_history(session_id: str):

    return SQLChatMessageHistory(
        session_id=session_id,
        connection=CONNECTION_STRING,
        table_name="chat_messages",
    )
