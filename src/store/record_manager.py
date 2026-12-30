from langchain_classic.indexes import SQLRecordManager
from dotenv import load_dotenv
import os
from pathlib import Path

load_dotenv()
RECORD_DIR = Path(os.getenv("STORE_DIR") or "")

record_manager = SQLRecordManager(
    namespace="document_assistant",
    db_url=f"sqlite:///{RECORD_DIR}/record_manager.db",
)

record_manager.create_schema()
