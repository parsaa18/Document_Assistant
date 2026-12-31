from pathlib import Path
from dotenv import load_dotenv
import os
import faiss

from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from models import embedding

load_dotenv()

VECTOR_DB_DIR = Path(os.getenv("STORE_DIR") or "" + "/vector_db")
print(VECTOR_DB_DIR)
EMBEDDING_DIM = 768


def create_vector_store():

    return FAISS(
        embedding_function=embedding,
        index=faiss.IndexFlatL2(EMBEDDING_DIM),
        docstore=InMemoryDocstore(),
        index_to_docstore_id={},
    )


def load_vector_store():
    index_file = VECTOR_DB_DIR / "index.faiss"
    pickle_file = VECTOR_DB_DIR / "index.pkl"

    if index_file.exists() and pickle_file.exists():
        return FAISS.load_local(
            str(VECTOR_DB_DIR),
            embeddings=embedding,
            allow_dangerous_deserialization=True,
        )

    return create_vector_store()


def save_vector_store(store):

    store.save_local(str(VECTOR_DB_DIR))
