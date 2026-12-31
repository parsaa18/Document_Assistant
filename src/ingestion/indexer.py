from langchain_core.indexing.api import index
from store import load_vector_store, save_vector_store, record_manager


def index_documents(chunks):

    store = load_vector_store()

    result = index(
        chunks,
        record_manager,
        store,
        cleanup="full",
        source_id_key="source",
        key_encoder="sha256",
    )

    print("\nIndexing results:")
    for key, value in result.items():
        print(f"{key}: {value}")
    save_vector_store(store)

    return result
