from ingestion import index_documents, load_chunks
from retriever import create_doc_chain, create_retriever_with_reranker
from store import load_vector_store
import os


def main():

    chunks = load_chunks()
    index_documents(chunks)
    store = load_vector_store()

    retriever = create_retriever_with_reranker(store, chunks, k=20, top_n=4)
    chain = create_doc_chain(retriever)
    result = chain.invoke(
        {
            "language": "english",
            "input": "fill the blank : ____ is a major source of greenhouse gas emissions in many urban areas.",
        },
        config={"configurable": {"session_id": "session-1"}},
    )
    print(result["answer"])


if __name__ == "__main__":
    main()
