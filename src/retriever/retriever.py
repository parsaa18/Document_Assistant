from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from .reranker import create_reranker


def create_hybrid_retriever(store, chunks, k=20):
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = k

    vector_retriever = store.as_retriever(search_kwargs={"k": k})

    return EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5],
    )


def create_retriever_with_reranker(store, chunks, k=20, top_n=4):
    base_retriever = create_hybrid_retriever(store, chunks, k)

    return create_reranker(base_retriever, top_n)
