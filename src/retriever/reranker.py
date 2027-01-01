from models import cross_encoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_classic.retrievers import ContextualCompressionRetriever


def create_reranker(base_retriever, top_n=4):

    compressor = CrossEncoderReranker(
        model=cross_encoder,
        top_n=top_n,
    )

    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )
