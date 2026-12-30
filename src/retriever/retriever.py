from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnablePassthrough,
)
from langchain_core.runnables.history import RunnableWithMessageHistory


from models import llm
from operator import itemgetter
from .helper import format_docs, trim_messages_history
from store import get_session_history
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever


def create_hybrid_retriever(store, chunks, k=4):
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = k

    vector_retriever = store.as_retriever(search_kwargs={"k": k})

    return EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5],
    )


context_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            based on the history of the chat rewrite the question into standalone question, if the question is already standalone simply return it
            do not answer the question
            """,
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)


qa_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You're a helpful document assistant.

            Answer in {language} using only the provided context.
            If the context doesn't contain the answer, say you don't know.

            Cite your sources using their source filenames.

            Context:
            {context}
            """,
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)


ctx_chain = context_prompt | llm | StrOutputParser()

qa_chain = qa_prompt | llm | StrOutputParser()


def create_doc_chain(retriever):

    trim_history = RunnableLambda(lambda x: trim_messages_history(x["chat_history"]))

    context_chain = RunnableBranch(
        (
            lambda x: not x["chat_history"],
            itemgetter("input"),
        ),
        ctx_chain,
    )

    rag_chain = (
        RunnablePassthrough.assign(chat_history=trim_history)
        | RunnablePassthrough.assign(search_query=context_chain)
        | RunnablePassthrough.assign(
            context=(
                itemgetter("search_query") | retriever | RunnableLambda(format_docs)
            )
        )
        | RunnablePassthrough.assign(answer=qa_chain)
    )

    return RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )
