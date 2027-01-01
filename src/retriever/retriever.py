from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnablePassthrough,
)
from langchain_core.runnables.history import RunnableWithMessageHistory


from models import llm
from operator import itemgetter
from .helper import format_docs
from .prompts import context_prompt, qa_prompt

from context import (
    ContextBudget,
    trim_history_for_prompt,
    trim_documents,
    count_prompt_tokens,
    verify_prompt_budget,
    calculate_remaining_budget,
)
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


ctx_chain = context_prompt | llm

qa_chain = qa_prompt | llm


def create_context_chain(retriever, budget):

    retrieve_chain = itemgetter("search_query") | retriever

    def calculate_budget(inputs):
        prompt_tokens = count_prompt_tokens(
            qa_prompt,
            input=inputs["input"],
            chat_history=inputs["chat_history"],
            context="",
            language=inputs["language"],
        )

        return calculate_remaining_budget(
            prompt_tokens,
            budget,
        )

    doc_chain = RunnableLambda(
        lambda x: trim_documents(
            x["documents"],
            x["document_budget"],
        )
    )
    return (
        RunnablePassthrough.assign(documents=retrieve_chain)
        | RunnablePassthrough.assign(document_budget=RunnableLambda(calculate_budget))
        | doc_chain
        | RunnableLambda(format_docs)
    )


def create_doc_chain(retriever):

    budget = ContextBudget()

    history_chain = RunnableLambda(
        lambda x: trim_history_for_prompt(
            messages=x["chat_history"],
            input_text=x["input"],
            prompt=context_prompt,
            budget=budget,
        )
    )

    question_chain = RunnableBranch(
        (
            lambda x: not x["chat_history"],
            itemgetter("input"),
        ),
        ctx_chain,
    )
    context_chain = create_context_chain(retriever, budget)

    rag_chain = (
        RunnablePassthrough.assign(chat_history=history_chain)
        | RunnablePassthrough.assign(search_query=question_chain)
        | RunnablePassthrough.assign(context=(context_chain))
        | RunnablePassthrough.assign(answer=qa_chain)
    )

    return RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )
