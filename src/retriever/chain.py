from operator import itemgetter

from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnablePassthrough,
)
from langchain_core.runnables.history import RunnableWithMessageHistory

from models import llm
from store import get_session_history

from context import (
    ContextBudget,
    trim_history_for_prompt,
    trim_documents,
    count_prompt_tokens,
    verify_prompt_budget,
    calculate_remaining_budget,
)

from .helper import format_docs
from .prompts import context_prompt, qa_prompt
from .language import detect_language

ctx_chain = context_prompt | llm
qa_chain = qa_prompt | llm


def create_context_chain(retriever, budget: ContextBudget):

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

    return (
        RunnablePassthrough.assign(documents=retrieve_chain)
        | RunnablePassthrough.assign(document_budget=RunnableLambda(calculate_budget))
        | RunnableLambda(
            lambda x: trim_documents(
                x["documents"],
                x["document_budget"],
            )
        )
        | RunnableLambda(format_docs)
    )


def verify_qa_input(inputs, budget: ContextBudget):
    verify_prompt_budget(
        prompt=qa_prompt,
        prompt_values={
            "input": inputs["input"],
            "chat_history": inputs["chat_history"],
            "context": inputs["context"],
            "language": inputs["language"],
        },
        budget=budget,
    )

    return inputs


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

    language_chain = RunnableLambda(lambda x: detect_language(x["input"]))
    rag_chain = (
        RunnablePassthrough.assign(language=language_chain)
        | RunnablePassthrough.assign(chat_history=history_chain)
        | RunnablePassthrough.assign(search_query=question_chain)
        | RunnablePassthrough.assign(context=context_chain)
        | RunnableLambda(lambda x: verify_qa_input(x, budget))
        | RunnablePassthrough.assign(answer=qa_chain)
    )

    return RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )
