from langchain_core.messages import trim_messages
from models import llm
from retriever import format_docs
from .budget import ContextBudget
from .token_counter import calculate_remaining_budget, count_prompt_tokens


def trim_history(messages, max_tokens: int):
    return trim_messages(
        messages,
        max_tokens=max_tokens,
        token_counter=llm,
        strategy="last",
        include_system=True,
        start_on="human",
    )


def trim_documents(docs, max_tokens: int):
    selected_docs = []

    for doc in docs:
        formatted_doc = format_docs(selected_docs + [doc])

        context_tokens = llm.get_num_tokens(formatted_doc)

        if context_tokens <= max_tokens:
            selected_docs.append(doc)

    return selected_docs


def trim_history_for_prompt(
    messages,
    input_text: str,
    prompt,
    budget: ContextBudget,
):
    prompt_tokens_count = count_prompt_tokens(
        prompt,
        input=input_text,
        chat_history=[],
    )

    available_history_tokens = budget.available_input_tokens - prompt_tokens_count

    history_limit = max(
        0,
        min(
            available_history_tokens,
            budget.max_history_tokens,
        ),
    )

    trimmed_history = trim_history(messages, history_limit)
    final_prompt_tokens = count_prompt_tokens(
        prompt,
        input=input_text,
        chat_history=trimmed_history,
    )

    if final_prompt_tokens > budget.available_input_tokens:
        raise ValueError(
            f"Rewriting prompt exceeds input budget: "
            f"{final_prompt_tokens} > "
            f"{budget.available_input_tokens}"
        )

    return trimmed_history


def verify_prompt_budget(
    prompt,
    prompt_values: dict,
    budget: ContextBudget,
) -> int:
    prompt_tokens = count_prompt_tokens(
        prompt,
        **prompt_values,
    )

    if prompt_tokens > budget.available_input_tokens:
        raise ValueError(
            f"QA prompt exceeds input budget: "
            f"{prompt_tokens} > {budget.available_input_tokens}"
        )

    return prompt_tokens
