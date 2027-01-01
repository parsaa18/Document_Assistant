from .budget import ContextBudget
from models import llm


def calculate_remaining_budget(
    prompt_tokens: int,
    budget: ContextBudget,
) -> int:
    remaining = budget.available_input_tokens - prompt_tokens

    return max(0, min(remaining, budget.max_document_tokens))


def count_prompt_tokens(prompt, **prompt_values) -> int:
    messages = prompt.format_messages(**prompt_values)

    return llm.get_num_tokens_from_messages(messages)
