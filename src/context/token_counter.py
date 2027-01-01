from .budget import ContextBudget
from models import llm


def count_prompt_tokens(prompt, **prompt_values) -> int:
    messages = prompt.format_messages(**prompt_values)

    return llm.get_num_tokens_from_messages(messages)
