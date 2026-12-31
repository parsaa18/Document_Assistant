from langchain_core.messages import trim_messages
from models import llm


def format_docs(docs):
    return "\n\n".join(
        f"Source: {doc.metadata.get('source', 'Unknown')}\n"
        f"Content: {doc.page_content}"
        for doc in docs
    )


def trim_messages_history(messages):
    return trim_messages(
        messages,
        max_tokens=3000,
        token_counter=llm,
        strategy="last",
        include_system=True,
        start_on="human",
    )
