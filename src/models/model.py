from langchain_ollama import OllamaLLM, OllamaEmbeddings

embedding = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://127.0.0.1:11434",
    client_kwargs={"trust_env": False},
)

llm = OllamaLLM(
    model="qwen3:4b",
    temperature=0.3,
    base_url="http://127.0.0.1:11434",
    client_kwargs={"trust_env": False},
)
