from langchain_ollama import OllamaLLM, OllamaEmbeddings

embedding = OllamaEmbeddings(
    model="nomic-embed-text",
)

llm = OllamaLLM(model="qwen3:4b", temperature=0.3, num_ctx=8192)
