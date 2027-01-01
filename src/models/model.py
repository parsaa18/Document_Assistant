from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

embedding = OllamaEmbeddings(
    model="nomic-embed-text",
)

llm = OllamaLLM(model="qwen3:4b", temperature=0.3, num_ctx=8192)

cross_encoder = HuggingFaceCrossEncoder(
    model_name="Qwen/Qwen3-Reranker-0.6B",
    model_kwargs={"device": "cpu"},
)
