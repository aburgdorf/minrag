"""Thin wrapper around LiteLLM for completions and embeddings."""

from litellm import aembedding, acompletion

from app.config import get_settings


async def embed(texts: list[str]) -> list[list[float]]:
    """Return an embedding vector for each input text."""
    settings = get_settings()
    response = await aembedding(
        model=settings.embedding_model,
        input=texts,
        api_base=settings.llm_host,
        api_key=settings.api_key,
    )
    # litellm returns data sorted by `index`; keep that order explicit.
    items = sorted(response["data"], key=lambda d: d["index"])
    return [item["embedding"] for item in items]


async def complete(messages: list[dict]) -> str:
    """Run a chat completion and return the assistant message content."""
    settings = get_settings()
    response = await acompletion(
        model=settings.llm_model,
        messages=messages,
        api_base=settings.llm_host,
        api_key=settings.api_key,
    )
    return response["choices"][0]["message"]["content"]
