from __future__ import annotations

from langchain_core.embeddings import Embeddings

from src.config import EmbeddingConfig


def build_embeddings(config: EmbeddingConfig) -> Embeddings:
    provider = config.provider
    model = config.model

    if provider in {"openai", "openai_compatible", "siliconflow"}:
        # SiliconFlow 的 embedding API 兼容 OpenAI 格式，因此复用 LangChain 的 OpenAIEmbeddings。
        from langchain_openai import OpenAIEmbeddings

        api_key = config.api_key or None
        base_url = config.base_url or None
        if not api_key:
            raise ValueError("Missing embedding api_key. Please set SILICONFLOW_API_KEY in .env.")

        return OpenAIEmbeddings(
            model=model,
            api_key=api_key,
            base_url=base_url,
            # OpenAI-compatible 服务应让服务端使用目标模型自己的 tokenizer。
            check_embedding_ctx_length=False,
            # SiliconFlow 偶发 SSL 瞬时断连，提高客户端重试次数
            max_retries=6,
        )

    raise ValueError(f"Unsupported embedding provider: {provider}")
