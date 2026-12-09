from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CortexSettings:
    env: str = field(default_factory=lambda: os.getenv("CORTEX_ENV", "development"))
    log_level: str = field(default_factory=lambda: os.getenv("CORTEX_LOG_LEVEL", "INFO"))
    host: str = field(default_factory=lambda: os.getenv("CORTEX_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("CORTEX_PORT", "8000")))

    # LLM Routing & Fallback
    llm_provider: str = field(default_factory=lambda: os.getenv("CORTEX_LLM_PROVIDER", "openai"))
    llm_api_key: str = field(default_factory=lambda: os.getenv("CORTEX_LLM_API_KEY", "mock-key-for-local-simulation"))
    llm_base_url: str = field(default_factory=lambda: os.getenv("CORTEX_LLM_BASE_URL", "https://api.openai.com/v1"))
    llm_model_primary: str = field(default_factory=lambda: os.getenv("CORTEX_LLM_MODEL_PRIMARY", "gpt-4o"))
    llm_model_fast: str = field(default_factory=lambda: os.getenv("CORTEX_LLM_MODEL_FAST", "gpt-4o-mini"))
    embedding_model: str = field(default_factory=lambda: os.getenv("CORTEX_EMBEDDING_MODEL", "text-embedding-3-small"))

    # Cognitive Engine Settings
    max_reasoning_steps: int = field(default_factory=lambda: int(os.getenv("CORTEX_MAX_REASONING_STEPS", "12")))
    reflection_threshold: float = field(default_factory=lambda: float(os.getenv("CORTEX_REFLECTION_THRESHOLD", "0.75")))
    memory_db_path: str = field(default_factory=lambda: os.getenv("CORTEX_MEMORY_DB_PATH", "./data/cortex_memory.sqlite"))
    enable_semantic_cache: bool = field(default_factory=lambda: os.getenv("CORTEX_ENABLE_SEMANTIC_CACHE", "true").lower() == "true")
    sandbox_timeout_seconds: int = field(default_factory=lambda: int(os.getenv("CORTEX_SANDBOX_TIMEOUT_SECONDS", "10")))
    max_parallel_subagents: int = field(default_factory=lambda: int(os.getenv("CORTEX_MAX_PARALLEL_SUBAGENTS", "4")))

    def ensure_dirs(self) -> None:
        Path(self.memory_db_path).parent.mkdir(parents=True, exist_ok=True)


settings = CortexSettings()
settings.ensure_dirs()
