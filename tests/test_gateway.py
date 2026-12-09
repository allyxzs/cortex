"""Gateway LLM assíncrono com httpx + contagem real de tokens (Cortex 2.1.0).

Na 2.0 a chamada HTTP usava urllib síncrono dentro de um método async
(bloqueando o event loop) e a contagem de tokens era uma estimativa fixa.
"""

import asyncio
import json

import httpx

from cortex.config import settings
from cortex.core.schemas import AgentRole
from cortex.llm.gateway import LLMGateway, _count_tokens


def test_token_count_uses_tiktoken_when_available():
    # "hello world" = 2 tokens no encoding cl100k_base.
    assert _count_tokens("hello world") == 2
    assert _count_tokens("hello world") < _count_tokens(
        "hello world, this is a much longer sentence with many more tokens"
    )


def test_mock_mode_counts_real_tokens():
    gateway = LLMGateway()
    asyncio.run(gateway.complete(AgentRole.RESEARCHER, "sys", "Ola mundo, conte tokens"))
    assert gateway.total_tokens_consumed > 0
    # Não é mais a estimativa antiga (palavras do prompt + da resposta).
    assert gateway.total_tokens_consumed >= _count_tokens("Ola mundo, conte tokens")


def test_http_path_uses_httpx_and_caches(monkeypatch):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        assert request.headers["Authorization"] == "Bearer sk-test"
        assert json.loads(request.content)["model"] == settings.llm_model_primary
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "resposta via httpx"}}],
                "usage": {"total_tokens": 42},
            },
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(settings, "llm_api_key", "sk-test")
    gateway = LLMGateway(http_client=httpx.AsyncClient(transport=transport))

    out = asyncio.run(gateway.complete(AgentRole.CODER, "sys", "prompt unico de teste"))
    assert out == "resposta via httpx"
    assert gateway.total_tokens_consumed == 42

    # Segunda chamada idêntica vem do cache semântico: sem nova requisição.
    out2 = asyncio.run(gateway.complete(AgentRole.CODER, "sys", "prompt unico de teste"))
    assert out2 == "resposta via httpx"
    assert calls["n"] == 1


def test_http_failure_falls_back_to_local_synthesis(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    monkeypatch.setattr(settings, "llm_api_key", "sk-test")
    gateway = LLMGateway(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    out = asyncio.run(gateway.complete(AgentRole.RESEARCHER, "sys", "qualquer coisa"))
    assert "SYNTHESIS" in out
