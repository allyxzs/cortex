"""Endpoints da API REST (Cortex 2.1.0)."""

import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cortex.api import server
from cortex.core.orchestrator import CortexCognitiveOrchestrator
from cortex.memory.hierarchical_store import HierarchicalMemoryEngine


@pytest.fixture(scope="module")
def client():
    with tempfile.TemporaryDirectory() as tmpdir:
        mem = HierarchicalMemoryEngine(db_path=str(Path(tmpdir) / "api.sqlite"))
        server.orchestrator = CortexCognitiveOrchestrator(memory=mem)
        with TestClient(server.app) as c:
            yield c


def test_health_reports_version_and_tools(client):
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["version"] == "2.1.0"
    assert "python_ast_sandbox" in data["registered_tools"]
    assert data["memory_stats"]["persisted_memories"] == 0


def test_execute_agent_end_to_end(client):
    res = client.post(
        "/api/v1/agent/execute",
        json={"objective": "Projete um cache distribuido para 5000 RPS"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "completed"
    assert len(data["plan"]["nodes"]) >= 2
    assert len(data["traces"]) >= 3
    assert data["memories_stored"] == 1
    assert data["total_latency_ms"] > 0


def test_execute_rejects_short_objective(client):
    res = client.post("/api/v1/agent/execute", json={"objective": "oi"})
    assert res.status_code == 422


def test_memory_ingest_and_search(client):
    res = client.post(
        "/api/v1/memory/ingest",
        json={"content": "Cortex 2.1 usa DAG topologico com ondas paralelas", "tier": "semantic"},
    )
    assert res.status_code == 200
    assert res.json()["status"] == "stored"

    res = client.get("/api/v1/memory/search", params={"query": "DAG topologico ondas paralelas"})
    assert res.status_code == 200
    assert any("DAG topologico" in item["content"] for item in res.json())


def test_knowledge_graph_triple(client):
    res = client.post(
        "/api/v1/memory/kg/triple",
        json={"subject": "cortex", "predicate": "usa", "object": "dag_topologico"},
    )
    assert res.status_code == 200
    assert res.json()["status"] == "indexed"


def test_list_tools(client):
    res = client.get("/api/v1/tools")
    assert res.status_code == 200
    names = {t["name"] for t in res.json()}
    assert names == {"python_ast_sandbox", "architecture_blueprint_analyzer", "semantic_document_synthesizer"}
