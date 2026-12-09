import asyncio
import tempfile
from pathlib import Path

from cortex.core.orchestrator import CortexCognitiveOrchestrator
from cortex.core.schemas import MemoryTier, ToolCallRequest
from cortex.memory.hierarchical_store import HierarchicalMemoryEngine
from cortex.tools.registry import ToolRegistry


def test_hierarchical_memory_and_kg():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = str(Path(tmpdir) / "test_mem.sqlite")
        mem = HierarchicalMemoryEngine(db_path=db_file)

        mem.store_memory(
            content="Cortex v2 uses Ebbinghaus forgetting curves and vector similarity for hybrid recall.",
            tier=MemoryTier.SEMANTIC,
            importance=0.95,
        )
        mem.add_knowledge_triple("cortex", "implements", "reflexion_loop", confidence=0.99)

        results = mem.retrieve_hybrid("Ebbinghaus vector recall", top_k=3)
        assert len(results) >= 1
        assert results[0]["composite_score"] > 0.0

        kg_facts = mem.query_knowledge_graph("cortex", max_hops=2)
        assert any("reflexion_loop" in f for f in kg_facts)


def test_ast_sandbox_security_and_execution():
    registry = ToolRegistry()
    safe_req = ToolCallRequest(
        tool_name="python_ast_sandbox",
        arguments={"code": "result = sum([i * i for i in range(10)])"},
    )
    res = asyncio.run(registry.execute(safe_req))
    assert res.success is True
    assert "285" in str(res.output)

    # Verify security policy blocks imports
    unsafe_req = ToolCallRequest(
        tool_name="python_ast_sandbox",
        arguments={"code": "import os\nos.system('echo hacked')"},
    )
    unsafe_res = asyncio.run(registry.execute(unsafe_req))
    assert unsafe_res.success is False
    assert "PermissionError" in (unsafe_res.error or "")


def test_full_cognitive_orchestrator_pipeline():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = str(Path(tmpdir) / "orch_mem.sqlite")
        mem = HierarchicalMemoryEngine(db_path=db_file)
        orchestrator = CortexCognitiveOrchestrator(memory=mem)

        response = asyncio.run(
            orchestrator.run("Design a high-throughput distributed event-driven microservice architecture.")
        )
        assert response.status.value == "completed"
        assert len(response.plan.nodes) >= 2
        assert len(response.traces) >= 3
        assert response.total_latency_ms > 0
