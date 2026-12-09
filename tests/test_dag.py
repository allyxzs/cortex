"""Execução topológica do DAG com ondas paralelas (Cortex 2.1.0).

Na 2.0 o orquestrador percorria os nós na ordem da lista, ignorando as
dependências declaradas, e max_parallel_subagents nunca era usado.
"""

import asyncio
import tempfile
from pathlib import Path

from cortex.core.orchestrator import CortexCognitiveOrchestrator
from cortex.core.schemas import AgentRole, SubTaskNode
from cortex.llm.gateway import LLMGateway
from cortex.memory.hierarchical_store import HierarchicalMemoryEngine


class TrackingGateway(LLMGateway):
    """Gateway de teste: plano fora de ordem + medição de concorrência."""

    def __init__(self, nodes):
        super().__init__()
        self._nodes = nodes
        self.active = 0
        self.max_active = 0
        self.prompts = []

    async def generate_plan_dag(self, objective, context_summary):
        return self._nodes

    async def complete(self, role, system_prompt, user_prompt, temperature=0.2):
        if role == AgentRole.CRITIC:
            return await super().complete(role, system_prompt, user_prompt, temperature)
        self.prompts.append(user_prompt)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(0.25)
            return f"output for {user_prompt[:40]}"
        finally:
            self.active -= 1


def _orchestrator(nodes):
    with tempfile.TemporaryDirectory() as tmpdir:
        mem = HierarchicalMemoryEngine(db_path=str(Path(tmpdir) / "dag.sqlite"))
        gateway = TrackingGateway(nodes)
        orch = CortexCognitiveOrchestrator(memory=mem, llm=gateway)
        response = asyncio.run(orch.run("Teste de DAG topológico"))
        return response, gateway


def test_dag_executes_dependencies_before_dependents():
    # Dependente listado ANTES das dependências: o orquestrador deve ordenar.
    nodes = [
        SubTaskNode(
            id="task_c",
            title="Sintese final",
            description="Consolida tudo",
            assigned_role=AgentRole.ORCHESTRATOR,
            dependencies=["task_a", "task_b"],
        ),
        SubTaskNode(
            id="task_a",
            title="Pesquisa",
            description="Levanta contexto",
            assigned_role=AgentRole.RESEARCHER,
        ),
        SubTaskNode(
            id="task_b",
            title="Calculo",
            description="Verifica numeros",
            assigned_role=AgentRole.CODER,
            dependencies=["task_a"],
        ),
    ]
    response, gateway = _orchestrator(nodes)
    assert response.status.value == "completed"
    assert all(n.status.value == "completed" for n in response.plan.nodes)
    # O prompt da síntese final precisa conter as saídas das dependências:
    # prova que task_a e task_b executaram ANTES de task_c.
    synth_prompt = next(p for p in gateway.prompts if "Sintese final" in p)
    assert "[task_a Output]:" in synth_prompt
    assert "[task_b Output]:" in synth_prompt


def test_independent_nodes_run_in_parallel():
    nodes = [
        SubTaskNode(id="n1", title="Um", description="d1", assigned_role=AgentRole.RESEARCHER),
        SubTaskNode(id="n2", title="Dois", description="d2", assigned_role=AgentRole.CODER),
        SubTaskNode(id="n3", title="Tres", description="d3", assigned_role=AgentRole.RESEARCHER),
    ]
    response, gateway = _orchestrator(nodes)
    assert response.status.value == "completed"
    # As 3 tarefas independentes formam uma única onda: pelo menos 2 rodaram juntas.
    assert gateway.max_active >= 2


def test_cyclic_dag_does_not_hang():
    nodes = [
        SubTaskNode(
            id="a", title="A", description="d", assigned_role=AgentRole.RESEARCHER, dependencies=["b"]
        ),
        SubTaskNode(
            id="b", title="B", description="d", assigned_role=AgentRole.CODER, dependencies=["a"]
        ),
    ]
    response, _ = _orchestrator(nodes)
    assert response.status.value == "completed"
    assert all(n.status.value == "completed" for n in response.plan.nodes)
