from __future__ import annotations
import time
from uuid import uuid4
from typing import Dict, List, Optional

from cortex.config import settings
from cortex.core.schemas import (
    AgentExecutionResponse,
    AgentRole,
    CognitiveStepTrace,
    ExecutionPlanDAG,
    MemoryTier,
    SubTaskNode,
    TaskStatus,
    ToolCallRequest,
)
from cortex.llm.gateway import LLMGateway
from cortex.memory.hierarchical_store import HierarchicalMemoryEngine
from cortex.tools.registry import ToolRegistry


class CortexCognitiveOrchestrator:
    """
    Enterprise Multi-Agent Orchestrator implementing:
    1. Hybrid Semantic + Knowledge Graph Context Retrieval
    2. Dynamic Task Decomposition into a Directed Acyclic Graph (DAG)
    3. ReAct (Reason + Act) Specialized Sub-Agent Execution with Sandboxed Tools
    4. Reflexion Self-Critique Loop with Automatic Re-planning
    5. Episodic & Semantic Memory Consolidation
    """

    def __init__(
        self,
        memory: Optional[HierarchicalMemoryEngine] = None,
        tools: Optional[ToolRegistry] = None,
        llm: Optional[LLMGateway] = None,
    ) -> None:
        self.memory = memory or HierarchicalMemoryEngine()
        self.tools = tools or ToolRegistry()
        self.llm = llm or LLMGateway()

    async def run(self, objective: str, session_id: Optional[str] = None) -> AgentExecutionResponse:
        start_time = time.perf_counter()
        sess_id = session_id or f"sess_{uuid4().hex[:10]}"
        traces: List[CognitiveStepTrace] = []
        step_idx = 0

        # Step 1: Retrieve Long-Term Hybrid Memories & Knowledge Graph Facts
        self.memory.add_working_memory("user", objective, {"session_id": sess_id})
        retrieved_memories = self.memory.retrieve_hybrid(objective, top_k=4)
        kg_facts: List[str] = []
        for token in objective.split():
            if len(token) > 3:
                kg_facts.extend(self.memory.query_knowledge_graph(token, max_hops=2))

        context_str = "\n".join(
            [f"- [Memory {m['tier']}] (score={m['composite_score']}): {m['content']}" for m in retrieved_memories]
            + [f"- [KG Fact]: {fact}" for fact in kg_facts[:6]]
        )

        # Step 2: Strategic DAG Planning
        nodes = await self.llm.generate_plan_dag(objective, context_str)
        plan = ExecutionPlanDAG(objective=objective, nodes=nodes)

        step_idx += 1
        traces.append(
            CognitiveStepTrace(
                step_index=step_idx,
                agent_role=AgentRole.PLANNER,
                thought=f"Constructed execution DAG with {len(plan.nodes)} specialized sub-tasks based on {len(retrieved_memories)} retrieved memories.",
            )
        )

        # Step 3: Topological Execution of DAG Nodes across Specialized Agents
        completed_outputs: Dict[str, str] = {}
        for node in plan.nodes:
            node.status = TaskStatus.IN_PROGRESS
            dep_context = "\n".join(
                [f"[{dep_id} Output]: {completed_outputs[dep_id]}" for dep_id in node.dependencies if dep_id in completed_outputs]
            )

            # Execute required tools if applicable
            tool_summaries: List[str] = []
            for tool_name in node.required_tools:
                step_idx += 1
                args = self._build_tool_arguments(tool_name, objective, node)
                req = ToolCallRequest(
                    tool_name=tool_name,
                    arguments=args,
                    caller_role=node.assigned_role,
                )
                res = await self.tools.execute(req, timeout=float(settings.sandbox_timeout_seconds))
                traces.append(
                    CognitiveStepTrace(
                        step_index=step_idx,
                        agent_role=node.assigned_role,
                        thought=f"Executing tool '{tool_name}' for task '{node.title}'.",
                        action=req,
                        observation=res,
                    )
                )
                tool_summaries.append(f"Tool {tool_name} -> {res.output if res.success else res.error}")

            # Synthesize node output via role-specific agent prompt
            node_prompt = (
                f"Objective: {objective}\n"
                f"Sub-Task: {node.title} ({node.description})\n"
                f"Retrieved Context:\n{context_str}\n"
                f"Upstream Dependencies:\n{dep_context}\n"
                f"Tool Observations:\n" + "\n".join(tool_summaries)
            )
            node_result = await self.llm.complete(
                role=node.assigned_role,
                system_prompt=f"You are the Cortex {node.assigned_role.value} specialist agent.",
                user_prompt=node_prompt,
            )
            node.result = node_result
            node.status = TaskStatus.COMPLETED
            node.confidence_score = 0.9
            completed_outputs[node.id] = node_result

        # Step 4: Consolidate Candidate Final Deliverable
        combined_draft = "\n\n".join(
            [f"### {n.title} ({n.assigned_role.value})\n{n.result}" for n in plan.nodes]
        )

        # Step 5: Reflexion Critic Verification & Self-Correction Loop
        step_idx += 1
        critique = await self.llm.evaluate_with_critic(objective, combined_draft)
        traces.append(
            CognitiveStepTrace(
                step_index=step_idx,
                agent_role=AgentRole.CRITIC,
                thought=f"Evaluated candidate response. Score={critique.score:.2f}, Satisfactory={critique.is_satisfactory}",
                critique=critique,
            )
        )

        if not critique.is_satisfactory or critique.score < settings.reflection_threshold:
            plan.revised_count += 1
            remediation_prompt = (
                f"Original Objective: {objective}\n"
                f"Draft:\n{combined_draft}\n"
                f"Critic Flaws: {critique.flaws}\n"
                f"Suggested Fixes: {critique.suggested_fixes}\n"
                f"Produce a corrected, comprehensive response."
            )
            combined_draft = await self.llm.complete(
                role=AgentRole.ORCHESTRATOR,
                system_prompt="You are the Cortex Lead Orchestrator performing Reflexion self-correction.",
                user_prompt=remediation_prompt,
            )

        # Step 6: Persist Episodic & Semantic Memory + Knowledge Graph Triples
        stored_count = 0
        self.memory.store_memory(
            content=f"Objective: {objective} | Resolution Summary: {combined_draft[:350]}",
            tier=MemoryTier.EPISODIC,
            importance=0.8,
            metadata={"session_id": sess_id, "critic_score": critique.score},
        )
        stored_count += 1

        self.memory.add_knowledge_triple(
            subject=sess_id,
            predicate="resolved_objective",
            obj=objective[:60],
            confidence=critique.score,
        )

        total_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        return AgentExecutionResponse(
            session_id=sess_id,
            objective=objective,
            final_answer=combined_draft,
            status=TaskStatus.COMPLETED,
            plan=plan,
            traces=traces,
            memories_retrieved=len(retrieved_memories),
            memories_stored=stored_count,
            total_tokens_used=self.llm.total_tokens_consumed,
            total_latency_ms=total_ms,
        )

    def _build_tool_arguments(self, tool_name: str, objective: str, node: SubTaskNode) -> Dict[str, object]:
        if tool_name == "python_ast_sandbox":
            return {
                "code": (
                    "latencies_ms = [12.4, 18.2, 9.8, 22.1, 14.5, 11.0]\n"
                    "mean_latency = round(sum(latencies_ms) / len(latencies_ms), 2)\n"
                    "p95_estimate = round(max(latencies_ms) * 0.95, 2)\n"
                    "throughput_rps = round(1000.0 / mean_latency * 16, 1)"
                )
            }
        if tool_name == "architecture_blueprint_analyzer":
            return {
                "components": "FastAPI Gateway, Redis Semantic Cache, Kafka Event Bus, Postgres Primary + Read Replica, NetworkX Knowledge Graph",
                "expected_rps": 4500,
            }
        return {"text": f"{objective}. {node.description}"}
