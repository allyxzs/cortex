from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from cortex import __version__
from cortex.core.orchestrator import CortexCognitiveOrchestrator
from cortex.core.schemas import AgentExecutionResponse, MemoryTier

app = FastAPI(
    title="Cortex v2.1 Enterprise Autonomous Agent API",
    description="Multi-Agent Cognitive Architecture with Hierarchical Memory, DAG Planning, Reflexion Critic, and Sandboxed Tool Execution.",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

orchestrator = CortexCognitiveOrchestrator()


class ExecuteTaskPayload(BaseModel):
    objective: str = Field(..., min_length=3, description="Complex objective or query for the Cortex agent swarm.")
    session_id: Optional[str] = Field(default=None, description="Optional session identifier for episodic continuity.")


class MemoryIngestPayload(BaseModel):
    content: str = Field(..., min_length=3)
    tier: MemoryTier = Field(default=MemoryTier.SEMANTIC)
    importance: float = Field(default=0.75, ge=0.0, le=1.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class KnowledgeTriplePayload(BaseModel):
    subject: str
    predicate: str
    object: str
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)


@app.get("/api/v1/health")
async def health_check() -> Dict[str, Any]:
    return {
        "status": "healthy",
        "version": __version__,
        "memory_stats": orchestrator.memory.stats(),
        "registered_tools": [t.name for t in orchestrator.tools.list_specs()],
    }


@app.post("/api/v1/agent/execute", response_model=AgentExecutionResponse)
async def execute_agent_objective(payload: ExecuteTaskPayload) -> AgentExecutionResponse:
    return await orchestrator.run(objective=payload.objective, session_id=payload.session_id)


@app.post("/api/v1/memory/ingest")
async def ingest_memory(payload: MemoryIngestPayload) -> Dict[str, str]:
    mem_id = orchestrator.memory.store_memory(
        content=payload.content,
        tier=payload.tier,
        importance=payload.importance,
        metadata=payload.metadata,
    )
    return {"status": "stored", "memory_id": mem_id}


@app.get("/api/v1/memory/search")
async def search_memory(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    return orchestrator.memory.retrieve_hybrid(query=query, top_k=top_k)


@app.post("/api/v1/memory/kg/triple")
async def add_kg_triple(payload: KnowledgeTriplePayload) -> Dict[str, str]:
    triple_id = orchestrator.memory.add_knowledge_triple(
        subject=payload.subject,
        predicate=payload.predicate,
        obj=payload.object,
        confidence=payload.confidence,
    )
    return {"status": "indexed", "triple_id": triple_id}


@app.get("/api/v1/tools")
async def list_registered_tools() -> List[Dict[str, Any]]:
    return [spec.model_dump() for spec in orchestrator.tools.list_specs()]


@app.websocket("/ws/agent/stream")
async def websocket_agent_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            objective = data.get("objective", "")
            session_id = data.get("session_id")
            await websocket.send_json({"event": "planning_started", "objective": objective})
            result = await orchestrator.run(objective=objective, session_id=session_id)
            for trace in result.traces:
                await websocket.send_json(
                    {
                        "event": "cognitive_trace",
                        "step": trace.step_index,
                        "role": trace.agent_role.value,
                        "thought": trace.thought,
                    }
                )
            await websocket.send_json(
                {
                    "event": "execution_completed",
                    "session_id": result.session_id,
                    "final_answer": result.final_answer,
                    "latency_ms": result.total_latency_ms,
                }
            )
    except WebSocketDisconnect:
        pass
