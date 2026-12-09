from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4


class AgentRole(str, Enum):
    ORCHESTRATOR = "orchestrator"
    PLANNER = "planner"
    RESEARCHER = "researcher"
    CODER = "coder"
    CRITIC = "critic"
    MEMORY_MANAGER = "memory_manager"


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"
    REPLANNING = "replanning"


class MemoryTier(str, Enum):
    WORKING = "working"       # Short-term context window & active scratchpad
    EPISODIC = "episodic"     # Temporal event log & past execution traces
    SEMANTIC = "semantic"     # Vector embeddings & knowledge graph triples
    PROCEDURAL = "procedural" # Learned workflows, prompts & tool heuristics


@dataclass
class ToolCallRequest:
    tool_name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    caller_role: AgentRole = AgentRole.ORCHESTRATOR
    id: str = field(default_factory=lambda: f"call_{uuid4().hex[:8]}")

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ToolCallResult:
    call_id: str
    tool_name: str
    success: bool
    output: Any
    error: Optional[str] = None
    execution_time_ms: float = 0.0

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SubTaskNode:
    id: str
    title: str
    description: str
    assigned_role: AgentRole
    dependencies: List[str] = field(default_factory=list)
    required_tools: List[str] = field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[str] = None
    confidence_score: float = 0.0
    retries: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.assigned_role, str):
            self.assigned_role = AgentRole(self.assigned_role)
        if isinstance(self.status, str):
            self.status = TaskStatus(self.status)

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionPlanDAG:
    objective: str
    nodes: List[SubTaskNode] = field(default_factory=list)
    plan_id: str = field(default_factory=lambda: f"plan_{uuid4().hex[:8]}")
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    revised_count: int = 0

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CritiqueEvaluation:
    is_satisfactory: bool
    score: float
    strengths: List[str] = field(default_factory=list)
    flaws: List[str] = field(default_factory=list)
    suggested_fixes: List[str] = field(default_factory=list)
    requires_replan: bool = False

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CognitiveStepTrace:
    step_index: int
    agent_role: AgentRole
    thought: str
    action: Optional[ToolCallRequest] = None
    observation: Optional[ToolCallResult] = None
    critique: Optional[CritiqueEvaluation] = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentExecutionResponse:
    session_id: str
    objective: str
    final_answer: str
    status: TaskStatus
    plan: ExecutionPlanDAG
    traces: List[CognitiveStepTrace] = field(default_factory=list)
    memories_retrieved: int = 0
    memories_stored: int = 0
    total_tokens_used: int = 0
    total_latency_ms: float = 0.0

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)
