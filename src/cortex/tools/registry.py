from __future__ import annotations

import ast
import asyncio
import inspect
import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional

from cortex.core.schemas import ToolCallRequest, ToolCallResult


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters_schema: Dict[str, Any]
    is_async: bool = False
    requires_sandbox: bool = False

    def model_dump(self) -> Dict[str, Any]:
        return asdict(self)


class ToolRegistry:
    """
    Enterprise Tool Registry supporting:
    - Decorator-based registration (@registry.register)
    - Automatic JSON-Schema extraction from Python type hints
    - Guardrailed AST-verified Python mathematical/code sandbox
    - Telemetry and execution timeout enforcement
    """

    def __init__(self) -> None:
        self._tools: Dict[str, Callable[..., Any]] = {}
        self._specs: Dict[str, ToolSpec] = {}
        self._register_builtin_tools()

    def register(
        self,
        name: Optional[str] = None,
        description: Optional[str] = None,
        requires_sandbox: bool = False,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            t_name = name or func.__name__
            t_desc = description or (func.__doc__ or "No description provided.").strip()
            sig = inspect.signature(func)

            props: Dict[str, Any] = {}
            required: List[str] = []
            for param_name, param in sig.parameters.items():
                ann = param.annotation
                p_type = "string"
                if ann in (int, float, "int", "float"):
                    p_type = "number"
                elif ann in (bool, "bool"):
                    p_type = "boolean"
                props[param_name] = {"type": p_type}
                if param.default is inspect.Parameter.empty:
                    required.append(param_name)

            spec = ToolSpec(
                name=t_name,
                description=t_desc,
                parameters_schema={
                    "type": "object",
                    "properties": props,
                    "required": required,
                },
                is_async=inspect.iscoroutinefunction(func),
                requires_sandbox=requires_sandbox,
            )
            self._tools[t_name] = func
            self._specs[t_name] = spec
            return func

        return decorator

    def list_specs(self) -> List[ToolSpec]:
        return list(self._specs.values())

    async def execute(self, request: ToolCallRequest, timeout: float = 10.0) -> ToolCallResult:
        start = time.perf_counter()
        if request.tool_name not in self._tools:
            return ToolCallResult(
                call_id=request.id,
                tool_name=request.tool_name,
                success=False,
                output=None,
                error=f"Tool '{request.tool_name}' is not registered. Available: {list(self._tools.keys())}",
                execution_time_ms=(time.perf_counter() - start) * 1000.0,
            )

        func = self._tools[request.tool_name]
        spec = self._specs[request.tool_name]

        try:
            if spec.is_async:
                output = await asyncio.wait_for(func(**request.arguments), timeout=timeout)
            else:
                output = await asyncio.wait_for(
                    asyncio.to_thread(func, **request.arguments), timeout=timeout
                )
            return ToolCallResult(
                call_id=request.id,
                tool_name=request.tool_name,
                success=True,
                output=output,
                execution_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )
        except Exception as exc:
            return ToolCallResult(
                call_id=request.id,
                tool_name=request.tool_name,
                success=False,
                output=None,
                error=f"{type(exc).__name__}: {str(exc)}",
                execution_time_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

    def _register_builtin_tools(self) -> None:
        @self.register(
            name="python_ast_sandbox",
            description="Executes safe Python mathematical, data analysis, and algorithmic code inside an AST-validated sandbox.",
            requires_sandbox=True,
        )
        def python_ast_sandbox(code: str) -> str:
            forbidden_nodes = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)
            forbidden_names = {"eval", "exec", "open", "compile", "__import__", "getattr", "setattr", "delattr"}

            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, forbidden_nodes):
                    raise PermissionError(f"Forbidden AST structure detected: {type(node).__name__}")
                if isinstance(node, ast.Name) and node.id in forbidden_names:
                    raise PermissionError(f"Identifier '{node.id}' is blocked by Cortex security policy.")
                # 2.1.0: bloqueia acesso a atributos privados/dunder (ex.: ().__class__
                # .__bases__[0].__subclasses__()), a via clássica de fuga de sandboxes
                # Python. Atributos públicos (math.sqrt, json.dumps) continuam liberados.
                if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                    raise PermissionError(
                        f"Attribute access to '{node.attr}' is blocked by Cortex security policy."
                    )
                # Nomes dunder isolados (ex.: __builtins__) também são bloqueados; o
                # identificador '_' de descarte em loops continua permitido.
                if (
                    isinstance(node, ast.Name)
                    and node.id.startswith("__")
                    and node.id.endswith("__")
                ):
                    raise PermissionError(f"Identifier '{node.id}' is blocked by Cortex security policy.")

            safe_globals = {
                "__builtins__": {
                    "abs": abs,
                    "all": all,
                    "any": any,
                    "enumerate": enumerate,
                    "filter": filter,
                    "float": float,
                    "int": int,
                    "len": len,
                    "list": list,
                    "map": map,
                    "max": max,
                    "min": min,
                    "pow": pow,
                    "range": range,
                    "round": round,
                    "set": set,
                    "sorted": sorted,
                    "str": str,
                    "sum": sum,
                    "tuple": tuple,
                    "zip": zip,
                    "dict": dict,
                },
                "math": math,
                "json": json,
            }
            local_env: Dict[str, Any] = {}
            exec(compile(tree, filename="<cortex_sandbox>", mode="exec"), safe_globals, local_env)
            return json.dumps({k: v for k, v in local_env.items() if not k.startswith("_")}, default=str)

        @self.register(
            name="architecture_blueprint_analyzer",
            description="Evaluates software system designs for throughput, single points of failure, and CAP theorem trade-offs.",
        )
        def architecture_blueprint_analyzer(components: str, expected_rps: int = 1000) -> Dict[str, Any]:
            comp_list = [c.strip().lower() for c in components.split(",") if c.strip()]
            has_cache = any(k in c for c in comp_list for k in ("redis", "cache", "memcached", "cdn"))
            has_queue = any(k in c for c in comp_list for k in ("kafka", "rabbitmq", "sqs", "queue", "pubsub"))
            has_db_replica = any(k in c for c in comp_list for k in ("replica", "postgres", "cluster", "shard"))

            bottlenecks = []
            if expected_rps > 2500 and not has_cache:
                bottlenecks.append("High read pressure without distributed caching layer (e.g., Redis).")
            if expected_rps > 5000 and not has_queue:
                bottlenecks.append("Synchronous write bottleneck; introduce event-driven message broker (Kafka/SQS).")
            if not has_db_replica:
                bottlenecks.append("Single database instance creates SPOF risk under failover.")

            resilience_score = max(0.2, min(1.0, 0.4 + (0.2 if has_cache else 0) + (0.2 if has_queue else 0) + (0.2 if has_db_replica else 0)))
            return {
                "analyzed_components": comp_list,
                "expected_rps": expected_rps,
                "resilience_score": round(resilience_score, 2),
                "identified_bottlenecks": bottlenecks,
                "recommendations": [
                    "Deploy circuit breakers (Resilience4j / Envoy) between microservices.",
                    "Enable OpenTelemetry distributed tracing across async boundaries.",
                ],
            }

        @self.register(
            name="semantic_document_synthesizer",
            description="Extracts structured executive insights, key entities, and action items from raw technical text.",
        )
        def semantic_document_synthesizer(text: str) -> Dict[str, Any]:
            words = text.split()
            sentences = [s.strip() for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
            capitalized_entities = sorted({w.strip(",.:;()") for w in words if w[:1].isupper() and len(w) > 3})
            return {
                "word_count": len(words),
                "sentence_count": len(sentences),
                "key_entities_detected": capitalized_entities[:15],
                "extractive_summary": sentences[:3],
            }
