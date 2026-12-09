from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from cortex.config import settings
from cortex.core.schemas import MemoryTier


def _deterministic_embedding(text: str, dim: int = 128) -> np.ndarray:
    """
    Generates a deterministic pseudo-semantic vector using n-gram feature hashing.
    Acts as a zero-dependency local fallback when remote embedding APIs are offline.
    """
    vec = np.zeros(dim, dtype=np.float32)
    tokens = text.lower().split()
    if not tokens:
        return vec
    for i, token in enumerate(tokens):
        h = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if (h // dim) % 2 == 0 else -1.0
        vec[idx] += sign * (1.0 / (1.0 + 0.05 * i))
        if i + 1 < len(tokens):
            bg = f"{token}_{tokens[i+1]}"
            hb = int(hashlib.md5(bg.encode("utf-8")).hexdigest(), 16)
            vec[hb % dim] += 0.5
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


class HierarchicalMemoryEngine:
    """
    4-Tier Cognitive Memory Engine:
    1. Working Memory: Fast in-memory ring buffer with token-aware pruning.
    2. Episodic Memory: SQLite-backed temporal event log with decay scoring.
    3. Semantic Memory: Vector similarity + Ebbinghaus retention weighting.
    4. Knowledge Graph: Multi-hop entity-relation-entity directed graph backed by SQLite.
    """

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or settings.memory_db_path
        self.working_memory: List[Dict[str, Any]] = []
        self.max_working_items = 25
        self.kg_adjacency: Dict[str, List[Tuple[str, str, float]]] = defaultdict(list)
        self.kg_nodes: set[str] = set()
        self._init_sqlite()
        self._load_graph_from_db()

    def _init_sqlite(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    tier TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    importance REAL DEFAULT 0.5,
                    access_count INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL,
                    last_accessed TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kg_triples (
                    id TEXT PRIMARY KEY,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object TEXT NOT NULL,
                    confidence REAL DEFAULT 1.0,
                    source_memory_id TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _load_graph_from_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT subject, predicate, object, confidence FROM kg_triples"
            ).fetchall()
            for subj, pred, obj, conf in rows:
                s, o = subj.lower(), obj.lower()
                self.kg_nodes.update((s, o))
                self.kg_adjacency[s].append((pred, o, float(conf)))

    def add_working_memory(self, role: str, content: str, meta: Optional[Dict[str, Any]] = None) -> None:
        entry = {
            "role": role,
            "content": content,
            "metadata": meta or {},
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.working_memory.append(entry)
        if len(self.working_memory) > self.max_working_items:
            evicted = self.working_memory.pop(0)
            if len(evicted["content"]) > 80:
                self.store_memory(
                    content=evicted["content"],
                    tier=MemoryTier.EPISODIC,
                    importance=0.6,
                    metadata=evicted["metadata"],
                )

    def store_memory(
        self,
        content: str,
        tier: MemoryTier = MemoryTier.SEMANTIC,
        importance: float = 0.7,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        now = datetime.now(timezone.utc).isoformat()
        mem_id = f"mem_{hashlib.sha1(f'{content}_{now}'.encode()).hexdigest()[:12]}"
        emb = _deterministic_embedding(content)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO memories
                (id, tier, content, metadata, embedding, importance, access_count, created_at, last_accessed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mem_id,
                    tier.value,
                    content,
                    json.dumps(metadata or {}),
                    emb.tobytes(),
                    float(np.clip(importance, 0.0, 1.0)),
                    1,
                    now,
                    now,
                ),
            )
            conn.commit()
        return mem_id

    def add_knowledge_triple(
        self,
        subject: str,
        predicate: str,
        obj: str,
        confidence: float = 0.9,
        source_memory_id: Optional[str] = None,
    ) -> str:
        now = datetime.now(timezone.utc).isoformat()
        triple_id = f"kg_{hashlib.md5(f'{subject}_{predicate}_{obj}'.encode()).hexdigest()[:10]}"
        s_norm, o_norm = subject.strip().lower(), obj.strip().lower()
        self.kg_nodes.update((s_norm, o_norm))
        self.kg_adjacency[s_norm].append((predicate.strip(), o_norm, confidence))

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO kg_triples
                (id, subject, predicate, object, confidence, source_memory_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (triple_id, s_norm, predicate.strip(), o_norm, confidence, source_memory_id, now),
            )
            conn.commit()
        return triple_id

    def retrieve_hybrid(
        self,
        query: str,
        top_k: int = 5,
        tier_filter: Optional[MemoryTier] = None,
    ) -> List[Dict[str, Any]]:
        q_emb = _deterministic_embedding(query)
        now = datetime.now(timezone.utc)

        sql = "SELECT id, tier, content, metadata, embedding, importance, access_count, last_accessed FROM memories"
        params: Tuple[Any, ...] = ()
        if tier_filter:
            sql += " WHERE tier = ?"
            params = (tier_filter.value,)

        scored_results: List[Dict[str, Any]] = []
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
            for r_id, r_tier, r_content, r_meta, r_emb_bytes, r_imp, r_acc, r_last in rows:
                emb = np.frombuffer(r_emb_bytes, dtype=np.float32)
                sim = float(np.dot(q_emb, emb))

                try:
                    last_dt = datetime.fromisoformat(r_last)
                    hours_elapsed = max(0.0, (now - last_dt).total_seconds() / 3600.0)
                except Exception:
                    hours_elapsed = 24.0

                stability = 24.0 * (1.0 + 0.5 * math.log1p(r_acc))
                recency_score = math.exp(-hours_elapsed / stability)

                composite_score = (0.60 * sim) + (0.25 * r_imp) + (0.15 * recency_score)
                scored_results.append(
                    {
                        "id": r_id,
                        "tier": r_tier,
                        "content": r_content,
                        "metadata": json.loads(r_meta),
                        "similarity": round(sim, 4),
                        "composite_score": round(composite_score, 4),
                    }
                )

            scored_results.sort(key=lambda x: x["composite_score"], reverse=True)
            top_matches = scored_results[:top_k]

            for item in top_matches:
                conn.execute(
                    "UPDATE memories SET access_count = access_count + 1, last_accessed = ? WHERE id = ?",
                    (now.isoformat(), item["id"]),
                )
            conn.commit()

        return top_matches

    def query_knowledge_graph(self, entity: str, max_hops: int = 2) -> List[str]:
        entity_norm = entity.strip().lower()
        if entity_norm not in self.kg_nodes:
            return []

        facts: List[str] = []
        visited = {entity_norm}
        frontier = [(entity_norm, 0)]

        while frontier:
            curr, depth = frontier.pop(0)
            if depth >= max_hops:
                continue
            for rel, neighbor, conf in self.kg_adjacency.get(curr, []):
                facts.append(f"({curr}) --[{rel} (conf={conf:.2f})]--> ({neighbor})")
                if neighbor not in visited:
                    visited.add(neighbor)
                    frontier.append((neighbor, depth + 1))
        return facts

    def stats(self) -> Dict[str, Any]:
        with sqlite3.connect(self.db_path) as conn:
            total_mem = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            total_kg = conn.execute("SELECT COUNT(*) FROM kg_triples").fetchone()[0]
        return {
            "working_memory_items": len(self.working_memory),
            "persisted_memories": total_mem,
            "knowledge_graph_nodes": len(self.kg_nodes),
            "knowledge_graph_edges": total_kg,
        }
