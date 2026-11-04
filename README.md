# Cortex v2.0 Enterprise — Autonomous Multi-Agent Cognitive Architecture

Uma evolução arquitetural completa e pronta para produção inspirada no agente **Cortex (`allyxzs/cortex`)**, expandindo um loop básico de agente para uma **Arquitetura Cognitiva Multi-Agente Hierárquica** com planejamento em grafo (DAG), memória em 4 camadas, reflexão autocrítica (Reflexion), sandbox AST seguro e servidor REST/WebSocket em FastAPI.

---

## Principais Evoluções em Relação à Versão Original

1. **Orquestração Multi-Agente baseada em Grafo Acíclico Dirigido (DAG)**:
   - Decomposição automática de objetivos complexos em sub-tarefas com dependências explícitas (`Planner` -> `Researcher` -> `Coder` -> `Orchestrator` -> `Critic`).
2. **Motor de Memória Cognitiva em 4 Camadas (`HierarchicalMemoryEngine`)**:
   - **Working Memory**: Buffer de curto prazo com consolidação automática de contexto excedente.
   - **Episodic Memory**: Registro temporal persistido em SQLite das execuções e sessões passadas.
   - **Semantic Memory**: Busca vetorial determinística combinada com a **Curva de Esquecimento de Ebbinghaus** (decadência temporal + reforço por frequência de acesso e importância).
   - **Knowledge Graph (`NetworkX` + SQLite)**: Grafo de conhecimento de triplas `(sujeito, predicado, objeto)` com inferência multi-hop.
3. **Loop de Autocorreção Reflexion (`Critic Agent`)**:
   - Avalia quantitativamente a resposta candidata (`score`, `flaws`, `suggested_fixes`) e dispara replanejamento/refinamento automático caso fique abaixo do limiar de qualidade (`CORTEX_REFLECTION_THRESHOLD`).
4. **Sandbox Python Verificado por AST (`ToolRegistry`)**:
   - Execução isolada de código matemático e algorítmico com inspeção estática da Árvore Sintática Abstrata (`ast`), bloqueando imports de sistema, I/O de arquivos e chamadas perigosas (`eval`, `exec`, `open`, `__import__`).
5. **Gateway LLM Multi-Provedor com Cache Semântico e Fallback Offline**:
   - Compatível com OpenAI, Anthropic (via proxy/OpenRouter), Ollama e vLLM, além de contar com um **Sintetizador Cognitivo Local Determinístico** para testes de CI/CD ou operação offline sem chaves de API.
6. **Pronto para Publicação e Deploy**:
   - Empacotamento moderno via `pyproject.toml` (PEP 621), CLI interativa rica com `Typer` + `Rich`, API REST + WebSocket em tempo real com `FastAPI`, `Dockerfile`, `docker-compose.yml` e suíte de testes `pytest`.

---

## Estrutura do Projeto

```text
cortex_v2_enterprise/
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── src/
│   └── cortex/
│       ├── __init__.py
│       ├── config.py                  # Configurações tipadas (Pydantic Settings)
│       ├── cli.py                     # Interface de Linha de Comando (Typer + Rich)
│       ├── core/
│       │   ├── schemas.py             # Contratos de dados, DAG, Traces e Critiques
│       │   └── orchestrator.py        # Orquestrador Multi-Agente ReAct + Reflexion
│       ├── memory/
│       │   └── hierarchical_store.py  # Memória em 4 camadas + Knowledge Graph
│       ├── tools/
│       │   └── registry.py            # Registro dinâmico de Tools + AST Sandbox
│       ├── llm/
│       │   └── gateway.py             # Gateway LLM com Cache Semântico e Fallback
│       └── api/
│           └── server.py              # Servidor FastAPI REST + WebSocket Streaming
└── tests/
    └── test_cortex_enterprise.py      # Testes automatizados de ponta a ponta
```

---

## Como Executar e Publicar

### 1. Instalação Local (Desenvolvimento)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 2. Executar via CLI (Interativo com Tabelas Rich)
```bash
cortex run "Projete uma arquitetura distribuída de microsserviços para 5.000 RPS com cache semântico"
cortex stats
```

### 3. Subir a API REST e WebSocket
```bash
cortex serve --host 0.0.0.0 --port 8000
```
- Documentação Swagger UI: `http://localhost:8000/docs`
- Healthcheck: `GET /api/v1/health`
- Execução de Agente: `POST /api/v1/agent/execute`
- Ingestão de Memória: `POST /api/v1/memory/ingest`
- Grafo de Conhecimento: `POST /api/v1/memory/kg/triple`
- Streaming em Tempo Real: `WS /ws/agent/stream`

### 4. Executar com Docker Compose
```bash
docker compose up --build -d
```

### 5. Rodar a Suíte de Testes
```bash
pytest -v
```
