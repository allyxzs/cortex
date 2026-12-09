# 🧠 Cortex — 2.1.0

<p align="center">
  <img src="https://img.shields.io/badge/Cortex-2.1.0-7c3aed?style=for-the-badge" alt="Cortex 2.1.0">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge" alt="Python 3.11">
  <img src="https://img.shields.io/badge/FastAPI-0.166-009688?style=for-the-badge" alt="FastAPI 0.166">
  <img src="https://img.shields.io/badge/Tests-23_passing-brightgreen?style=for-the-badge" alt="Tests 23 passing">
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="License MIT">
</p>

**Arquitetura Cognitiva Multi-Agente Autônoma** — um planejador DAG decompõe um
objetivo em sub-agentes especializados (Researcher, Coder, Orchestrator), executa
cada um com ferramentas em sandbox, e um Crítico Reflexion verifica o resultado
antes de guardá-lo numa memória hierárquica de 4 camadas (working / episodic /
semantic / knowledge graph). API REST + WebSocket em FastAPI, CLI rica, pronto
para Docker — e funciona **offline, sem nenhum serviço externo**.

<p align="center">
  <img src="assets/demo.gif" alt="Cortex 2.1.0: CLI, Swagger UI e testes" width="860">
</p>

---

## ✨ O que mudou na 2.1.0

A 2.0 era uma arquitetura sólida — mas medida, não presumida. Cada item abaixo
foi reproduzido antes de ser corrigido.

### 🔒 Fuga do sandbox fechada (segurança)

O sandbox Python validado por AST bloqueava `import`/`eval`/`open`, mas nunca
checava **acesso a atributos**. A fuga clássica funcionava:

```python
().__class__.__bases__[0].__subclasses__()   # vazava a hierarquia de classes inteira
```

O validador agora bloqueia acesso a atributos privados/dunder (`__class__`,
`__bases__`, `__subclasses__`, …) e nomes dunder. Os usos legítimos continuam
funcionando — `math.sqrt(16)`, `json.dumps({...})` e `for _ in range(3)` estão
todos cobertos por testes em `tests/test_security.py`.

### ⚡ DAG de verdade topológico + ondas paralelas

Na 2.0 o orquestrador percorria os nós do plano **na ordem da lista**,
ignorando as dependências declaradas — e a configuração
`CORTEX_MAX_PARALLEL_SUBAGENTS` não era lida em lugar nenhum. Agora:

- **Algoritmo de Kahn** agrupa os nós em ondas topológicas; um nó só roda
  depois que suas dependências terminam, e o prompt dele recebe de fato as
  saídas delas.
- Nós independentes na mesma onda rodam **em paralelo** (`asyncio.gather`,
  limitado por um semáforo em `max_parallel_subagents`).
- Um plano cíclico ou quebrado não trava mais: os nós restantes caem para a
  ordem declarada.

Verificado em `tests/test_dag.py`: um plano fora de ordem (dependente listado
antes) ainda entrega as saídas das dependências ao nó final, nós independentes
atingem concorrência ≥ 2, e um DAG cíclico completa sem travar.

### 🌐 Gateway LLM assíncrono (sem travar o event loop)

O `LLMGateway.complete()` usava `urllib.request.urlopen` síncrono dentro de um
método `async` — cada chamada real ao LLM congelava o loop. Agora usa
`httpx.AsyncClient`, com o mesmo fallback local determinístico quando não há
chave ou o provedor falha. A contagem de tokens também passou a ser real:
`tiktoken` (`cl100k_base`) — uma dependência que já existia e nunca era usada.

### 🐳 Docker Compose carregava o arquivo de ambiente errado

O `docker-compose.yml` usava `env_file: .env.example`, então um `.env` de
verdade com a sua chave era ignorado e a chave placeholder
(`sk-your-api-key-here`) era usada no lugar. Corrigido para `.env`.

### 🧪 Testes ×7 e CI

- **23 testes** (eram 3): segurança, topologia/paralelismo do DAG, gateway
  (httpx com `MockTransport` + cache + fallback) e a API REST completa via
  `TestClient`.
- **CI no GitHub Actions** (`.github/workflows/ci.yml`): pytest + ruff no
  Python 3.11 e 3.12.
- Config do ruff no `pyproject.toml` (erros de sintaxe, pyflakes, ordem de
  imports).

### 🖥️ CLI: `--session` e `--json`

```bash
cortex run "Projete um cache distribuido para 5000 RPS" --session sess_01
cortex run "Avalie um blueprint com Redis" --json   # resposta completa em JSON
```

---

## 🖥️ CLI

![Execução do Cortex no CLI: plano DAG, traces e entregável](assets/print-cli.png)

```bash
cortex run "Projete um cache distribuido para 5000 RPS com invalidacao por escrita"
cortex run "Avalie um blueprint com Redis e Postgres para 4500 RPS" --json
cortex stats
cortex serve --host 0.0.0.0 --port 8000
```

O modo local (sem chave) roda o pipeline inteiro — DAG, ferramentas, crítico,
memória — com síntese local determinística. Defina `CORTEX_LLM_API_KEY` para
respostas reais do LLM.

## 🌐 API

![Swagger UI: API do Cortex 2.1](assets/print-swagger.png)

| Método | Rota | O que faz |
| ------ | ---- | --------- |
| GET | `/api/v1/health` | Status, versão, stats da memória, ferramentas |
| POST | `/api/v1/agent/execute` | Executa um objetivo no enxame de agentes |
| POST | `/api/v1/memory/ingest` | Guarda uma memória (working / episodic / semantic / procedural) |
| GET | `/api/v1/memory/search?query=...` | Recuperação híbrida (vetor + decaimento de Ebbinghaus) |
| POST | `/api/v1/memory/kg/triple` | Adiciona uma tripla ao grafo de conhecimento |
| GET | `/api/v1/tools` | Lista as ferramentas e seus schemas |
| WS | `/ws/agent/stream` | Stream: planejamento → traces → resposta final |

Docs: `http://localhost:8000/docs`

---

## 🚀 Como rodar

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

cp .env.example .env   # coloque CORTEX_LLM_API_KEY para respostas reais do LLM (opcional)
cortex serve            # API em http://localhost:8000
```

Ou com Docker:

```bash
cp .env.example .env
docker compose up --build -d
```

### Configuração (`.env`)

| Variável | Padrão | Significado |
| -------- | ------ | ----------- |
| `CORTEX_LLM_API_KEY` | `mock-key-for-local-simulation` | Chave compatível com OpenAI; sem ela, modo local |
| `CORTEX_LLM_PROVIDER` | `openai` | Provedor (OpenAI / Ollama / OpenRouter / vLLM) |
| `CORTEX_LLM_BASE_URL` | `https://api.openai.com/v1` | URL base compatível com OpenAI |
| `CORTEX_LLM_MODEL_PRIMARY` | `gpt-4o` | Modelo principal |
| `CORTEX_MEMORY_DB_PATH` | `./data/cortex_memory.sqlite` | Memória + grafo de conhecimento (SQLite) |
| `CORTEX_MAX_PARALLEL_SUBAGENTS` | `4` | Máximo de nós do DAG por onda em paralelo |
| `CORTEX_REFLECTION_THRESHOLD` | `0.75` | Nota do crítico abaixo disso dispara replanejamento |

## ✅ Testes

![pytest: 23 passed](assets/print-testes.png)

```bash
pytest -q            # 23 passed
ruff check src/ tests/
```

Verificado ao vivo (sem chave, modo local): `cortex run` de ponta a ponta
(3 nós do DAG, 5 traces, nota do crítico 0.92), health/execute/tools/ingestão
de memória + busca na API, e o Swagger UI renderizando a spec OpenAPI real.

---

## ⚠️ Limites honestos

- **O modo local não é um LLM de verdade.** Sem chave, o texto dos agentes é
  uma síntese determinística — o pipeline (planejamento, ferramentas, crítico,
  memória) é real, a prosa é um placeholder.
- **O sandbox é baseado em AST, não é uma prisão de processo.** Ele bloqueia
  as rotas de fuga conhecidas (imports, eval/exec/open, acesso dunder), mas não
  substitui rodar código não confiável num container ou VM.
- **O streaming do WebSocket é de grão grosso:** os traces são enviados depois
  que a execução termina, não a cada passo.
- **A busca semântica usa embeddings determinísticos por hash**, não um modelo
  de embedding real — suficiente para recall local, não para busca semântica de
  produção.
- **A memória é um arquivo SQLite local** — um processo só, sem replicação.

---

## 📁 Estrutura

```text
cortex/
├── Dockerfile / docker-compose.yml
├── pyproject.toml / requirements.txt
├── .env.example
├── src/cortex/
│   ├── __init__.py / config.py / cli.py
│   ├── core/
│   │   ├── schemas.py                # DAG, traces, critiques, contratos de tools
│   │   └── orchestrator.py           # Planejador DAG + ondas topológicas + Reflexion
│   ├── llm/gateway.py                # Gateway httpx + cache semântico + fallback local
│   ├── memory/hierarchical_store.py  # Memória em 4 camadas + grafo (SQLite)
│   ├── tools/registry.py             # Registro de tools + sandbox AST reforçado
│   └── api/server.py                 # FastAPI REST + WebSocket
└── tests/
    ├── test_cortex_enterprise.py     # suíte original (memória, sandbox, pipeline)
    ├── test_security.py              # tentativas de fuga do sandbox
    ├── test_dag.py                   # topologia, paralelismo, ciclos
    ├── test_gateway.py               # caminho httpx, cache, fallback, tokens
    └── test_api.py                   # endpoints REST
```

Licença MIT.
