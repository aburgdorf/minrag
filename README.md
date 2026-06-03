# minrag

A minimal, console-based RAG (Retrieval-Augmented Generation) system.

- **FastAPI** – HTTP interface, no UI
- **LiteLLM** – pluggable LLM and embedding provider (configurable via env)
- **Qdrant** – vector database for stored text chunks
- **Docker Compose** – one command to start everything

## Quick start

```bash
cp .env.example .env   # fill in API_KEY (and LLM_HOST if you use a proxy)
docker compose up --build
```

The API is then available at `http://localhost:8000`
(interactive docs at `http://localhost:8000/docs`).

## Configuration

All settings are environment variables (see `.env.example`):

| Variable           | Description                                          | Default                  |
| ------------------ | ---------------------------------------------------- | ------------------------ |
| `LLM_MODEL`        | LiteLLM chat model name                              | `gpt-4o-mini`            |
| `EMBEDDING_MODEL`  | LiteLLM embedding model name                         | `text-embedding-3-small` |
| `LLM_HOST`         | API base URL / LiteLLM proxy (empty = provider default) | –                     |
| `API_KEY`          | API key for the LLM/embedding provider               | –                        |
| `QDRANT_COLLECTION`| Qdrant collection name                               | `documents`              |

Model names follow [LiteLLM](https://docs.litellm.ai/docs/providers) conventions,
e.g. `ollama/llama3`, `azure/<deployment>`, `anthropic/claude-3-5-sonnet-latest`.

## API

### `POST /chat` – talk to the LLM directly

```bash
curl -X POST localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message": "Hello, who are you?"}'
```

### `POST /documents` – write texts into the vector DB

```bash
curl -X POST localhost:8000/documents \
  -H 'Content-Type: application/json' \
  -d '{"texts": ["Qdrant is a vector database.", "LiteLLM unifies LLM APIs."]}'
```

### `POST /query` – RAG query (retrieve + answer)

```bash
curl -X POST localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question": "What is Qdrant?"}'
```

Returns the generated `answer` plus the retrieved `sources`.

### `GET /health`

Liveness probe.
