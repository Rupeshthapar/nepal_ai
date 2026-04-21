# 🇳🇵 Nepal AI — Prototype Setup Guide

> Production-grade Nepal-centric AI assistant.  
> Optimised for **4 GB VRAM + Intel i7 8th gen** laptops.

---

## 📁 Project Structure

```
nepal_ai/
├── api/
│   ├── main.py                  ← FastAPI app factory
│   └── routes/
│       ├── chat.py              ← POST /api/v1/query  (main endpoint)
│       └── health.py            ← GET  /api/v1/health
├── core/
│   ├── config.py                ← All settings (loaded from .env)
│   ├── schemas.py               ← Pydantic models (request/response)
│   ├── language_detector.py     ← Nepali / English / mixed detection
│   ├── intent_classifier.py     ← legal / history / form / poetry / chat
│   ├── date_converter.py        ← BS ↔ AD Bikram Sambat conversion
│   ├── response_formatter.py    ← LLM output → structured NepalAIResponse
│   └── orchestrator.py          ← Full pipeline (no memory)
├── rag/
│   ├── embedder.py              ← sentence-transformers multilingual
│   ├── indexer.py               ← Build FAISS indexes from JSON
│   └── retriever.py             ← Semantic search over indexes
├── llm/
│   ├── client.py                ← Async Ollama HTTP client
│   └── prompts/
│       └── templates.py         ← Per-domain prompt templates
├── data/                        ← YOUR knowledge base data lives here
│   ├── legal/                   ← Nepal constitution, acts, rulings
│   │   └── constitution_articles.json
│   ├── history/                 ← Historical events
│   │   └── nepal_history.json
│   └── cultural/                ← Festivals, geography, literature
│       └── nepal_culture.json
├── scripts/
│   └── manage_data.py           ← CLI: add / update / reindex / list / delete
├── tests/
│   └── test_core.py             ← Unit tests (no Ollama needed)
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚙️ System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| RAM | 8 GB | 16 GB |
| VRAM | 4 GB | 8 GB |
| CPU | Intel i7 8th gen | Intel i7 10th gen+ |
| Storage | 5 GB free | 10 GB free |
| OS | Ubuntu 20.04 / Windows 10+ | Ubuntu 22.04 |
| Python | 3.10 | 3.11 |

---

## 🚀 Step 1 — Install Python Dependencies

```bash
cd nepal_ai
python -m venv venv

# Linux / Mac
source venv/bin/activate

# Windows
venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🤖 Step 2 — Install Ollama and Download a Model

Ollama runs your LLM locally.

```bash
# Install Ollama (Linux / Mac)
curl -fsSL https://ollama.com/install.sh | sh

# Windows: download installer from https://ollama.com/download
```

Download a model that fits in 4 GB VRAM (choose one):

```bash
# Best balance — 2 GB, fast, good Nepali understanding
ollama pull llama3.2:3b

# Alternative — 2.3 GB, excellent instruction following
ollama pull phi3:mini

# Smallest — 1.6 GB, fastest responses
ollama pull gemma2:2b
```

Start Ollama (keep this terminal open):

```bash
ollama serve
```

---

## 🔧 Step 3 — Configure Environment

```bash
cp .env.example .env
```

Edit `.env` if needed (defaults work for most laptops):
```
OLLAMA_MODEL=llama3.2:3b   # change to phi3:mini or gemma2:2b if needed
```

---

## 📚 Step 4 — Build the Knowledge Base Indexes

This step embeds all your JSON data into FAISS indexes.  
The embedding model (~420 MB) downloads automatically on first run.

```bash
# Build all three domain indexes (legal + history + cultural)
python scripts/manage_data.py reindex --domain all
```

You should see output like:
```
Re-indexing domain: legal...
[legal] 8 docs → 24 chunks
[legal] Index saved to rag/knowledge_bases/legal
✓ Domain 'legal' indexed successfully.
```

---

## ▶️ Step 5 — Start the API Server

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Open in browser:
- **API Docs (Swagger):** http://localhost:8000/docs
- **Health check:** http://localhost:8000/api/v1/health

---

## 💬 Step 6 — Test the API

```bash
# Legal question in Nepali
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "नेपालको संविधानमा मौलिक हकहरू के के छन्?"}'

# History question in English
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "When did Nepal become a republic?"}'

# Form assistance
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How do I apply for a Nepali passport?"}'

# Poetry generation
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Write a poem about the Himalayas in Nepali"}'

# BS to AD date conversion
curl "http://localhost:8000/api/v1/date/convert?year=2080&calendar=BS"
```

---

## 📊 Expected Response Format

Every response follows this exact structure:

```json
{
  "answer_np": "नेपालको संविधान २०७२ अनुसार, धारा १७ मा...",
  "answer_en": "According to the Constitution of Nepal 2015, Article 17 states...",
  "intent": "legal_query",
  "sub_intent": "constitution",
  "sources": [
    {
      "title": "Article 17 - Right to Freedom",
      "source_name": "Nepal Law Commission",
      "effective_date": "2015-09-20",
      "version": "1.0"
    }
  ],
  "follow_up_suggestions_np": ["धारा १८ समानताको हकबारे जान्न चाहनुहुन्छ?"],
  "follow_up_suggestions_en": ["Would you like to know about Article 18 on equality?"],
  "confidence": 0.87,
  "needs_clarification": false,
  "date_conversions": []
}
```

---

## 📁 Adding Your Own Data

### Add a new legal document:

```bash
# 1. Create a JSON file with your data
# Format: see data/legal/constitution_articles.json for reference

# 2. Validate it
python scripts/manage_data.py validate --file path/to/new_act.json

# 3. Add and re-index
python scripts/manage_data.py add --domain legal --file path/to/new_act.json
```

### Update existing data:

```bash
# Edit the JSON file directly in data/legal/, data/history/, or data/cultural/
# Then re-index:
python scripts/manage_data.py reindex --domain legal
```

### List all documents:

```bash
python scripts/manage_data.py list --domain legal
python scripts/manage_data.py list --domain history
python scripts/manage_data.py list --domain cultural
```

### Delete a document by ID:

```bash
python scripts/manage_data.py delete --domain legal --doc-id const_art_1
```

---

## ✅ Run Tests (no Ollama needed)

```bash
pytest tests/test_core.py -v
```

---

## 🔥 JSON Data Schema (for adding new knowledge)

```json
{
  "id": "unique_id_here",
  "title": "Document title in English",
  "content_en": "Full content in English.",
  "content_np": "पूर्ण सामग्री नेपालीमा।",
  "category": "constitution | citizenship | criminal | event | festival | ...",
  "tags": ["tag1", "tag2"],
  "source_name": "Nepal Law Commission",
  "effective_date": "2015-09-20",
  "version": "1.0",
  "amendment_history": []
}
```

**All fields are required.**  The `id` must be unique across all files in a domain.

---

## 🧠 Switching LLM Models

Edit `.env`:
```
OLLAMA_MODEL=phi3:mini
```

Restart the server. No re-indexing needed — the embedding model is separate from the LLM.

---

## 📈 Scaling to Production (Future)

When you have more resources, upgrade in this order:
1. **Better LLM** → `ollama pull llama3.1:8b` (needs 8 GB VRAM)
2. **Better embeddings** → change `EMBEDDING_MODEL` to `intfloat/multilingual-e5-large`
3. **More data** → just add JSON files and run `reindex`
4. **Add GPU** → set `EMBEDDING_DEVICE=cuda` in `.env`
5. **PostgreSQL** → for document metadata storage at scale
6. **Docker** → `docker-compose up` (add docker-compose.yml)

---

## ⚠️ Troubleshooting

| Problem | Solution |
|---------|----------|
| `Cannot reach Ollama` | Run `ollama serve` in a separate terminal |
| `Index not found for domain 'legal'` | Run `python scripts/manage_data.py reindex --domain all` |
| Slow first response | Embedding model loading (only once); subsequent calls are fast |
| Out of memory | Switch to `gemma2:2b` in `.env` |
| Nepali text not displaying | Use a Unicode font (Noto Sans Devanagari) |
