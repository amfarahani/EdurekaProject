# Edureka AI — Enterprise Document Assistant

A local Generative AI and Agentic AI capstone application that answers natural-language
questions about uploaded enterprise documents, with retrieved source references and conversational follow-ups.

## Setup (Windows)

Requires Python 3.11 or newer (3.12 recommended), internet access for the first
embedding model download and a Groq API key from https://console.groq.com/keys.

Open the project folder in VS Code. In either Command Prompt or PowerShell:

```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

Create a local `.env` by copying `.env.example` in VS Code Explorer. Set:

```ini
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
VECTOR_STORE_PATH=data/vector_store
```

Do not enter a real key in the template or submit `.env`. Groq hosts the selected
model; OpenAI API access is not required.

## Run and use

Open two terminals in the project root:

```
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

```
.\.venv\Scripts\python.exe -m streamlit run ui/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open http://localhost:8501. Select and load a PDF, TXT, CSV, XLS or XLSX file (up to
10 MB). Text extraction, chunking and indexing are performed automatically for
non-Excel files. For a workbook, select a worksheet and index it. The first
embedding operation downloads approximately 80 MB of model data. Ask questions
and follow-ups in Conversational agent mode, or choose Direct RAG for standalone
questions. Expand Sources and details to inspect citations and the agent trace.
Clear conversation starts a fresh chat without removing the selected document.
Stop both processes with Ctrl+C.

API documentation: http://127.0.0.1:8000/docs. Health: http://127.0.0.1:8000/health.

## Sample Documents and Application Testing

The `sampleExampleDocuments/` directory contains two sample enterprise
documents provided for testing and demonstrating the application's
capabilities:

- `Northstar_Employee_Handbook.pdf`: A fictional employee handbook
  containing company policies, employee benefits, purchasing
  procedures, travel expenses, and information security guidelines.
- `Northstar_Operations_Data.xlsx`: A fictional enterprise workbook
  containing project management and IT support ticket data.

Users can upload these documents through the application interface
to demonstrate document ingestion, semantic search, Retrieval-Augmented
Generation (RAG), agentic reasoning, conversational AI, and
response validation. Both documents contain fictional data and
are provided exclusively for testing and demonstration purposes.

## Architecture and workflow

Streamlit UI → FastAPI → format-specific extraction → overlapping chunks →
local MiniLM embeddings → persistent ChromaDB → cosine similarity retrieval →
Groq LLM → cited answer.

- `app/ingestion.py`: PDF extraction, text and tabular ingestion.
- `app/chunking.py`: 1,000-character chunks with 150-character overlap.
- `app/vector_store.py`: local 384-dimensional MiniLM embeddings and similarity search.
- `app/rag.py`: Groq chat client, evidence and follow-up prompts. TLS verification uses the OS trusted certificate store.
- `app/agent.py`: LangGraph plans/retrieves/generates/validates. When there is recent
  conversation history, the planning node resolves context into a standalone retrieval
  question. Retrieved evidence is supplied once to generation. Citation validation
  failures trigger one bounded regeneration using the same evidence.
- `app/safety.py`: request guardrails and structural citation validation.
- `app/api/main.py`: request validation, document processing, indexing, retrieval, RAG
  and agent API. `ui/streamlit_app.py`: document and chat interface.

The implementation covers project foundation, interaction, document ingestion,
chunking, vector storage, retrieval, RAG, agent reasoning, reliability/safety and
local deployment — the ten capstone tasks in one integrated application.

![Edureka AI System Architecture](Edureka_AI_System_Architecture.png)


## Limitations and deployment boundary

This is a single-user local academic prototype, not an authenticated enterprise service.
Only text-bearing PDFs are supported; OCR is not provided. One worksheet is indexed
per uploaded workbook in the UI. The backend indexes three top-ranked chunks per
agent request, and the local embedding model has a 256-token limit, so long chunks
or whole-document aggregates may be incomplete. Citation labels are checked for
validity but are not proof of factual accuracy. The agent has a bounded repair loop
and session memory of six verified exchanges; autonomous decomposition and iterative
retrieval are not implemented. Document registration and chat history are in memory,
so restart may require uploading and indexing again. Files and vectors persist locally.
Retrieved excerpts and relevant conversation context are sent to Groq; use only
documents authorized for external processing. Groq quotas and model access may vary.

For submission, include source code and this documentation; omit local secrets,
virtual environments, uploaded documents, generated embeddings and Git metadata.
