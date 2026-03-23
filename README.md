# Resume RAG (Retrieval-Augmented Generation)

A local RAG system that lets you ask questions about your resume using the NVIDIA DeepSeek API.

## Features

- ✅ **Local Vector Database** - Uses Chroma (no cloud storage)
- ✅ **Local Embeddings** - HuggingFace embeddings (no API calls for embeddings)
- ✅ **Streaming Responses** - Real-time answer generation
- ✅ **Source Citations** - Shows which resume sections were used
- ✅ **PDF & Text Support** - Works with both .pdf and .txt resume files
- ✅ **FastAPI Server** - REST API with streaming support
- ✅ **Interactive Chat** - Command-line or programmatic interface

## Quick Start

### 1. Setup Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows CMD)
venv\Scripts\activate

# Activate (Windows PowerShell)
venv\Scripts\Activate.ps1

# Activate (Mac/Linux)
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API Key

```bash
# Copy template
cp .env.example .env

# Edit .env and add your NVIDIA API key
```

## Usage Options

### Option A: Interactive Chat

```bash
python rag_pipeline.py
```

Then ask questions like:
- "What are my key skills?"
- "Which companies have I worked for?"
- "What is my experience with Python?"

### Option B: FastAPI Server

**Terminal 1 - Start Server:**
```bash
python api.py
```

Expected output:
```
INFO:     Uvicorn running on http://127.0.0.1:8000
✓ RAG system ready!
```

**Terminal 2 - Query API:**

**Basic Query:**
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question":"What are my skills?"}'
```

**Stream Response:**
```bash
curl -X POST "http://localhost:8000/stream" \
  -H "Content-Type: application/json" \
  -d '{"question":"Tell me about your experience"}'
```

**Using Python Client:**
```bash
python test_api.py
```

### Option C: Batch Queries

```bash
python example_queries.py
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Welcome & documentation |
| `GET` | `/health` | Health check |
| `GET` | `/info` | RAG system info |
| `POST` | `/query` | Query resume (full response) |
| `POST` | `/stream` | Stream response token-by-token |
| `POST` | `/reload` | Rebuild vector database |

### Interactive API Documentation

After starting the server, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Example API Requests

```python
import requests

# Query endpoint
response = requests.post(
    "http://localhost:8000/query",
    json={"question": "What companies have I worked for?"}
)
print(response.json())

# Stream endpoint
response = requests.post(
    "http://localhost:8000/stream",
    json={"question": "Describe your experience"},
    stream=True
)
for chunk in response.iter_content(decode_unicode=True):
    print(chunk, end="", flush=True)
```

## File Structure

```
.
├── rag_pipeline.py        # Main RAG system
├── api.py                 # FastAPI server
├── test_api.py           # API client example
├── example_queries.py     # Batch query examples
├── rebuild_db.py         # Rebuild vector database
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variable template
└── chroma_db/            # Local vector store (auto-created)
```

## API Configuration

The system uses:
- **LLM**: Meta Llama 3.1 8B via NVIDIA API
- **Embeddings**: all-MiniLM-L6-v2 (HuggingFace, local)
- **Vector Store**: Chroma (local, persistent)

## How It Works

1. **Document Loading**: Resume is loaded and split into chunks (500 tokens, 100 overlap)
2. **Embedding**: Chunks are converted to vector embeddings locally
3. **Storage**: Vectors are stored in local Chroma database
4. **Retrieval**: User question is embedded and top-3 similar chunks are retrieved
5. **Generation**: Retrieved chunks + question sent to LLM for answer generation

## Customization

### Change Chunk Size
Edit `rag_pipeline.py`, line ~56:
```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,      # ← Change this
    chunk_overlap=100,
)
```

### Change Retrieval Count
Edit `rag_pipeline.py`, line ~77:
```python
retriever = self.vectorstore.as_retriever(
    search_kwargs={"k": 3}  # ← Change this
)
```

### Use Different Model
Edit `rag_pipeline.py`, line ~24:
```python
model="meta/llama-3.1-8b-instruct"  # ← Change model
```

## Troubleshooting

### Module not found (e.g., ModuleNotFoundError: No module named 'dotenv')
**Solution**: Make sure virtual environment is activated
```bash
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux
pip install -r requirements.txt
```

### "API Key not found"
**Solution**: Check `.env` file exists and has `NVIDIA_API_KEY` set

### "resume.pdf not found"
**Solution**: Place your resume file in the same directory as the scripts

### API server won't start
**Solution**: Check port 8000 is not in use
```bash
# Use different port
python -m uvicorn api:app --port 8001
```

### Torch/transformer issues on Windows
**Solution**: Install CUDA-compatible versions (optional, CPU works too but slower)
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Security Notes

- ✅ API key stored in `.env` (not in code)
- ✅ Embeddings are local (no data sent to cloud)
- ✅ Vector database is persistent locally
- ⚠️ Answers still use NVIDIA API (retrieval is local)
- 🔒 API has no authentication - run locally or add security

## Rebuilding the Database

If you update your resume:
```bash
python rebuild_db.py resume.pdf
```

Or via API:
```bash
curl -X POST "http://localhost:8000/reload"
```

