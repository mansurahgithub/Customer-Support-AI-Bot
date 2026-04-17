# SupportAI — AI-Assisted Customer Support Response Generator

A full-stack project built for the assignment using **BM25 retrieval + Sarvam AI LLM** to generate policy-based customer support responses.

---

## Project Structure

```
support-generator/
├── backend/
│   ├── main.py              # FastAPI app — routes & orchestration
│   ├── retrieval.py         # BM25 retrieval (pure Python, no vector DB)
│   ├── llm.py               # Sarvam AI API integration + prompt engineering
│   ├── test_retrieval.py    # BM25 unit tests (run before demo)
│   ├── requirements.txt
│   └── .env.example
├── frontend-react/
│   ├── src/
│   │   ├── App.js           # Main React UI component
│   │   ├── App.css          # Full styling
│   │   └── index.js
│   ├── public/index.html
│   ├── package.json
│   └── .env.example
├── dataset/
│   └── Complaint Dataset.csv # Source complaint dataset used by backend retrieval
└── logs/
    └── app.log              # Auto-generated at runtime
```

---

## System Workflow

```
Customer Complaint (React UI)
        ↓
FastAPI Backend (/generate)
        ↓
Preprocess & Tokenize Query
        ↓
BM25 Retrieval → Top 3 Policy Docs
        ↓
Score Check → Fallback if score < 0.5
        ↓
Prompt Engineering (Strict / Friendly / Fallback)
        ↓
Sarvam AI API Call (with temperature + max_tokens)
        ↓
Response + Retrieved Docs → React UI
```

---

## Dataset

The dataset (`dataset/Complaint Dataset.csv`) contains **80 customer complaints** across 7 categories:

| Category  | Issues |
|-----------|--------|
| Returns   | 15     |
| Delivery  | 11     |
| Payments  | 11     |
| Account   | 11     |
| Technical | 11     |
| Offers    | 11     |
| Orders    | 10     |

Each row has: `Trouble`, `Category`, `Solution`, `Alternate Solution`, `Company Response`.

At runtime, backend code groups CSV rows by category into 7 policy documents (one per category), each containing known issues, solutions, and sample responses.

---

## Prompt Engineering (3 Scenarios)

### Scenario A — Strict Policy Mode
- **Temperature:** 0.2
- **Max Tokens:** 150
- **Behaviour:** Deterministic, policy-only, no assumptions

```
You are a professional customer support assistant.
Use ONLY the provided policy context.
Do not add extra assumptions.
Context: {docs}
Customer Issue: {query}
Give a clear and concise response.
```

### Scenario B — Friendly Tone Mode
- **Temperature:** 0.7
- **Max Tokens:** 200
- **Behaviour:** Empathetic, warm, still policy-grounded

```
You are a polite and empathetic support agent.
Use the policy context but respond in a friendly tone.
Context: {docs}
Customer Issue: {query}
```

### Scenario C — Fallback Mode
- Triggered when **top BM25 score < 0.5**
- **No LLM call made** — returns a hardcoded escalation response
- Response: `"We understand your concern. This issue requires specialized attention. Please escalate this to our senior support team who will assist you within 24 hours."`

---

## BM25 Retrieval — Implementation Details

Pure Python BM25 implementation in `retrieval.py` (no `rank_bm25` library dependency needed):

- **k1 = 1.5**, **b = 0.75** (standard BM25 parameters)
- Custom tokenizer: lowercase → strip punctuation → split
- IDF formula: `log((N - df + 0.5) / (df + 0.5) + 1)`
- Returns top-k documents with scores
- Fallback threshold: score < 0.5

**Test Results (6/6 Pass):**
```
✓ PASS | "My product arrived late and damaged. Can I get a refund?"
        → Returns (12.39), Delivery (9.23)

✓ PASS | "I was charged twice for the same order."
        → Payments (3.92)

✓ PASS | "The app keeps crashing and I cannot complete checkout."
        → Technical (9.42)

✓ PASS | "My coupon code is not working."
        → Offers (7.16)

✓ PASS | "Cannot log into my account."
        → Account (1.93)

✓ PASS | "My order is stuck in processing."
        → Orders (7.11)
```

---

## Setup & Running

### Prerequisites
- Python 3.9+
- Node.js 18+

### 1. Backend Setup

```bash
cd backend

# Copy and fill in your Sarvam API key
cp .env.example .env

# Install dependencies
pip install -r requirements.txt

# Run BM25 tests
python test_retrieval.py

# Start the FastAPI server
uvicorn main:app --reload --port 8000
```

Backend runs at: `http://localhost:8000`
API docs at: `http://localhost:8000/docs`

### 2. Frontend Setup

```bash
cd frontend

# Copy env
cp .env.example .env

# Install and start
npm install
npm run dev
```

Frontend runs at: `http://localhost:3000`

### 3. Get Sarvam API Key
1. Sign up at [dashboard.sarvam.ai](https://dashboard.sarvam.ai)
2. Create an API key
3. Add it to `backend/.env`:
   ```
   SARVAM_API_KEY=your_key_here
   ```

---

## API Endpoints

| Method | Endpoint    | Description                        |
|--------|-------------|------------------------------------|
| GET    | `/health`   | Check backend status + loaded docs |
| GET    | `/policies` | List all policy documents          |
| POST   | `/generate` | Generate a response for a complaint |

### POST `/generate` — Request Body
```json
{
  "complaint": "My product arrived late and damaged. Can I get a refund?",
  "mode": "strict",
  "top_k": 3
}
```

### POST `/generate` — Response
```json
{
  "response": "We apologize for the inconvenience...",
  "mode": "strict",
  "retrieved_docs": [...],
  "bm25_scores": [12.38, 9.23, 4.1],
  "fallback": false,
  "prompt_used": "You are a professional...",
  "parameters": {
    "temperature": 0.2,
    "max_tokens": 150,
    "mode": "strict",
    "model": "sarvam-2b-v0.5"
  }
}
```

---

## Parameter Experimentation

| Scenario      | Temperature | Max Tokens | Behaviour                    |
|---------------|-------------|------------|------------------------------|
| Strict Policy | 0.1 – 0.3   | 150        | Deterministic, policy-exact  |
| Balanced      | 0.5         | 175        | Neutral tone                 |
| Friendly      | 0.7 – 0.9   | 200        | Natural, empathetic language |
| Fallback      | 0.0         | —          | No LLM, escalate immediately |

---

## Logging

All queries are logged to `logs/app.log`:
```
2024-01-15 10:23:45 | INFO | Query: 'Product damaged' | Mode: strict
2024-01-15 10:23:45 | INFO | Retrieved 3 docs | Top BM25 score: 12.3852
2024-01-15 10:23:45 | INFO | Mode: strict | Fallback: False | Temp: 0.2
2024-01-15 10:23:45 | INFO | Response generated successfully
```

---

## Constraints Met

- ✅ No embeddings / vector databases
- ✅ No external APIs except Sarvam AI
- ✅ Dataset is local (JSON file)
- ✅ Handles "no answer found" (fallback mode)
- ✅ BM25 implemented from scratch
- ✅ 3 distinct prompt scenarios
- ✅ Configurable temperature + max_tokens
- ✅ React UI with mode selector
- ✅ Query + doc + prompt logging
