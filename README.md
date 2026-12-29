# PrivacyLex AI Agent - Data Privacy RAG with LangChain and LangGraph

A beginner-friendly learning project that demonstrates how to build a **Retrieval-Augmented Generation (RAG) agent** using **LangChain, LangGraph, FAISS, Hugging Face embeddings, and OpenAI**.

The agent answers questions using a collection of data privacy law documents, evaluates both **search quality** and **answer quality**, and can retry a step when its evaluation does not meet the configured thresholds.


## What You'll Learn

- How Retrieval-Augmented Generation (RAG) works
- How to load and split PDF documents into chunks
- How embeddings and FAISS enable semantic search
- How LangGraph organizes retrieval, generation, evaluation, and retries
- How to build a source-constrained prompt with LangChain
- How to evaluate retrieved documents with relevance labels or an LLM judge
- How to evaluate generated answers for grounding and unsupported claims
- How to use a labeled test set with expected answers and source pages
- How to create a Streamlit chat interface for a RAG application

## How It Works

```text
User asks a privacy-law question
             |
             v
[Retrieve relevant PDF passages from FAISS]
             |
             v
[Search Evaluator]
     |               |
     | below target  | approved evidence
     v               v
[Retry retrieval]  [Generate answer from sources]
 (if allowed)                  |
                               v
                      [Answer Evaluator]
                          |         |
                   below target     | acceptable
                          v         v
                   [Retry answer] [Final answer]
                    (if allowed)    + source pages
                                    + evaluation scores

If no supporting passage is approved, the agent abstains.
```

The configured workflow allows **one search retry** and **one answer retry**. The retry branches are bounded rather than open-ended.

## What This Project Does

A user can ask questions such as:

- What is the purpose of India's Digital Personal Data Protection Act, 2023?
- How does the DPDP Act define a child?
- What is a Data Fiduciary?
- What is data protection by design and by default under GDPR guidance?
- What do EDPB guidelines discuss about personal data breach notification?

The agent then:

1. Retrieves relevant passages from indexed PDFs.
2. Checks whether the retrieved evidence is relevant.
3. Generates an answer using the approved context only.
4. Includes source references such as `[S1]`.
5. Evaluates the answer's support, completeness, and relevance.
6. Returns evaluation details and retry information.
7. Uses an abstention response if it has no approved supporting information.

## LangChain and LangGraph Concepts Covered

| Concept | Where It Appears |
|---|---|
| Document loading | `app/ingest.py` using `pypdf` |
| Text splitting | `app/chunking_strategies.py` |
| Embeddings | `HuggingFaceEmbeddings` |
| Vector database | `FAISS` |
| Prompt templates | `ChatPromptTemplate` in `app/agent.py` |
| LLM | `ChatOpenAI` |
| Graph state | `GraphState` in `app/graph.py` |
| Workflow and conditional routing | `StateGraph` in `app/agent.py` |
| Search evaluator | `app/search_evaluation.py` |
| Answer evaluator | `app/answer_evaluation.py` |
| LLM-as-a-judge | `app/judge.py` |
| Deterministic metrics | `app/evaluation.py` |
| Benchmark matching | `app/benchmarks.py` |

## Project Files

```text
RAG_Evaluation/
├── app/
│   ├── agent.py                 # Main LangGraph RAG workflow
│   ├── answer_evaluation.py     # Answer evaluation and retry logic
│   ├── benchmarks.py           # Evaluation dataset helpers
│   ├── chunking_strategies.py  # Available text-splitting methods
│   ├── evaluation.py           # Metric calculations
│   ├── graph.py                # Shared LangGraph state
│   ├── ingest.py               # PDF ingestion and FAISS indexing
│   ├── judge.py                # LLM evaluation prompts
│   ├── main.py                 # Command-line interface
│   └── search_evaluation.py     # Search evaluation and retry logic
├── data/
│   ├── pdfs/                   # Source PDFs (subject to redistribution rights)
│   └── evaluation_questions.json
├── tests/
│   ├── test_agent_graph.py
│   └── test_evaluation.py
├── config.yaml                 # Models, retrieval, and evaluation settings
├── requirements.txt            # Python dependencies
├── run_evaluation.py           # Benchmark runner
├── streamlit_app.py            # Web interface
├── .env.example                # Environment variable template
├── .gitignore
├── LICENSE
└── README.md
```

The repository may also contain additional scripts for comparing chunking strategies, inspecting FAISS, deployment, and assignment notes.

## Knowledge Base

The intended knowledge base contains:

- **Digital Personal Data Protection Act, 2023 (India)**
- **General Data Protection Regulation (GDPR)**
- **European Data Protection Board (EDPB) guidelines**

Documents are read from `data/pdfs/`. The agent can answer only from the content that has actually been ingested into its local index.

## Prerequisites

- Python and pip
- An OpenAI API key
- Internet access for OpenAI calls and initial embedding-model download
- Text-extractable privacy-law PDFs
- Basic familiarity with Python and virtual environments

## Setup

### 1. Open the Project Folder

Open `RAG_Evaluation` in VS Code. Run the following commands in its **PowerShell terminal**.

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure Your OpenAI API Key

```powershell
Copy-Item .env.example .env
```

Open `.env` and set your own `OPENAI_API_KEY`. **Never commit your real `.env` file or API key to GitHub.**

### 5. Add Documents and Build the FAISS Index

Place text-extractable PDF files in `data/pdfs/` and run:

```powershell
python app/ingest.py recursive
```

Rebuild the index after changing the documents, embedding model, or chunking strategy.

## Run the Project

### Option 1: Streamlit Web Interface

```powershell
streamlit run streamlit_app.py
```

The interface provides a chat box, source pages, evaluation scores, a benchmark-question selector, and retry details.

### Option 2: Command-Line Interface

```powershell
python -m app.main
```

Type a privacy-law question. Enter `exit` or `quit` to close the chat.

### Option 3: Run the Evaluation Dataset

```powershell
python run_evaluation.py
```

### Run Unit Tests

```powershell
python -m unittest discover -s tests -v
```

These commands reflect the shared source files and folder layout. Full end-to-end execution has not been independently verified against the complete repository.

## Example

### Input

```text
How does the DPDP Act define a child?
```

### Expected Reference Answer

```text
Section 2 of the Digital Personal Data Protection Act, 2023
defines a child as an individual who has not completed
18 years of age.
```

This is an **example reference answer from the evaluation dataset**, not a captured model response. The actual response and evaluation scores depend on the indexed PDFs and the model's output.

## RAG Workflow

### Step 1: Document Ingestion

`app/ingest.py` reads PDF pages, extracts text, and records source and page metadata.

### Step 2: Chunking

`app/chunking_strategies.py` supports seven strategies:

1. Token-based
2. Semantic
3. Agentic (LLM-assisted)
4. Recursive
5. Fixed-size
6. Sliding-window
7. Page-based

The command-line ingestion default is `semantic`. The Streamlit app uses `recursive` if it needs to create a missing index. The general configuration sets a chunk size of **1000** and overlap of **200** characters, though individual strategies may use different values.

### Step 3: Embeddings and Vector Storage

The project uses **`BAAI/bge-base-en-v1.5`**, a 768-dimensional embedding model, with **FAISS**.

The earlier `all-MiniLM-L6-v2` model was considered during development. BGE's larger vector size is a technical difference, **not proof of better accuracy**. Retrieval improvements should be measured with the same benchmark.

### Step 4: Search Evaluation

`SearchEvaluator` checks retrieved source pages in two ways:

- **Benchmark mode:** Match retrieved source/page IDs against labeled relevant documents.
- **Live mode:** Ask an LLM judge to grade retrieved passages from 0 to 3.

A grade of **2 or higher** counts as relevant. The metric helpers support Precision@k, Recall@k, Reciprocal Rank, Average Precision@k, NDCG@k, and F1 when the required labels are available.

### Step 5: Answer Generation

`RAGAgent` uses `ChatPromptTemplate` and `ChatOpenAI` to generate an answer from approved passages. The prompt instructs the model not to add unsupported information and to cite supporting source IDs.

### Step 6: Answer Evaluation

`AnswerEvaluator` uses an LLM judge to inspect:

- **Grounding:** Whether sources support the answer
- **TP:** Supported factual claims
- **FP:** Unsupported or hallucinated claims
- **FN:** Important source facts omitted from the answer
- **Relevancy:** Whether the answer addresses the question

With a trusted reference answer, it also calculates ROUGE-1, ROUGE-2, ROUGE-L, fuzzy similarity, and semantic similarity.

### Step 7: Conditional Routing

LangGraph routes the workflow based on evaluation outcomes. A search can be retried; an answer can be regenerated with stricter instructions; or the system can abstain when no supporting context is approved.

## Evaluation Test Set

`data/evaluation_questions.json` contains **13 questions**:

| Type | Count |
|---|---:|
| Answerable | 8 |
| Unanswerable | 5 |
| **Total** | **13** |

Each test record includes a question ID, question, reference answer, answerability label, and relevant document references.

**Important validation step:** The shared `ingest.py` starts PDF page numbering at **1**, but the shared evaluation questions include page numbers starting at **0**. These must use the same convention before benchmark scores can be trusted. Rebuild the FAISS index after correcting ingestion metadata.

## Code Walkthrough

| Step | What Happens |
|---|---|
| 1 | Read settings from `config.yaml` |
| 2 | Load PDFs and create chunks |
| 3 | Generate embeddings and save a FAISS index |
| 4 | Retrieve ranked candidate passages |
| 5 | Evaluate search relevance |
| 6 | Retry retrieval if needed and allowed |
| 7 | Generate an answer from approved sources |
| 8 | Evaluate grounding and answer claims |
| 9 | Retry answer generation if needed and allowed |
| 10 | Display the answer, citations, and scores |

## Tech Stack

- Python
- LangChain
- LangGraph
- OpenAI `gpt-4.1-mini` for generation and judging
- Hugging Face `BAAI/bge-base-en-v1.5` embeddings
- FAISS vector database
- Streamlit
- pypdf
- PyYAML
- python-dotenv

## Configuration Highlights

| Setting | Value |
|---|---|
| Embedding dimensions | 768 |
| Retrieval top-k | 3 |
| Candidate multiplier | 3 |
| LLM temperature | 0.0 |
| Judge source text limit | 1600 characters |
| Search retries | 1 maximum |
| Answer retries | 1 maximum |
| Evaluation | Enabled |

Evaluation uses teaching thresholds including Precision@k, Reciprocal Rank, and NDCG@k of at least **0.8**, grounding of at least **80%**, supported claims of at least **90%**, hallucinated claims of at most **10%**, and relevancy of **1**. These thresholds are educational settings, not validated production standards.

## Important Notes

- The system is for **learning and experimentation**, not professional legal advice.
- The benchmark is small and should be expanded and manually reviewed.
- LLM-as-a-judge scores are estimates and may be incorrect.
- ROUGE and fuzzy similarity measure text overlap, not legal correctness.
- Scanned PDFs may require OCR before ingestion.
- Evaluation adds OpenAI API calls and possible costs.
- Only load FAISS indexes from trusted sources.
- Review PDF redistribution rights and third-party code attribution before publishing.
- Keep `.env`, `.venv/`, and generated `vectorstore/` files out of public commits; check Git history for secrets as well.

## Key Takeaways

- RAG combines document retrieval with source-grounded answer generation.
- Retrieval quality and answer quality need separate checks.
- LangGraph can model evaluation-driven retries and abstention.
- Labeled test questions make changes easier to compare.
- TP, FP, and FN labels help explain answer-quality measurements.
- A high automated score is not a guarantee of correctness.

## Attribution and License

**Implementation and adaptation:** Ashok Jadhav.

Developed as a learning assignment using teaching material and example code. Preserve any required attribution to the original material and comply with the existing repository `LICENSE` before publication.
