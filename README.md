# 📑 DocuCite AI — Multi-Document RAG Assistant

[![Live Demo](https://shields.io🚀_Live_Demo-Streamlit_Cloud-FF4B4B?style=for-the-badge)](https://streamlit.app)

[![Python](https://shields.io)](https://python.org)
[![Streamlit](https://shields.io)](https://streamlit.io)
[![LangChain](https://shields.io)](https://langchain.com)
[![Gemini](https://shields.io)](https://google.dev)
[![FAISS](https://shields.io)](https://github.com)

**DocuCite AI** is an end-to-end Retrieval-Augmented Generation (RAG) web application built for verifiable, hallucination-free question answering across multiple PDF documents. Every factual claim is strictly grounded in retrieved document chunks and tagged with exact **`[Filename.pdf - Page X]`** inline citations.


---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document Ingestion & Indexing"]
        A["📄 Uploaded PDFs"] --> B["PyPDFLoader<br/>(Extract Text & Page Metadata)"]
        B --> C["RecursiveCharacterTextSplitter<br/>(Chunk Size: 1200 | Overlap: 200)"]
        C --> D["Google Embeddings<br/>(models/text-embedding-004)"]
        D --> E[("FAISS Vector Store<br/>(In-Memory Index)")]
    end

    subgraph Memory ["2. Multi-Turn Conversational Memory"]
        F["🧑 Follow-Up Query"] --> G["History-Aware Query Condenser<br/>(Rewrites Pronouns & Context)"]
    end

    subgraph Retrieval ["3. Hybrid / Diverse Retrieval"]
        G --> H{"Retrieval Strategy"}
        H -->|"MMR (Diverse)"| I["Maximal Marginal Relevance<br/>(Reduces Cross-Page Redundancy)"]
        H -->|"Similarity (Exact)"| J["Cosine Similarity Search<br/>(Top-K Direct Matches)"]
        E <--> I
        E <--> J
    end

    subgraph Generation ["4. Grounded Generation & Audit"]
        I & J --> K["Metadata Injection<br/>[Filename - Page X] + Content"]
        K --> L["Strict System Prompt<br/>(Grounding + Prompt-Injection Guard)"]
        L --> M["🤖 Gemini 2.5 Flash<br/>(Temperature = 0)"]
        M --> N["Cited Response + Expandable Sources"]
        N --> O["📥 Markdown Audit Report (.md)"]
    end
```

---

## ✨ Key Engineering Features

* **Verifiable Inline Citations:** Injects explicit source metadata (`filename` and 1-indexed `page_number`) into every retrieved context block, forcing the LLM to cite exact sources (`[Report.pdf - Page 4]`) and eliminating fabricated page numbers.
* **Multi-Turn Conversational Memory:** Uses a history-aware query condenser chain to rewrite ambiguous follow-ups (e.g., *"Explain point #2 in detail"*) into standalone vector search queries before querying FAISS.
* **Maximal Marginal Relevance (MMR) Search:** Supports both **MMR** (maximizing information diversity across pages) and **Cosine Similarity** retrieval, toggleable in real time via the sidebar.
* **Hallucination & Prompt-Injection Guardrails:** Runs at `temperature=0` with strict negative constraints—refusing to answer using outside knowledge when evidence is missing and treating PDF text strictly as passive data.
* **One-Click Audit Export:** Compiles the entire Q&A session, rewritten search queries, and retrieved source excerpts into a downloadable `.md` audit report.

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Frontend UI** | Streamlit | Interactive chat interface, sidebar controls, and session state management |
| **Orchestration** | LangChain (`langchain-core`, `langchain-community`) | Prompt templating, query rewriting, and chain execution |
| **LLM Engine** | Google Gemini 2.5 Flash | Low-latency, deterministic (`temp=0`) grounded answer synthesis |
| **Embeddings** | Google `text-embedding-004` | Dense semantic vector representations with batch rate-limit handling |
| **Vector Database** | FAISS (`faiss-cpu`) | Fast in-memory similarity and MMR vector search |
| **PDF Parsing** | `pypdf` | Page-level text extraction with metadata preservation |

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com
cd docucite-ai-rag
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure Your Gemini API Key
Create a `.streamlit/secrets.toml` file in the root directory:
```toml
GEMINI_API_KEY = "your-google-gemini-api-key-here"
```
*(Alternatively, enter your API key directly in the app's sidebar UI at runtime.)*

### 4. Run the Application
```bash
streamlit run app.py
```
