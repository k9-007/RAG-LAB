# Medical Assistant: RAG-based Q&A over Medical Manuals

A Retrieval-Augmented Generation (RAG) system that answers clinical questions using a trusted medical reference (the Merck/medical diagnosis manual, 4,000+ pages). The project compares a plain LLM, prompt-engineered prompting, and a full RAG pipeline, and evaluates answer quality with an LLM-as-a-judge.

Built with `Mistral-7B-Instruct` (GGUF, via `llama-cpp-python`), `LangChain`, `ChromaDB`, and `sentence-transformers`.

> Educational/portfolio project. **Not** a medical device and not for real clinical decision-making.

---

## Why this project

Healthcare professionals face information overload: relevant, trustworthy answers are buried across thousands of pages of references. A plain LLM can sound confident but hallucinate. This project shows how grounding an LLM in an authoritative manual (RAG) produces specific, verifiable, citation-ready answers, and how to measure that improvement.

---

## What it does

The notebook walks through five stages, answering the same five clinical questions at each stage so the improvement is visible:

1. **Plain LLM Q&A** - baseline answers from the model's parametric memory only.
2. **Prompt Engineering** - 5 persona/parameter combinations (temperature, top_p, top_k, max_tokens) to steer structure and tone.
3. **RAG Data Preparation** - load PDF, chunk (`RecursiveCharacterTextSplitter`, 512 tokens / 20 overlap), embed (`thenlper/gte-large`), index in Chroma, build a similarity retriever.
4. **RAG Q&A** - grounded answers, plus a retriever/LLM fine-tuning sweep (5 combinations of `k` and decoding params).
5. **Output Evaluation** - LLM-as-a-judge scoring each answer for **groundedness** and **relevance** (1-5 + justification).

The five clinical questions cover sepsis management, appendicitis, alopecia areata, traumatic brain injury, and a leg fracture.

---

## Architecture

```mermaid
flowchart LR
    PDF["Medical Manual PDF"] --> Split["Chunking (512 tok / 20 overlap)"]
    Split --> Embed["Embeddings (gte-large)"]
    Embed --> Vec["Chroma Vector DB"]
    Q["User Question"] --> Ret["Retriever (top-k)"]
    Vec --> Ret
    Ret --> Ctx["Retrieved Context"]
    Ctx --> Prompt["Grounded Prompt"]
    Q --> Prompt
    Prompt --> LLM["Mistral-7B-Instruct"]
    LLM --> Ans["Answer"]
    Ans --> Judge["LLM-as-a-Judge (groundedness + relevance)"]
```

---

## Results (highlights)

- **Plain LLM:** fluent but ungrounded and non-citable - a hallucination risk for clinical content.
- **Prompt engineering:** much better structure/readability; low temperature gives consistent, conservative answers.
- **RAG:** answers become specific and verifiable, drawn directly from the manual (e.g., named drug regimens for alopecia, immobilization/elevation/warmth steps for fractures), and the system declines when the manual lacks the topic.
- **Evaluation:** the LLM-as-a-judge rates grounded RAG answers highly on groundedness and relevance.

Full outputs and commentary are visible inside the executed notebook: [`notebooks/medical_assistant_rag.ipynb`](notebooks/medical_assistant_rag.ipynb).

---

## Repository structure

```
.
├── notebooks/
│   └── medical_assistant_rag.ipynb   # main, fully-executed notebook
├── data/
│   └── README.md                     # how to obtain the source PDF (not committed)
├── assets/                           # images/diagrams (optional)
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

---

## Getting started

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add the data

The source manual is not redistributed in this repo (size + licensing). Place your PDF at:

```
data/medical_diagnosis_manual.pdf
```

See [`data/README.md`](data/README.md) for details.

### 3. Run

```bash
jupyter notebook notebooks/medical_assistant_rag.ipynb
```

Run the cells top to bottom. The first run downloads the Mistral-7B GGUF model (~4.4 GB, cached afterwards) and the `gte-large` embedding model.

> **Google Colab:** the notebook also runs on a T4 GPU. The Colab-specific install lines (Drive mount, GPU `llama-cpp-python` build, runtime auto-restart) are kept as comments inside the notebook.

---

## Tech stack

| Component | Choice |
|-----------|--------|
| LLM | Mistral-7B-Instruct v0.2 (GGUF, Q4_K_M) via `llama-cpp-python` |
| Orchestration | LangChain |
| Embeddings | `thenlper/gte-large` (sentence-transformers) |
| Vector store | ChromaDB |
| PDF parsing | PyMuPDF |
| Evaluation | LLM-as-a-judge (groundedness + relevance) |

---

## Key learnings

- Prompting improves *form*; only retrieval grounding improves *trust*.
- Retrieval quality (chunk size, overlap, `k`) drives final answer quality more than decoding parameters.
- Automated LLM-as-a-judge evaluation is a fast quality signal, but self-evaluation is biased and should be paired with human review.

---

## Disclaimer

This is a technical demonstration of RAG and evaluation techniques. It is **not** medical advice, **not** a certified medical device, and must not be used for actual diagnosis or treatment decisions. Always consult qualified healthcare professionals.

---

## License

Released under the [MIT License](LICENSE). The source medical manual is the property of its respective copyright holders and is not included in this repository.
