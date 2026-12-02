# ReportAnchor

**A local AI agent for evidence-based report review and decision support**

**English** | [한국어](README/readme/README-korean.md)

[Introduction](#introduction) · [Key Features](#key-features) · [How to install](#how-to-install) · [Usage Examples](#usage-examples)

> Find the evidence a review needs, inspect it in the original report, and distinguish supported findings from unresolved conditions.

**Development status:** The current JM working tree supports PDF text extraction, chunking, BM25 retrieval, fixed-length source-context expansion, a local source-inspection UI, and N-04 answer drafts with source citations. Generation supports local Ollama or optional Ollama Cloud; cloud mode sends the question and selected evidence to the cloud. T-01 Document QA now connects N-01/N-02/N-04/N-03 in LangGraph, with one correction/recheck pass for contradicted claims and structured verified/unconfirmed results. The current baseline uses BM25. The local web workspace now runs T-01 and supports PDF uploads, document selection, renaming, and reversible removal. The main-agent harness remains separate work. See the [T-01 guide](docs/t01-document-qa.md). Implemented features and MVP designs are distinguished below.

See the [current JM contracts and migration notes](docs/js-contract-migration.md) for the 2026-11-05 schema and API changes.

This integration branch also contains the NW PDF extraction pipeline (PyMuPDF, Docling, optional OCR/VLM). See the [VLM integration guide](docs/vlm-integration.md) for how extracted tables and figures reach retrieval, verification, and the web library.

## Introduction

ReportAnchor is a local document-review agent for **planning, research, and project-review staff in companies and public institutions**. It targets work involving business plans, technology reports, and R&D results, where reviewers need evidence for a specific question, an explicit review criterion, or a comparison.

### Why we started

Reviewing a report involves more than summarizing it. Reviewers move between passages, tables, charts, and footnotes to establish the **subject, year, unit, and measurement conditions** behind each value. Copying information across documents can separate a number from those conditions and lead to an invalid comparison. Sharing a finding also requires explaining which page or table supports it.

Internal plans and unpublished research may additionally be subject to restrictions on external transfer. Adopting a document AI system therefore requires control over where source files, extracted content, questions, indexes, and logs are processed.

ReportAnchor began as an attempt to connect **repeated evidence search, source rechecking, explicit review conditions, and local processing** in one workflow. It aims to run document processing, retrieval, and model inference locally, returning findings alongside the evidence and unresolved conditions. The user retains the final decision. Local execution alone does not establish enterprise security assurance.

### Who it is for

- **Reviewers** who need to locate evidence across reports and inspect criteria-based findings or comparisons against the source.
- **Document AI developers** building local review pipelines with replaceable parsers, VLMs, retrievers, and verification nodes while preserving source references and execution records.

## Key Features

### Available in the current implementation

- **PDF text extraction and chunking:** Extract native text, blocks, page numbers, and coordinates with PyMuPDF, then construct searchable chunks. OCR, table-structure interpretation, and HWP support are not completed in this extraction demo.
- **Korean BM25 retrieval:** Apply the same Kiwi tokenization policy to documents and queries, returning ranked chunks and retrieval scores.
- **Traceable source context:** Reconstruct chunks from original blocks, expand nearby text within the same page, and keep one evidence item per chunk while preserving document versions, block IDs, character spans, and PDF locations. Overlapping contexts remain separate. N-02 returns a typed `EvidenceBundle` with scope, integrity, and text-budget checks.
- **Grounded answer drafts (N-04):** Generate sentence-level claims with chunk references and unanswered items. Validate JSON structure and reference IDs; support a targeted correction call that preserves claim IDs. N-03 verification and the bounded T-01 correction loop are implemented; model accuracy evaluation remains pending.
- **Document QA workflow (T-01):** Return supported claims with document versions and source locations, separate unresolved items, and correct/recheck contradicted claims at most once. Available through Python and CLI. The local web workspace can run the complete T-01 flow.
- **Criteria Review (T-02):** Structure explicit user criteria with N-05, evaluate conditions with N-06, reuse retrieval/source lookup/N-03, and return grounded met/not_met/undetermined findings. Flat AND/OR and independent partially unsupported criteria are supported through Python/CLI. The existing web QA mode remains T-01. See the [T-02 guide](docs/t02-criteria-review.md).
- **Local source-inspection UI:** View document settings, ranked results, and the source PDF side by side. Inspect referenced block regions, extracted text, and the N-01 response JSON, or download the result.

![ReportAnchor retrieval results beside the source PDF](docs/images/rag-demo-source-context.png)

*This screenshot shows the N-01/N-02 inspection view. The updated UI also offers optional N-04 draft generation and clickable citations. Green PDF highlights indicate full referenced source blocks, not exact quote characters.*

### MVP under development

The latest JS design follows **request intake and routing → one task-specific fixed workflow → result delivery**. Each valid request selects one of three tasks.

| Task | Intended request | Target output |
| --- | --- | --- |
| **T-01 · Document QA** | Find an answer to a specific document question | Answer, claim-level evidence, unresolved information |
| **T-02 · Criteria Review** | Check explicit user-provided review criteria | Criterion-level findings, evidence, and reasons |
| **T-03 · Comparative Analysis** | Compare documents, periods, or indicators | Comparability checks, quantitative or qualitative differences, sources, and limitations |

Planned components include **hybrid parser/VLM document processing**, **Dense + BM25 + RRF with optional reranking**, **claim, numerical, and citation checks**, and **harness-managed execution status, budgets, and artifacts**. N-02 fixed-length context expansion is implemented in the current text demo; expansion based on table, header, and footnote relationships remains a later improvement.

The agent follows predefined steps and branches. T-01 performs no retrieval retries and permits at most one targeted correction/recheck pass. A failed search must not be treated as proof that the document lacks the information, and insufficient evidence must be distinguished from execution failure. Standalone Claim Verification (T-04) and Document Summary (T-05) remain future candidates outside the three-task MVP.

Design references: [JS Query Agent MVP](https://github.com/Jungminii-1114/ReportAnchor/blob/9a54b0e687b9bcd993941492151e02bae3b9d656/docs/query-agent-mvp.md) and [document pipeline](https://github.com/Jungminii-1114/ReportAnchor/blob/9a54b0e687b9bcd993941492151e02bae3b9d656/docs/document-pipeline.md). Current code contracts and remaining nodes are documented in the [RAG development guide](rag/retrieval/README.md).

## How to install

### 1. Prepare the code and environment

These instructions use a checkout containing `scripts/run_rag_demo.py`, the `rag/` package, and the `vlm/` pipeline.

```bash
git clone https://github.com/Jungminii-1114/ReportAnchor.git ReportAnchor
cd ReportAnchor
```

To extract tables and figures with Docling, OCR, or a VLM, create the separate environment described in the [VLM integration guide](docs/vlm-integration.md).

Use **Python 3.13.9 or later**. The following installs the demo dependencies explicitly rather than installing the repository as a Python package.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pymupdf==1.28.2 -r requirements-rag.txt
```

The activation command above is for macOS/Linux. On Windows, use `.venv\Scripts\Activate.ps1`. Reuse an existing environment if it already contains the required packages. Currently, `pyproject.toml` only declares PyMuPDF; the RAG demo also needs Kiwi and BM25.

This dependency set was checked in a fresh Python 3.13.9 environment on macOS Apple Silicon, covering PDF extraction, chunking, retrieval, source reconstruction, and PDF rendering.

### 2. Prepare document data

Source PDFs and processed data are excluded from the repository. This example uses a public [KISTEP document](https://www.kistep.re.kr/boardDownload.es?bid=0017&list_no=16371&seq=2), saved as `data/raw/kistep_2025_plan.pdf`. The project is not limited to this document or to budget review.

```bash
mkdir -p data/raw
# Save the PDF at the path above before running extraction.
python 01_extract_pdf.py --pdf data/raw/kistep_2025_plan.pdf

python 02_build_chunks.py \
  --input-dir data/processed/pymupdf_demo/kistep_2025_plan_0530d100e085 \
  --out data/processed/rag/demo
```

The extraction folder includes a prefix of the source-file hash. For another document or a revised download, replace the example path with the extraction command's `output_dir`. Skip this step if you already have the extracted data and chunks.

### 3. Start the local web demo

```bash
python scripts/run_rag_demo.py \
  --chunks data/processed/rag/demo/chunks.jsonl \
  --blocks data/processed/pymupdf_demo/kistep_2025_plan_0530d100e085/blocks.jsonl \
  --pdf data/raw/kistep_2025_plan.pdf
```

After the ready message, open <http://127.0.0.1:8765>. Stop the server with `Ctrl+C`. See the [demo guide](docs/rag-demo-ui.md) for other data paths, a separate PyMuPDF environment, or a different port. Search-only mode requires neither an LLM API key nor an Ollama model. To enable answer drafts, add `--provider local --model "YOUR_LOCAL_MODEL"`, or set `OLLAMA_API_KEY` in the server shell and add `--provider cloud --model "gemma4:31b"`. Generation runs only after clicking its button. See the [N-04 guide](docs/n04-draft-answer.md).

## Usage Examples

### Inspect retrieval results against the source

1. Confirm the connected document and select three results in the left panel.
2. Search for `조달재원 출연금`.
3. Select a result card, then inspect the right panel's **PDF 원문** (source PDF), **추출 텍스트** (extracted text), and **상세 정보** (details) tabs.
4. Check the physical PDF page, block spans, and document version. Use **JSON 저장** to download the result when needed.

The current sample document produces these results.

| Rank | Physical PDF page | BM25 score | Referenced source spans |
| --- | --- | --- | --- |
| 1 | 109 | Approximately 9.944 | 21 |
| 2 | 110 | Approximately 9.290 | 31 |
| 3 | 105 | Approximately 9.043 | 28 |

For example, compare the contribution-funding row on PDF page 109: **2024: 2,607 / 2025: 2,638 / change: 31 million KRW**. Physical PDF pages may differ from printed page labels. BM25 scores rank relevance; they are not accuracy estimates or probabilities.

**Reconstruction match** means that the stored block spans reproduce the chunk text. It does not establish PDF extraction accuracy, correct table structure, or factual answer generation. Standalone N-03 verification is implemented; actual model judgment accuracy has not been evaluated, and the updated web workspace runs N-03 through T-01.

The November 2, 2026 record of 26 web/API checks and 12 existing BM25/contract tests is described in the [demo check record](docs/reports/rag-demo-ui-checks.json) and [source-inspection guide](docs/rag-demo-ui.md). These are functional checks, not retrieval-accuracy evaluations.

For the completed N-02 context contract, CLI options, and node order, see the [source-context guide](docs/n02-source-context.md). The [N-02 validation record](docs/reports/n02-validation.json) covers the new implementation separately from the original demo checks.

### Generate an evidence-based draft

Start the server with model options, search for `2025년 경상운영비는 얼마인가?`, and click **근거로 답변 생성**. Each citation opens its source text and highlights the quoted passage. The UI labels the result as a draft pending N-03 semantic verification. JSON download includes the N-01, N-02, and N-04 results.

See the [N-04 implementation and execution guide](docs/n04-draft-answer.md) for contracts, local/cloud modes, error handling, and validation limits.

### Run T-01 Document QA

The [T-01 guide](docs/t01-document-qa.md) provides the complete CLI, explicit document/version scope, Python harness interface, result fields, and execution limits. Run this workflow through the CLI or the updated web workspace QA/verification mode. Model judgment quality is not established by the mocked integration tests.

### Local document library and verified QA

Run `python scripts/run_rag_demo.py`, add PDFs in the left sidebar, select the documents to search, and set an Ollama model to use QA with verification. The [web workspace guide](docs/web-workspace.md) describes persistence, upload limits, model setup, and reversible removal. Search-only mode needs no model.
