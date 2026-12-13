# ReportAnchor

**A local AI agent for evidence-based report review and decision support**

**English** | [한국어](README/readme/README-korean.md)

[Introduction](#introduction) · [Key Features](#key-features) · [How to install](#how-to-install) · [Usage Examples](#usage-examples) · [Documentation](#documentation)

> Find the evidence a review needs, inspect it in the original report, and distinguish supported findings from unresolved conditions.

![ReportAnchor workspace: document library on the left, the source PDF with the cited table row highlighted on page 109 in the center, and the answer with citations and the calculation on the right](docs/images/readme-app-overview.webp)

*Asked for the 2024–2025 difference in operating expenses, ReportAnchor cites both values, code computes 4,566 − 4,532 = 34, and the cited table row is highlighted in the source PDF.*

**Development status:** The default `master` branch combines the RAG engine (`T-01` Document QA, `T-02` Criteria Review, `T-03` Comparative Analysis, `T-04` Claim Verification, `T-05` Document Summary; BM25 + source context + N-03 verification), the `NW` VLM/Docling table extraction pipeline, the local web app (`prototype/` — React 19 + FastAPI + N-10 single-entry router), an optional Zoro-1 decision-support pilot (off by default), and architecture docs (`docs/`, `design/`).

See the [current JM contracts and migration notes](docs/js-contract-migration.md) for schema and API details, and the [VLM integration guide](docs/vlm-integration.md) for how extracted tables and figures reach retrieval, verification, and the web library.

## Introduction

ReportAnchor is a local document-review agent for **planning, research, and project-review staff in companies and public institutions**. It targets work involving business plans, technology reports, and R&D results, where reviewers need evidence for a specific question, an explicit review criterion, or a comparison.

### Why we started

Reviewing a report involves more than summarizing it. Reviewers move between passages, tables, charts, and footnotes to establish the **subject, year, unit, and measurement conditions** behind each value. Copying information across documents can separate a number from those conditions and lead to an invalid comparison. Sharing a finding also requires explaining which page or table supports it.

ReportAnchor is designed so that review takes place within the organization's own environment. In production, document processing, retrieval, and indexing run on the user's PC, while LLM and VLM inference runs on an approved central Ollama server inside the organization's network (extensible to OpenAI-compatible APIs). During development and testing only, public documents may be processed with an external API/cloud model.

ReportAnchor connects **repeated evidence search, source rechecking, explicit review conditions, and local processing** in one workflow. The user retains the final decision. Local execution alone does not establish enterprise security assurance.

### Who it is for

- **Reviewers** who need to locate evidence across reports and inspect criteria-based findings or comparisons against the source.
- **Document AI developers** building local review pipelines with replaceable parsers, VLMs, retrievers, and verification nodes while preserving source references and execution records.

## Key Features

### Available in the current implementation

- **PDF text extraction and chunking:** Extract native text, blocks, page numbers, and coordinates with PyMuPDF, plus optional Docling/OCR/VLM table splitting in `vlm/`.
- **Korean BM25 retrieval:** Apply the same Kiwi tokenization policy to documents and queries, returning ranked chunks and retrieval scores.
- **Traceable source context:** Reconstruct chunks from original blocks, expand nearby text within the same page, and preserve document versions, block IDs, character spans, and PDF locations.
- **Grounded answer drafts (N-04) & verification (N-03):** Generate sentence-level claims with chunk references, verify against original evidence, and correct/recheck contradicted claims at most once.
- **Task workflows:**
  - **T-01 · Document QA:** Answer specific document questions with claim-level evidence and inline source jumps. See [T-01 guide](docs/t01-document-qa.md).
  - **T-02 · Criteria Review:** Check explicit user criteria (`met` / `not_met` / `undetermined`) with grounded evidence. See [T-02 guide](docs/t02-criteria-review.md).
  - **T-03 · Comparative Analysis:** Compare documents, periods, or indicators with verified values and formulas.
  - **T-04 · Claim Verification:** Check a statement the user wrote against the source and report supporting or contradicting evidence, without rewriting the statement.
  - **T-05 · Document Summary:** Summarize each selected PDF's purpose, structure, and key points, with every excerpt linked to its page and source block, and with unread or review-pending pages listed. See [T-05 design](docs/big-nodes/T-05.md).
- **Local Web App (`prototype/`) & Source-Inspection UI:** Single local FastAPI daemon + React 19 M3 web workspace alongside the source PDF reader.
- **Model connection settings:** Choose local Ollama, an allowed intranet server, or (for public documents only) Ollama Cloud in Settings. A Cloud API key entered there is checked against the service, then stored in the operating system's credential vault (macOS Keychain, Windows Credential Manager), never in a file or the database.
- **Zoro-1 decision-support pilot (optional, off by default):** For T-03 budget comparisons against an upper or lower bound, code computes the allowed scenarios and holds the result when evidence or the request is incomplete. A code rule then lists the pieces of information worth requesting next (essential costs, reducible items, the itemized change reason), ordered by the size of the gap and whether the document states a reason, without picking a single one. The pilot first used a local [Zoro-1](https://huggingface.co/trillionlabs/Zoro-1) model for this choice, but it did no better than a simple rule against reference labels, so the model path is kept only for offline evaluation. See the [pilot PRD](docs/zoro-pilot-prd.md) and [implementation notes](docs/zoro-pilot-implementation.md).

<table>
<tr>
<td width="50%"><img src="docs/images/readme-claim-refuted.png" alt="Claim verification: the statement that 2025 operating expenses are 4,466 million KRW is marked as contradicted, with the page 109 source line showing 4,566"></td>
<td width="50%"><img src="docs/images/readme-insufficient-evidence.png" alt="A question about the 2030 KISTEP budget returns 'insufficient evidence' instead of an invented answer"></td>
</tr>
<tr>
<td><em>T-04 claim verification: a changed figure (4,466) is contradicted by the source (4,566).</em></td>
<td><em>No evidence in the document, no answer: the request is held as insufficient evidence.</em></td>
</tr>
</table>

![ReportAnchor relationship map: passages of the selected PDF connected by related, contrast, and influence links, with the passage list on the right](docs/images/readme-relationship-map.webp)

*Relationship map (chunk-graph plugin). It links passages of the selected documents by related, contrast, and influence relations; select a passage to open its source.*


### MVP Architecture

The agent follows **request intake and routing (N-10) → one task-specific fixed workflow (T-01 – T-05) → verified result delivery (N-11)**.

![Request flow: N-10 routes a question to one of T-01 to T-05 or asks back; every task passes N-03 source verification, which shows matching evidence, corrects a contradicted claim once, or withholds the answer](docs/images/readme-routing.webp)

| Task | Intended request | Target output |
| --- | --- | --- |
| **T-01 · Document QA** | Find an answer to a specific document question | Natural answer with clickable `[1]`, `[2]` citations and unresolved notices |
| **T-02 · Criteria Review** | Check explicit user-provided review criteria | Criterion-level checklist (`met`/`not_met`/`undetermined`) with `[1]`, `[2]` citations |
| **T-03 · Comparative Analysis** | Compare documents, periods, or indicators | Grounded comparison summary, collapsible formula, and `[1]`, `[2]` citations |
| **T-04 · Claim Verification** | Check a user-written statement against the source | Per-statement verdict with supporting or contradicting `[1]`, `[2]` citations |
| **T-05 · Document Summary** | Get an overview of a whole document | Per-document purpose, structure, and key points with page-linked excerpts and page coverage |

#### Deployment and model connection

![Pipeline and deployment: PDF extraction, indexing and retrieval (BM25 by default, sqlite-vec optional), review and N-03 verification, and the FastAPI/React web app; answers go through one Ollama /api/chat endpoint that can be a local PC, an allow-listed intranet GPU server, or Ollama Cloud for public documents](docs/images/readme-deployment.webp)

Switching between a local PC, an intranet server, and Ollama Cloud is a settings change, not a code change. Real intranet connections, concurrent users, and access control have not been verified.

Design references: [Query Agent MVP](docs/query-agent-mvp.md) and [document pipeline](docs/document-pipeline.md). Current code contracts and remaining nodes are documented in the [RAG development guide](rag/retrieval/README.md).

## How to install

### Docker Compose

See the [Docker guide (한국어)](docs/docker.md) for startup, Ollama connections, hybrid retrieval, and data backup and restore.

### 1. Prerequisites (One-Time Setup)

You do **not** need to install Python manually — `uv` downloads and manages **Python 3.13 (`>=3.13.9`)** automatically.

| Tool | Required? | Windows (PowerShell) | macOS (Terminal · Homebrew) |
|---|---|---|---|
| **Git** | Required | `winget install --id Git.Git -e` *(or [git-scm.com](https://git-scm.com/downloads))* | `brew install git` *(or Xcode CLT)* |
| **`uv`** (Python 3.13 manager) | Required | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` *(or `winget install astral-sh.uv`)* | `brew install uv` *(or `curl -LsSf https://astral.sh/uv/install.sh \| sh`)* |
| **Node.js LTS** (`20.19+` or `22.12+`) | Required for first UI build | `winget install OpenJS.NodeJS.LTS` *(or [nodejs.org](https://nodejs.org))* | `brew install node` *(or [nodejs.org](https://nodejs.org))* |
| **Ollama** *(or Cloud/Intranet API)* | Optional *(search-only works without it)* | Install [Ollama](https://ollama.com/download) + `ollama pull qwen3:8b`, **or** set `.env` below | `brew install --cask ollama` + `ollama pull qwen3:8b`, **or** set `.env` below |

> After installing these tools, close and reopen your terminal so `git`, `uv`, and `npm` are available on `PATH`.

### 2. Clone the Repository

```powershell
git clone https://github.com/Jungminii-1114/ReportAnchor.git ReportAnchor
cd ReportAnchor
```

### 3. (Optional) Configure `.env` for Cloud / Intranet AI

If you use Ollama Cloud or an intranet Ollama server, copy `.env.example` to `.env` in the repository root and fill in the values (`.env` is gitignored):

```powershell
Copy-Item .env.example .env
# Edit .env and set REPORTANCHOR_ALLOWED_OLLAMA_HOSTS for an intranet server
```

For public-document cloud experiments, set `REPORTANCHOR_ALLOW_CLOUD=1`, then open Settings, enter your Ollama Cloud API key, and select Cloud. The key is verified before it is saved and is kept in the OS credential vault (macOS and Windows). The server uses `OLLAMA_API_KEY` from the environment or `.env` first and uses the saved key when `OLLAMA_API_KEY` is unset. Startup stays local unless a Cloud profile was explicitly saved and Cloud is allowed.

The decision-support pilot stays off unless you set `REPORTANCHOR_BUDGET_PILOT=1` and `REPORTANCHOR_BUDGET_PILOT_PDF_SHAS` (the older `REPORTANCHOR_ZORO_BUDGET_PILOT` and `REPORTANCHOR_ZORO_PUBLIC_PDF_SHAS` names still work); it uses code rules and needs no Zoro-1 server. The `REPORTANCHOR_ZORO_*` variables in `.env.example` (server URL, model ID, revision) are only for the offline evaluation scripts. A local server for Apple Silicon is in [`scripts/zoro_local_server.py`](scripts/zoro_local_server.py); see the [implementation notes](docs/zoro-pilot-implementation.md).

If you use a local Ollama instance (`http://127.0.0.1:11434`) or search-only mode, you can skip this step and select your model inside the web app's Settings dialog.

<img src="docs/images/readme-model-settings.png" alt="AI model settings dialog: choose local Ollama or Ollama Cloud; the current selection is deepseek-v4.1-flash on the cloud" width="640">

### 4. One-Click Install & Launch (Windows & macOS)

- **Windows:** Double-click **`start-reportanchor.bat`** in Windows Explorer, or run:
  ```powershell
  .\start-reportanchor.bat
  ```
- **macOS:** Double-click **`start-reportanchor.command`** in Finder, or run:
  ```bash
  ./start-reportanchor.command
  ```
  > If macOS shows a security prompt on the first double-click, **Control-click (right-click) `start-reportanchor.command` → Open**, or run `chmod +x start-reportanchor.command prototype/start-local.sh && ./start-reportanchor.command` in Terminal.

On the first run, the launcher automatically:
1. Installs frontend dependencies (`npm ci`) and builds the React UI (`prototype/frontend/dist`).
2. Installs **Python 3.13** and all locked backend/RAG dependencies (`uv sync --locked --python 3.13`).
3. Loads `.env` (if present), automatically avoids port conflicts (`8765` → `8766–8775`), starts the server, and opens your browser.

- **Windows Desktop shortcut (optional):** `.\start-reportanchor.bat -CreateShortcut`
- **Additional launcher options** (`-NoBrowser`/`--no-browser`, `-Port`/`--port`, `-RebuildFrontend`/`--rebuild-frontend`): see [prototype/README.md](prototype/README.md).
- **Optional heavy VLM/OCR pipeline (`docling`, `easyocr`, `torch`):** kept isolated in a separate VLM environment (see [VLM integration guide](docs/vlm-integration.md)).

### 5. Manual Setup (Linux / Developers)

```bash
UV_LINK_MODE=copy uv sync --locked --python 3.13
cd prototype/frontend && npm ci && npm run build
cd ../backend && ../../.venv/bin/python -m reportanchor
```

### 6. Legacy RAG Demo CLI (Optional)

You can also run the standalone `v2` demo directly against extracted chunks or a local library:

```bash
python scripts/run_rag_demo.py
```

See the [demo guide](docs/rag-demo-ui.md) and [web workspace guide](docs/web-workspace.md) for CLI options and data paths.

## Usage Examples

### Inspect retrieval results against the source

1. Upload or select PDF documents in the left sidebar.
2. Ask a document question or run search-only mode (no LLM required).
3. Click inline citations `[1]`, `[2]` or page links to jump straight to the referenced PDF page and highlighted block.

For example, on the public KISTEP 2025 sample plan (`조달재원 출연금`, PDF page 109), you can verify **2024: 2,607 / 2025: 2,638 / change: 31 million KRW** directly against the source table.

### Other request types

- **Claim verification (T-04):** Write a statement such as "The 2025 operating budget grew by 34 million KRW." ReportAnchor shows the evidence that supports or contradicts it.
- **Document summary (T-05):** Ask "What is this report about?" to get each selected document's purpose, structure, and key points with page links.
- **Budget decision support (pilot):** With the decision-support pilot enabled, a comparison such as "Can 경상운영비 stay within 4,550 million KRW in 2025?" also shows the scenarios that satisfy the bound, the reason stated in the document if there is one, and the next item to confirm.

## Documentation

Design documents are written in Korean.

| Document | Contents |
|---|---|
| [Query Agent MVP](docs/query-agent-mvp.md) | Top-level N-10 → Big Node → N-11 execution structure |
| [Document pipeline](docs/document-pipeline.md) | Parsing, chunking, indexing, retrieval, and stored data per stage |
| [Local daemon, intranet AI, DB and backup](docs/local-daemon-and-deployment.md) | Web app, single local Python daemon, intranet Ollama/API, SQLite and backup |
| [Idea backlog](docs/idea-backlog.md) | Harness decisions, benchmark framework, conversation context, and follow-up work |
| [Design risks and mitigations](docs/design-risks-and-mitigations.md) | Known weaknesses and how they are handled |
| [Prototype Guide](prototype/README.md) | Local React 19 + FastAPI web app guide |
| [Web workspace](docs/web-workspace.md) | Web workspace layout, data paths, and CLI options |
| [T-01 guide](docs/t01-document-qa.md) · [T-02 guide](docs/t02-criteria-review.md) | Document QA and criteria review workflows |
| [Big Node list](docs/big-nodes/README.md) | T-01 – T-05 workflow designs |
| [VLM integration guide](docs/vlm-integration.md) | How Docling/VLM tables and figures reach retrieval, verification, and the library |
| [JM contracts and migration notes](docs/js-contract-migration.md) | Schemas and API contracts |
| [Zoro-1 pilot PRD](docs/zoro-pilot-prd.md) · [implementation notes](docs/zoro-pilot-implementation.md) | Decision-support pilot scope, rules, and measurements |
| [Zoro-1 labeling guide](docs/zoro-labels/GUIDE.md) | How two reviewers label the pilot cases independently |
