# Product Roadmap: Adaptive RAG Assistant for Software Engineering

> **Planning Document Notice:** All capabilities listed in this document are **planned future features**, not currently implemented functionality. For the implemented Project 1 and Project 2 academic system, refer to [README.md](../README.md) and [docs/PROJECT2_BANDIT_REPORT.md](PROJECT2_BANDIT_REPORT.md).

---

## Architectural Principle

**Internal Tool Interface First, Optional MCP Integration:**
All document parsing, retrieval, repository inspection, validation, and document-generation capabilities will be built on a reliable, strongly typed **internal tool registry** first. Model Context Protocol (MCP) client integration will serve strictly as an **optional integration layer** for authorized external tools and resources—never as a mandatory runtime dependency.

---

## Planned Capabilities

### 1. Multi-Format Document Ingestion
- Native ingestion pipelines for **PDF**, **DOCX**, **Markdown**, **source code** (`.py`, `.java`, `.ts`, `.js`, `.go`, etc.), and structured configuration/API specs (`.yaml`, `.json`, `.sql`).
- Structure-preserving chunking that respects headings, code blocks, AST boundaries, and tables.

### 2. Structured Document Understanding & Extraction
- Automated schema-guided extraction for **Software Requirements Specifications (SRS)**, **Software Design Specifications (SDS)**, **business plans**, **API documentation**, and **technical reports**.
- Entity, requirement-ID, endpoint, and dependency extraction for cross-referencing.

### 3. Multi-Document Workspaces with Source Citations
- Persistent multi-document project workspaces tracking **source citations** (document, section, page/line range) and **cross-document relationships** (e.g., SRS requirement $\rightarrow$ SDS component $\rightarrow$ API endpoint $\rightarrow$ test case).

### 4. GitHub Repository Ingestion
- Direct ingestion from **GitHub repository URLs** (with branch/commit pinning).
- Interactive **repository trees**, **file browsing**, **code-aware retrieval** (symbol/function/class awareness), and exact **file and line-number citations**.

### 5. Grounded Software Engineering Document-Generation Workflow
- Multi-step generation workflows (e.g., generating or updating SRS, SDS, onboarding guides, or API docs) strictly grounded in uploaded documents and ingested repository content, with inline evidence traceability and abstention on missing facts.

### 6. Internal Tool Registry
- Standardized internal tool interfaces for:
  - Document parsing and chunking
  - Hybrid/adaptive retrieval
  - Grounding and citation validation
  - Repository tree and file inspection
  - Structured document generation

### 7. Reusable Domain Skills
- Modular, reusable domain skill packages for:
  - **SRS analysis** (completeness, ambiguity, traceability checks)
  - **SDS generation**
  - **Requirements extraction**
  - **API documentation synthesis**
  - **Repository architecture analysis**

### 8. Optional MCP Client Integration
- Optional MCP client adapter allowing users to connect authorized external tools and resources (e.g., issue trackers, internal wikis, CI logs) alongside the core internal tool registry.

### 9. Redesigned Developer Workspace UI
- Unified multi-pane developer workspace featuring:
  - **Document & Repository Explorer**
  - **Grounded AI Chat** with confidence/bandit telemetry
  - **Source & Citation Preview** (side-by-side highlight view)
  - **Repository Structure Visualization**
  - **Evaluation & Benchmark Dashboard**

### 10. Security, Permissions & Execution Auditing
- Role-based workspace permissions and repository access controls (read-only vs. write-scoped tokens).
- Secret/PII redaction during ingestion, path-traversal guards, and immutable **tool-execution logging** for auditability.

