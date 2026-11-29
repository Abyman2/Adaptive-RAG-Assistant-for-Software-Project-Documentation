"""Build and Strictly Validate the 150-Question Knowledge Base Evaluation Suite.
Creates:
- evaluation/knowledge_base/dev_kb.json (60 questions: 45 answerable, 15 unanswerable)
- evaluation/knowledge_base/held_out_kb.json (90 questions: 68 answerable, 22 unanswerable)

Covers all 13 KB categories and all 11 question types, verifies every gold_source and
gold_evidence snippet against the actual downloaded documents, and checks cross-split overlap.
"""

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.bandit_v2 import normalize_markdown_text
from src.retriever import SemanticRetriever

KB_DIR = Path("sample_docs/knowledge_base")


def q(qid, question, answerable, expected, sources, sections, evidence, cat, qtype, diff):
    return {
        "id": qid,
        "question": question,
        "answerable": answerable,
        "expected_answer": expected,
        "gold_source": sources,
        "gold_section": sections,
        "gold_evidence": evidence,
        "category": cat,
        "question_type": qtype,
        "difficulty": diff,
    }


DEV_QUESTIONS = [
    # 01_requirements_engineering (4 ans)
    q("kb_dev_01", "What is the initial process within the NASA Systems Engineering engine that establishes the foundation for system design?", True,
      "The Stakeholder Expectations Definition Process.",
      ["01_requirements_engineering/nasa_stakeholder_expectations.md"], ["## 4.1 Stakeholder Expectations Definition"],
      ["Stakeholder Expectations Definition Process", "foundation"], "01_requirements_engineering", "direct_factual", "easy"),
    q("kb_dev_02", "Which three categories of inputs feed into NASA's Stakeholder Expectations Definition Process?", True,
      "Initial Customer Expectations, Other Stakeholder Expectations, and Customer Flow-down Requirements.",
      ["01_requirements_engineering/nasa_stakeholder_expectations.md"], ["## 4.1 Stakeholder Expectations Definition"],
      ["Initial Customer Expectations", "Other Stakeholder Expectations", "Customer Flow-down Requirements"], "01_requirements_engineering", "requirements_extraction", "medium"),
    q("kb_dev_03", "What does the NASA Technical Requirements Definition Process transform stakeholder expectations into?", True,
      "A definition of the problem and a complete set of validated technical requirements.",
      ["01_requirements_engineering/nasa_technical_requirements.md"], ["## 4.2 Technical Requirements Definition"],
      ["Technical Requirements Definition Process", "validated technical requirements"], "01_requirements_engineering", "conceptual", "medium"),
    q("kb_dev_04", "Why must engineering teams not rely solely on initial received requirements according to NASA SE 4.2?", True,
      "Communication and iteration with relevant stakeholders are required to transform expectations into validated technical requirements.",
      ["01_requirements_engineering/nasa_technical_requirements.md"], ["## 4.2 Technical Requirements Definition"],
      ["Communication and iteration", "stakeholders"], "01_requirements_engineering", "requirements_extraction", "hard"),

    # 02_software_architecture (3 ans)
    q("kb_dev_05", "How many template sections organize the arc42 software architecture documentation?", True,
      "Twelve sections (Section 01 through Section 12).",
      ["02_software_architecture/arc42_overview.md"], ["## The template sections"],
      ["twelve arc42 template sections"], "02_software_architecture", "direct_factual", "easy"),
    q("kb_dev_06", "What four hierarchical abstractions does the C4 model use to visualize software architecture?", True,
      "Software systems, containers, components, and code.",
      ["02_software_architecture/c4_model_overview.md"], ["# The C4 model for visualising software architecture"],
      ["software systems", "containers", "components", "code"], "02_software_architecture", "architecture_analysis", "easy"),
    q("kb_dev_07", "What problem does the Circuit Breaker pattern solve in distributed systems?", True,
      "It temporarily blocks access to a remote service after failures reach a threshold instead of repeatedly retrying an operation likely to fail.",
      ["02_software_architecture/azure_circuit_breaker_pattern.md"], ["## Context and problem"],
      ["Circuit Breaker", "transient faults", "threshold"], "02_software_architecture", "architecture_analysis", "medium"),

    # 03_api_and_backend (5 ans)
    q("kb_dev_08", "What is the primary purpose of the OpenAPI Specification (OAS)?", True,
      "It defines a standard, language-agnostic interface to HTTP APIs so humans and computers can discover and understand service capabilities.",
      ["03_api_and_backend/openapi_v3_1_summary.md"], ["## Introduction"],
      ["language-agnostic interface to HTTP APIs", "OpenAPI Specification"], "03_api_and_backend", "conceptual", "easy"),
    q("kb_dev_09", "Which three characters MUST NOT appear unescaped inside OpenAPI path template parameter values?", True,
      "Forward slashes (/), question marks (?), and hashes (#).",
      ["03_api_and_backend/openapi_v3_1_summary.md"], ["##### Path Templating"],
      ["forward slashes", "question marks", "hashes"], "03_api_and_backend", "api_design", "hard"),
    q("kb_dev_10", "Which FastAPI function declares a dependency inside a path operation function?", True,
      "Depends is imported and used to declare dependencies in FastAPI.",
      ["03_api_and_backend/fastapi_dependencies.md"], ["### Import `Depends`"],
      ["Depends", "Dependency Injection"], "03_api_and_backend", "technical_implementation", "easy"),
    q("kb_dev_11", "Which exception class does FastAPI provide to return HTTP error status codes and details to API clients?", True,
      "HTTPException.",
      ["03_api_and_backend/fastapi_handling_errors.md"], ["## Use `HTTPException`"],
      ["HTTPException"], "03_api_and_backend", "api_design", "easy"),
    q("kb_dev_12", "Why are JWT payloads readable by anyone even though JWTs are used for authentication in FastAPI?", True,
      "JWTs are signed rather than encrypted, so anyone can decode the contents while only the issuer can verify the signature.",
      ["03_api_and_backend/fastapi_oauth2_jwt.md"], ["## About JWT"],
      ["not encrypted", "signed"], "03_api_and_backend", "security", "medium"),

    # 04_frontend_engineering (3 ans)
    q("kb_dev_13", "What mechanism does CORS use to let a server allow cross-origin browser requests?", True,
      "CORS is an HTTP-header based mechanism allowing a server to indicate permitted origins (domain, scheme, or port).",
      ["04_frontend_engineering/mdn_cors_guide.md"], ["# Cross-Origin Resource Sharing (CORS)"],
      ["HTTP-header based mechanism", "origins"], "04_frontend_engineering", "conceptual", "easy"),
    q("kb_dev_14", "What is the first step recommended by React documentation when building a UI from a mockup?", True,
      "Break the UI into a component hierarchy.",
      ["04_frontend_engineering/react_thinking_in_react.md"], ["## Step 1: Break the UI into a component hierarchy"],
      ["component hierarchy"], "04_frontend_engineering", "technical_implementation", "easy"),
    q("kb_dev_15", "What does Step 3 of Thinking in React recommend regarding UI state?", True,
      "Find the minimal but complete representation of UI state.",
      ["04_frontend_engineering/react_thinking_in_react.md"], ["## Step 3: Find the minimal but complete representation of UI state"],
      ["minimal but complete representation of UI state"], "04_frontend_engineering", "conceptual", "medium"),

    # 05_database_engineering (4 ans)
    q("kb_dev_16", "What SQL statements are used in PostgreSQL to group multiple steps into a single all-or-nothing transaction?", True,
      "BEGIN and COMMIT (or ROLLBACK to abort).",
      ["05_database_engineering/postgres_transactions.md"], ["## 3.4. Transactions"],
      ["BEGIN", "COMMIT"], "05_database_engineering", "technical_implementation", "easy"),
    q("kb_dev_17", "What is the primary purpose of a PostgreSQL CHECK constraint?", True,
      "To specify that the value in a column or group of columns must satisfy a Boolean expression.",
      ["05_database_engineering/postgres_constraints.md"], ["### 5.5.1. Check Constraints"],
      ["Check Constraints", "Boolean"], "05_database_engineering", "direct_factual", "medium"),
    q("kb_dev_18", "How do PostgreSQL indexes improve query performance?", True,
      "Indexes let the database walk a search tree to locate matching rows instead of scanning the entire table row by row.",
      ["05_database_engineering/postgres_indexes.md"], ["## 11.1. Introduction"],
      ["indexes", "search tree"], "05_database_engineering", "conceptual", "easy"),
    q("kb_dev_19", "What are the main backup approaches documented in PostgreSQL Chapter 25?", True,
      "SQL dump, file system level backup, and continuous archiving.",
      ["05_database_engineering/postgres_backup_restore.md"], ["## Chapter 25. Backup and Restore"],
      ["SQL dump", "Continuous Archiving"], "05_database_engineering", "direct_factual", "medium"),

    # 06_security (6 ans)
    q("kb_dev_20", "How does the OWASP Authentication Cheat Sheet distinguish Authentication (AuthN) from Identity Proofing?", True,
      "Authentication verifies an entity is who it claims to be, whereas Identity Proofing binds a digital identity to a real-world subject.",
      ["06_security/owasp_authentication_cheatsheet.md"], ["## Introduction"],
      ["Authentication", "Identity Proofing"], "06_security", "security", "medium"),
    q("kb_dev_21", "What password hashing algorithm does OWASP recommend first for modern password storage?", True,
      "Argon2id.",
      ["06_security/owasp_password_storage_cheatsheet.md"], ["## Password Hashing Algorithms"],
      ["Argon2id"], "06_security", "security", "easy"),
    q("kb_dev_22", "What is the primary defense recommended by OWASP against SQL Injection?", True,
      "Use of Prepared Statements with parameterized queries.",
      ["06_security/owasp_sql_injection_cheatsheet.md"], ["## Primary Defenses"],
      ["Prepared Statements", "Parameterized Queries"], "06_security", "security", "easy"),
    q("kb_dev_23", "Why does OWASP recommend output encoding to prevent Cross-Site Scripting (XSS)?", True,
      "Output encoding converts untrusted input into a safe form where the browser displays it as data rather than executing it as code.",
      ["06_security/owasp_xss_prevention_cheatsheet.md"], ["## Introduction"],
      ["output encoding", "Cross-Site Scripting"], "06_security", "security", "medium"),
    q("kb_dev_24", "Why are browser applications vulnerable to CSRF when using cookie-based authentication?", True,
      "Browsers automatically include all cookies, including session cookies, with cross-site requests.",
      ["06_security/owasp_csrf_prevention_cheatsheet.md"], ["## Introduction"],
      ["automatically include all cookies", "session cookies"], "06_security", "security", "medium"),
    q("kb_dev_25", "Which principle does the OWASP Authorization Cheat Sheet emphasize first to prevent Broken Access Control?", True,
      "Enforce Least Privileges (and deny by default).",
      ["06_security/owasp_authorization_cheatsheet.md"], ["### Enforce Least Privileges"],
      ["Enforce Least Privileges", "Broken Access Control"], "06_security", "security", "easy"),

    # 07_testing_and_quality (2 ans)
    q("kb_dev_26", "How does pytest discover test functions and test files by default?", True,
      "pytest searches for files named test_*.py or *_test.py and functions prefixed with test_.",
      ["07_testing_and_quality/pytest_getting_started.rst"], ["# Getting Started"],
      ["test_"], "07_testing_and_quality", "technical_implementation", "easy"),
    q("kb_dev_27", "What is the role of fixtures in pytest?", True,
      "Fixtures provide a fixed baseline and reusable setup/teardown resources for tests.",
      ["07_testing_and_quality/pytest_fixtures_howto.rst"], ["# How to use fixtures"],
      ["fixture"], "07_testing_and_quality", "conceptual", "easy"),

    # 08_devops_and_cloud (4 ans)
    q("kb_dev_28", "What is the main benefit of Docker multi-stage builds?", True,
      "Multi-stage builds keep final container images small by separating build-time dependencies from runtime artifacts.",
      ["08_devops_and_cloud/docker_multistage_builds.md"], ["# Multi-stage builds"],
      ["multi-stage", "FROM"], "08_devops_and_cloud", "conceptual", "easy"),
    q("kb_dev_29", "What file format does Docker Compose use to define multi-container applications?", True,
      "A YAML configuration file (compose.yaml).",
      ["08_devops_and_cloud/docker_compose_intro.md"], ["# Docker Compose overview"],
      ["YAML", "multi-container"], "08_devops_and_cloud", "direct_factual", "easy"),
    q("kb_dev_30", "Which Kubernetes control plane component acts as the front end and exposes the Kubernetes API?", True,
      "kube-apiserver.",
      ["08_devops_and_cloud/k8s_cluster_components.md"], ["## Control Plane Components"],
      ["kube-apiserver"], "08_devops_and_cloud", "direct_factual", "medium"),
    q("kb_dev_31", "Why does Kubernetes use a Service abstraction in front of Pods?", True,
      "Pods are ephemeral and their IP addresses change, so a Service provides a stable network endpoint to expose a set of Pods.",
      ["08_devops_and_cloud/k8s_services.md"], ["# Service"],
      ["Service", "Pods"], "08_devops_and_cloud", "architecture_analysis", "medium"),

    # 09_git_and_repository_management (2 ans)
    q("kb_dev_32", "What HTTP method and endpoint does the GitHub Git Trees API use to retrieve a tree object?", True,
      "GET /repos/{owner}/{repo}/git/trees/{tree_sha}.",
      ["09_git_and_repository_management/github_git_trees_api.md"], ["## Get a tree"],
      ["/repos/{owner}/{repo}/git/trees/{tree_sha}"], "09_git_and_repository_management", "api_design", "medium"),
    q("kb_dev_33", "What query parameter on the GitHub Git Trees API fetches an entire directory tree recursively?", True,
      "The recursive parameter (e.g., recursive=1).",
      ["09_git_and_repository_management/github_git_trees_api.md"], ["## Get a tree"],
      ["recursive"], "09_git_and_repository_management", "technical_implementation", "medium"),

    # 10_technical_writing (2 ans)
    q("kb_dev_34", "Which three core qualities does Google Technical Writing One emphasize?", True,
      "Clarity, conciseness, and audience awareness.",
      ["10_technical_writing/google_tech_writing_one.md"], ["## Page Summary"],
      ["clarity", "conciseness", "audience"], "10_technical_writing", "conceptual", "easy"),
    q("kb_dev_35", "Why are good error messages important in developer-facing documentation and software?", True,
      "They provide actionable information and reduce support burdens by enabling user self-help.",
      ["10_technical_writing/google_tech_writing_error_messages.md"], ["# Error Messages"],
      ["actionable information", "self-help"], "10_technical_writing", "troubleshooting", "medium"),

    # 11_business_analysis_and_project_management (3 ans)
    q("kb_dev_36", "What is the highest priority stated in the Principles behind the Agile Manifesto?", True,
      "To satisfy the customer through early and continuous delivery of valuable software.",
      ["11_business_analysis_and_project_management/agile_manifesto_principles.md"], ["# Principles behind the Agile Manifesto"],
      ["highest priority", "satisfy the customer"], "11_business_analysis_and_project_management", "direct_factual", "easy"),
    q("kb_dev_37", "What are the three formal accountabilities defined in a Scrum Team?", True,
      "Product Owner, Scrum Master, and Developers.",
      ["11_business_analysis_and_project_management/scrum_guide_2020.md"], ["## Scrum Team"],
      ["Product Owner", "Scrum Master", "Developers"], "11_business_analysis_and_project_management", "direct_factual", "easy"),
    q("kb_dev_38", "What are the three empirical pillars of Scrum Theory?", True,
      "Transparency, inspection, and adaptation.",
      ["11_business_analysis_and_project_management/scrum_guide_2020.md"], ["## Scrum Theory"],
      ["Transparency", "inspection", "adaptation"], "11_business_analysis_and_project_management", "conceptual", "medium"),

    # 12_ai_and_machine_learning (2 ans)
    q("kb_dev_39", "What architectural mechanism replaces recurrence and convolutions in the Transformer model?", True,
      "Attention mechanisms.",
      ["12_ai_and_machine_learning/attention_is_all_you_need_arxiv.md"], ["# Title:Attention Is All You Need"],
      ["Transformer", "attention mechanisms"], "12_ai_and_machine_learning", "conceptual", "easy"),
    q("kb_dev_40", "What does TfidfTransformer compute from a count matrix in scikit-learn?", True,
      "Term frequency-inverse document frequency (TF-IDF) normalized weights.",
      ["12_ai_and_machine_learning/sklearn_tfidf_feature_extraction.md"], ["# scikit-learn: Text Feature Extraction (TF-IDF)"],
      ["TfidfTransformer", "tf-idf"], "12_ai_and_machine_learning", "technical_implementation", "medium"),

    # 13_RAG_and_agentic_systems (3 ans)
    q("kb_dev_41", "How does Retrieval-Augmented Generation (RAG) combine memory types according to Lewis et al.?", True,
      "It combines parametric memory (a pre-trained seq2seq model) with non-parametric memory (a dense vector index of Wikipedia accessed with a neural retriever).",
      ["13_RAG_and_agentic_systems/lewis_rag_paper_arxiv.md"], ["# Title:Retrieval-Augmented Generation"],
      ["parametric", "non-parametric"], "13_RAG_and_agentic_systems", "conceptual", "medium"),
    q("kb_dev_42", "What click-through lift did Li et al. (2010)'s contextual bandit algorithm achieve on the Yahoo! Front Page dataset?", True,
      "A 12.5% click lift compared to a standard context-free bandit algorithm across over 33 million events.",
      ["13_RAG_and_agentic_systems/li_linucb_paper_arxiv.md"], ["# Title:A Contextual-Bandit Approach"],
      ["12.5% click lift", "contextual bandit"], "13_RAG_and_agentic_systems", "direct_factual", "easy"),
    q("kb_dev_43", "What is the difference between direct and indirect prompt injection in OWASP LLM01?", True,
      "Direct prompt injection alters model behavior via user input, whereas indirect prompt injection embeds malicious instructions in external data sources retrieved by the LLM.",
      ["13_RAG_and_agentic_systems/owasp_llm_prompt_injection.md"], ["### Types of Prompt Injection Vulnerabilities"],
      ["Direct", "Indirect"], "13_RAG_and_agentic_systems", "security", "hard"),

    # Multi-document dev questions (2 ans)
    q("kb_dev_44", "How do FastAPI's JWT guidance and OWASP's Password Storage Cheat Sheet complement each other for authentication?", True,
      "FastAPI handles signed JWT bearer tokens while OWASP specifies hashing stored user passwords with Argon2id.",
      ["03_api_and_backend/fastapi_oauth2_jwt.md", "06_security/owasp_password_storage_cheatsheet.md"],
      ["## About JWT", "## Password Hashing Algorithms"],
      ["signed", "Argon2id"], "06_security", "multi_document", "hard"),
    q("kb_dev_45", "Compare how arc42 Section 03 and the C4 Model represent system boundaries.", True,
      "arc42 Section 03 documents business and technical context with external interfaces, while the C4 Model uses System Context diagrams.",
      ["02_software_architecture/arc42_overview.md", "02_software_architecture/c4_model_overview.md"],
      ["## The template sections", "# The C4 model for visualising software architecture"],
      ["Context and Scope", "system context"], "02_software_architecture", "comparative", "hard"),

    # 15 Unanswerable dev questions
    q("kb_dev_46", "What is the exact AWS EKS pricing per cluster hour in us-west-2?", False, "Insufficient evidence in knowledge base.", [], [], [], "08_devops_and_cloud", "unanswerable", "easy"),
    q("kb_dev_47", "Which GraphQL federation directive resolves Apollo subgraph keys?", False, "Insufficient evidence in knowledge base.", [], [], [], "03_api_and_backend", "unanswerable", "medium"),
    q("kb_dev_48", "What MongoDB WiredTiger cache eviction threshold triggers dirty page flushing?", False, "Insufficient evidence in knowledge base.", [], [], [], "05_database_engineering", "unanswerable", "hard"),
    q("kb_dev_49", "How do you configure Jenkins Declarative Pipeline parallel matrix stages?", False, "Insufficient evidence in knowledge base.", [], [], [], "08_devops_and_cloud", "unanswerable", "medium"),
    q("kb_dev_50", "What Terraform state locking DynamoDB table schema is required for remote backends?", False, "Insufficient evidence in knowledge base.", [], [], [], "08_devops_and_cloud", "unanswerable", "hard"),
    q("kb_dev_51", "Which SvelteKit load function hook executes server-only form actions?", False, "Insufficient evidence in knowledge base.", [], [], [], "04_frontend_engineering", "unanswerable", "medium"),
    q("kb_dev_52", "What is the Stripe Connect platform fee percentage for marketplace payouts?", False, "Insufficient evidence in knowledge base.", [], [], [], "11_business_analysis_and_project_management", "unanswerable", "easy"),
    q("kb_dev_53", "How does Elasticsearch BM25 k1 parameter tuning affect Lucene shard scoring?", False, "Insufficient evidence in knowledge base.", [], [], [], "13_RAG_and_agentic_systems", "unanswerable", "hard"),
    q("kb_dev_54", "What exact LoRA rank and alpha values were used to fine-tune Llama-3-8B?", False, "Insufficient evidence in knowledge base.", [], [], [], "12_ai_and_machine_learning", "unanswerable", "medium"),
    q("kb_dev_55", "Which Kafka Raft (KRaft) quorum controller port replaces ZooKeeper?", False, "Insufficient evidence in knowledge base.", [], [], [], "02_software_architecture", "unanswerable", "hard"),
    q("kb_dev_56", "What Selenium WebDriver ChromeOptions flag disables headless GPU rasterization?", False, "Insufficient evidence in knowledge base.", [], [], [], "07_testing_and_quality", "unanswerable", "medium"),
    q("kb_dev_57", "How do you configure HashiCorp Vault PKI intermediate CA rotation intervals?", False, "Insufficient evidence in knowledge base.", [], [], [], "06_security", "unanswerable", "hard"),
    q("kb_dev_58", "What IEEE 29148 clause mandates bilingual glossary appendices in government contracts?", False, "Insufficient evidence in knowledge base.", [], [], [], "01_requirements_engineering", "unanswerable", "hard"),
    q("kb_dev_59", "Which Git rebase --autosquash commit prefix merges fixup commits automatically?", False, "Insufficient evidence in knowledge base.", [], [], [], "09_git_and_repository_management", "unanswerable", "medium"),
    q("kb_dev_60", "What Vale linter YAML rule enforces Oxford commas in Markdown prose?", False, "Insufficient evidence in knowledge base.", [], [], [], "10_technical_writing", "unanswerable", "medium"),
]


HELD_OUT_QUESTIONS = [
    # 01_requirements_engineering (6 ans)
    q("kb_held_01", "What are Customer Flow-down Requirements in NASA's Stakeholder Expectations Definition Process?", True,
      "Requirements flowed down or allocated from a higher level (parent requirements) to establish baseline context.",
      ["01_requirements_engineering/nasa_stakeholder_expectations.md"], ["## 4.1 Stakeholder Expectations Definition"],
      ["Customer Flow-down Requirements", "parent requirements"], "01_requirements_engineering", "requirements_extraction", "medium"),
    q("kb_held_02", "Why should non-customer stakeholders such as the test team be included when defining expectations?", True,
      "Their expectations establish requirements for downstream activities like testing and verification.",
      ["01_requirements_engineering/nasa_stakeholder_expectations.md"], ["## 4.1 Stakeholder Expectations Definition"],
      ["test team", "Other Stakeholder Expectations"], "01_requirements_engineering", "requirements_extraction", "medium"),
    q("kb_held_03", "What is meant by Baselined Stakeholder Expectations in NASA SE 4.2?", True,
      "The agreed-to set of stakeholder expectations including needs, goals, objectives, assumptions, constraints, and external interfaces.",
      ["01_requirements_engineering/nasa_technical_requirements.md"], ["## 4.2 Technical Requirements Definition"],
      ["Baselined Stakeholder Expectations", "constraints", "external interfaces"], "01_requirements_engineering", "direct_factual", "medium"),
    q("kb_held_04", "At which system hierarchy levels do NASA technical requirements definition activities apply?", True,
      "From program, project, and system levels down to the lowest level product or component.",
      ["01_requirements_engineering/nasa_technical_requirements.md"], ["## 4.2 Technical Requirements Definition"],
      ["program, project, and system levels", "lowest level"], "01_requirements_engineering", "conceptual", "easy"),
    q("kb_held_05", "How does NASA SE Handbook distinguish verification and validation in its appendix?", True,
      "Verification confirms the product meets its specified requirements, while validation confirms the product fulfills its intended use in its operational environment.",
      ["01_requirements_engineering/nasa_se_handbook_appendix.md"], ["# NASA Systems Engineering Handbook Appendix"],
      ["verification", "validation"], "01_requirements_engineering", "comparative", "medium"),
    q("kb_held_06", "What role does a requirements traceability matrix or bidirectional traceability play in NASA systems engineering?", True,
      "Traceability links parent requirements down to derived requirements and verification/validation evidence.",
      ["01_requirements_engineering/nasa_se_handbook_appendix.md"], ["# NASA Systems Engineering Handbook Appendix"],
      ["traceability"], "01_requirements_engineering", "requirements_extraction", "hard"),

    # 02_software_architecture (5 ans)
    q("kb_held_07", "What does Section 01 (Introduction and Goals) of the arc42 template document?", True,
      "Requirements, stakeholders, and top quality goals.",
      ["02_software_architecture/arc42_overview.md"], ["## The template sections"],
      ["Introduction and Goals", "quality goals"], "02_software_architecture", "architecture_analysis", "easy"),
    q("kb_held_08", "Which arc42 section captures technical and organizational constraints and conventions?", True,
      "Section 02 Constraints.",
      ["02_software_architecture/arc42_overview.md"], ["## The template sections"],
      ["Constraints", "organizational constraints"], "02_software_architecture", "direct_factual", "easy"),
    q("kb_held_09", "What is documented in arc42 Section 04 (Solution Strategy)?", True,
      "Fundamental solution decisions and architectural ideas.",
      ["02_software_architecture/arc42_overview.md"], ["## The template sections"],
      ["Solution Strategy", "Fundamental solution decisions"], "02_software_architecture", "architecture_analysis", "easy"),
    q("kb_held_10", "Which three supporting diagram types complement the four core C4 model diagrams?", True,
      "System landscape, dynamic, and deployment diagrams.",
      ["02_software_architecture/c4_model_overview.md"], ["# The C4 model for visualising software architecture"],
      ["system landscape", "dynamic", "deployment"], "02_software_architecture", "architecture_analysis", "medium"),
    q("kb_held_11", "When should architects avoid using the Circuit Breaker pattern according to Microsoft Architecture Center?", True,
      "When handling local in-memory exceptions or where simple retries suffice without remote service failure isolation.",
      ["02_software_architecture/azure_circuit_breaker_pattern.md"], ["## When to use this pattern"],
      ["When to use this pattern", "Circuit Breaker"], "02_software_architecture", "architecture_analysis", "hard"),

    # 03_api_and_backend (8 ans)
    q("kb_held_12", "Which top-level field is REQUIRED in an OpenAPI document to specify the OAS version?", True,
      "The openapi field (string).",
      ["03_api_and_backend/openapi_v3_1_summary.md"], ["#### OpenAPI Object"],
      ["openapi", "REQUIRED"], "03_api_and_backend", "api_design", "easy"),
    q("kb_held_13", "What is the purpose of the Components Object in OpenAPI v3.1?", True,
      "It holds reusable schemas, responses, parameters, examples, requestBodies, headers, securitySchemes, links, callbacks, and pathItems.",
      ["03_api_and_backend/openapi_v3_1_summary.md"], ["#### Components Object"],
      ["Components Object", "securitySchemes", "schemas"], "03_api_and_backend", "api_design", "medium"),
    q("kb_held_14", "How does OpenAPI v3.1 resolve ambiguity between concrete paths like /pets/mine and templated paths like /pets/{petId}?", True,
      "Concrete (non-templated) paths are matched before their templated counterparts.",
      ["03_api_and_backend/openapi_v3_1_summary.md"], ["##### Path Templating Matching"],
      ["concrete", "templated"], "03_api_and_backend", "api_design", "medium"),
    q("kb_held_15", "In OpenAPI v3.1, what does YAML 1.2 compliance restrict map keys to?", True,
      "Keys used in YAML maps MUST be limited to a scalar string.",
      ["03_api_and_backend/openapi_v3_1_summary.md"], ["### Format"],
      ["YAML", "scalar string"], "03_api_and_backend", "direct_factual", "hard"),
    q("kb_held_16", "What three benefits of Dependency Injection are highlighted in the FastAPI tutorial?", True,
      "Shared logic, sharing database connections, and enforcing security/authentication/role requirements.",
      ["03_api_and_backend/fastapi_dependencies.md"], ["## What is \"Dependency Injection\""],
      ["Shared logic", "Dependency Injection"], "03_api_and_backend", "technical_implementation", "medium"),
    q("kb_held_17", "How can you add custom HTTP headers to an HTTPException response in FastAPI?", True,
      "Pass a headers dictionary to HTTPException(status_code=..., detail=..., headers=...).",
      ["03_api_and_backend/fastapi_handling_errors.md"], ["## Add custom headers"],
      ["custom headers", "HTTPException"], "03_api_and_backend", "technical_implementation", "medium"),
    q("kb_held_18", "Which Python library does the FastAPI OAuth2 JWT guide use to sign and verify JWTs?", True,
      "PyJWT.",
      ["03_api_and_backend/fastapi_oauth2_jwt.md"], ["## Install `PyJWT`"],
      ["PyJWT"], "03_api_and_backend", "technical_implementation", "easy"),
    q("kb_held_19", "What core capabilities does Spring Boot provide according to its reference documentation?", True,
      "Stand-alone, production-grade Spring-based applications with embedded servers and auto-configuration.",
      ["03_api_and_backend/spring_boot_reference_intro.md"], ["# Spring Boot Reference Documentation"],
      ["Spring Boot", "Spring"], "03_api_and_backend", "direct_factual", "easy"),

    # 04_frontend_engineering (4 ans)
    q("kb_held_20", "What HTTP header does a server return in a CORS response to specify allowed origins?", True,
      "Access-Control-Allow-Origin.",
      ["04_frontend_engineering/mdn_cors_guide.md"], ["## Examples of access control scenarios"],
      ["Access-Control-Allow-Origin"], "04_frontend_engineering", "api_design", "easy"),
    q("kb_held_21", "What triggers a CORS preflight request using the HTTP OPTIONS method?", True,
      "Non-simple cross-origin requests (such as custom headers or methods like PUT/DELETE) trigger an OPTIONS preflight check.",
      ["04_frontend_engineering/mdn_cors_guide.md"], ["## Examples of access control scenarios"],
      ["preflight", "OPTIONS"], "04_frontend_engineering", "technical_implementation", "medium"),
    q("kb_held_22", "What is Step 2 of React's Thinking in React workflow?", True,
      "Build a static version in React using props without adding interactivity/state yet.",
      ["04_frontend_engineering/react_thinking_in_react.md"], ["## Step 2: Build a static version in React"],
      ["static version", "props"], "04_frontend_engineering", "technical_implementation", "easy"),
    q("kb_held_23", "How does Step 5 of Thinking in React recommend handling updates from child components to parent state?", True,
      "Add inverse data flow by passing callback functions down as props so child components can update parent state.",
      ["04_frontend_engineering/react_thinking_in_react.md"], ["## Step 5: Add inverse data flow"],
      ["inverse data flow"], "04_frontend_engineering", "conceptual", "medium"),

    # 05_database_engineering (5 ans)
    q("kb_held_24", "What happens in PostgreSQL if a transaction encounters an error or executes ROLLBACK?", True,
      "All updates made within the transaction are discarded and the database remains in its prior state.",
      ["05_database_engineering/postgres_transactions.md"], ["## 3.4. Transactions"],
      ["ROLLBACK"], "05_database_engineering", "troubleshooting", "easy"),
    q("kb_held_25", "What is a PostgreSQL SAVEPOINT used for inside a transaction?", True,
      "To roll back parts of a transaction selectively without aborting the entire transaction.",
      ["05_database_engineering/postgres_transactions.md"], ["## 3.4. Transactions"],
      ["SAVEPOINT"], "05_database_engineering", "technical_implementation", "medium"),
    q("kb_held_26", "What is the difference between a PostgreSQL NOT NULL constraint and a UNIQUE constraint?", True,
      "NOT NULL ensures a column cannot hold NULL values, while UNIQUE ensures values across rows in the column(s) are distinct.",
      ["05_database_engineering/postgres_constraints.md"], ["## 5.5. Constraints"],
      ["NOT NULL", "UNIQUE"], "05_database_engineering", "comparative", "easy"),
    q("kb_held_27", "What trade-off should database engineers consider before adding many PostgreSQL indexes?", True,
      "Indexes speed up read queries but add overhead to INSERT, UPDATE, and DELETE operations and consume disk space.",
      ["05_database_engineering/postgres_indexes.md"], ["## 11.1. Introduction"],
      ["overhead", "INSERT", "UPDATE"], "05_database_engineering", "conceptual", "medium"),
    q("kb_held_28", "Which PostgreSQL command-line utility performs a logical SQL dump of a single database?", True,
      "pg_dump.",
      ["05_database_engineering/postgres_backup_restore.md"], ["## Chapter 25. Backup and Restore"],
      ["pg_dump"], "05_database_engineering", "direct_factual", "easy"),

    # 06_security (10 ans)
    q("kb_held_29", "What does the OWASP Authentication Cheat Sheet recommend for error messages on failed logins?", True,
      "Return generic error messages that do not reveal whether the username or password was incorrect to prevent user enumeration.",
      ["06_security/owasp_authentication_cheatsheet.md"], ["## Authentication General Guidelines"],
      ["generic", "enumeration"], "06_security", "security", "medium"),
    q("kb_held_30", "Which fallback password hashing algorithm does OWASP recommend if Argon2id is unavailable?", True,
      "scrypt (or bcrypt for legacy systems).",
      ["06_security/owasp_password_storage_cheatsheet.md"], ["## Password Hashing Algorithms"],
      ["scrypt", "bcrypt"], "06_security", "security", "medium"),
    q("kb_held_31", "What is salting in password storage and why does OWASP require a unique salt per password?", True,
      "A unique random salt added to each password before hashing defeats precomputed rainbow tables and identical-hash detection.",
      ["06_security/owasp_password_storage_cheatsheet.md"], ["## Salting"],
      ["Salting", "rainbow"], "06_security", "security", "medium"),
    q("kb_held_32", "Why is simple string escaping insufficient as a primary defense against SQL Injection according to OWASP?", True,
      "Escaping is error-prone and context-dependent, whereas parameterized queries separate SQL code from user data.",
      ["06_security/owasp_sql_injection_cheatsheet.md"], ["## Primary Defenses"],
      ["Parameterized Queries", "Escaping"], "06_security", "security", "medium"),
    q("kb_held_33", "Why does OWASP recommend the Content-Security-Policy (CSP) header as defense-in-depth against XSS?", True,
      "CSP restricts the sources from which scripts and other resources can be loaded or executed in the browser.",
      ["06_security/owasp_xss_prevention_cheatsheet.md"], ["## Content Security Policy"],
      ["Content Security Policy"], "06_security", "security", "medium"),
    q("kb_held_34", "How does the Synchronizer Token Pattern mitigate Cross-Site Request Forgery (CSRF)?", True,
      "The server generates a unique, unpredictable, secret token per session/request and validates it on state-changing requests.",
      ["06_security/owasp_csrf_prevention_cheatsheet.md"], ["## Token-Based Mitigation"],
      ["Synchronizer Token Pattern"], "06_security", "security", "medium"),
    q("kb_held_35", "What role does the SameSite cookie attribute play in CSRF mitigation?", True,
      "SameSite controls whether cookies are sent with cross-site requests (Strict or Lax), reducing CSRF exposure.",
      ["06_security/owasp_csrf_prevention_cheatsheet.md"], ["## Using SameSite Cookie Attribute"],
      ["SameSite"], "06_security", "security", "easy"),
    q("kb_held_36", "What does 'Deny by Default' mean in the OWASP Authorization Cheat Sheet?", True,
      "Access is denied unless an explicit permission or rule grants it for the requested resource and action.",
      ["06_security/owasp_authorization_cheatsheet.md"], ["### Deny by Default"],
      ["Deny by Default"], "06_security", "security", "easy"),
    q("kb_held_37", "Why does OWASP Secrets Management warn against hardcoding secrets in source code or environment images?", True,
      "Hardcoded secrets can be leaked via version control history, container layers, or unauthorized repository access.",
      ["06_security/owasp_secrets_management_cheatsheet.md"], ["## Introduction"],
      ["Secrets Management", "source code"], "06_security", "security", "medium"),
    q("kb_held_38", "What practices does OWASP recommend for secret rotation and lifecycle management?", True,
      "Automate secret rotation, revoke compromised credentials immediately, and use short-lived dynamic secrets where possible.",
      ["06_security/owasp_secrets_management_cheatsheet.md"], ["## Secret Lifecycle"],
      ["rotation"], "06_security", "security", "hard"),

    # 07_testing_and_quality (3 ans)
    q("kb_held_39", "How do you assert that a specific Python exception is raised in pytest?", True,
      "Use the `with pytest.raises(ExceptionType):` context manager.",
      ["07_testing_and_quality/pytest_getting_started.rst"], ["# Getting Started"],
      ["pytest.raises"], "07_testing_and_quality", "technical_implementation", "easy"),
    q("kb_held_40", "What scopes are supported by `@pytest.fixture(scope=...)`?", True,
      "function, class, module, package, and session.",
      ["07_testing_and_quality/pytest_fixtures_howto.rst"], ["# How to use fixtures"],
      ["function", "module", "session"], "07_testing_and_quality", "direct_factual", "medium"),
    q("kb_held_41", "How does pytest implement fixture teardown after a test completes?", True,
      "By using `yield` instead of `return` inside the fixture function, placing cleanup code after `yield`.",
      ["07_testing_and_quality/pytest_fixtures_howto.rst"], ["# How to use fixtures"],
      ["yield", "teardown"], "07_testing_and_quality", "technical_implementation", "medium"),

    # 08_devops_and_cloud (6 ans)
    q("kb_held_42", "How does Docker multi-stage build syntax name and copy artifacts between stages?", True,
      "Use `FROM ... AS <stage_name>` and `COPY --from=<stage_name> ...`.",
      ["08_devops_and_cloud/docker_multistage_builds.md"], ["# Multi-stage builds"],
      ["COPY --from", "AS"], "08_devops_and_cloud", "technical_implementation", "medium"),
    q("kb_held_43", "Which three application stack resources does Docker Compose manage in a single YAML configuration file?", True,
      "Services, networks, and volumes.",
      ["08_devops_and_cloud/docker_compose_intro.md"], ["# Docker Compose overview"],
      ["services", "networks", "volumes"], "08_devops_and_cloud", "direct_factual", "easy"),
    q("kb_held_44", "Which Kubernetes control plane component stores all cluster state as a consistent key-value store?", True,
      "etcd.",
      ["08_devops_and_cloud/k8s_cluster_components.md"], ["## Control Plane Components"],
      ["etcd"], "08_devops_and_cloud", "direct_factual", "easy"),
    q("kb_held_45", "What is the difference between kube-scheduler and kube-controller-manager?", True,
      "kube-scheduler assigns newly created Pods to nodes, whereas kube-controller-manager runs controller loops reconciling cluster state.",
      ["08_devops_and_cloud/k8s_cluster_components.md"], ["## Control Plane Components"],
      ["kube-scheduler", "kube-controller-manager"], "08_devops_and_cloud", "comparative", "medium"),
    q("kb_held_46", "Which Kubernetes Service types expose workloads inside vs. outside the cluster?", True,
      "ClusterIP exposes internally; NodePort and LoadBalancer expose externally.",
      ["08_devops_and_cloud/k8s_services.md"], ["## Publishing Services (ServiceTypes)"],
      ["ClusterIP", "NodePort", "LoadBalancer"], "08_devops_and_cloud", "architecture_analysis", "medium"),
    q("kb_held_47", "How does kube-proxy route traffic to Pod endpoints for a Kubernetes Service?", True,
      "kube-proxy maintains network rules on nodes and forwards traffic to backend Pod IPs tracked by EndpointSlices/Endpoints.",
      ["08_devops_and_cloud/k8s_services.md"], ["# Service"],
      ["kube-proxy"], "08_devops_and_cloud", "architecture_analysis", "hard"),

    # 09_git_and_repository_management (2 ans)
    q("kb_held_48", "What HTTP status code does the GitHub Git Trees API return when a tree is successfully retrieved?", True,
      "200 OK.",
      ["09_git_and_repository_management/github_git_trees_api.md"], ["## Get a tree"],
      ["200", "tree"], "09_git_and_repository_management", "api_design", "easy"),
    q("kb_held_49", "What does the `truncated` boolean field indicate in a GitHub Git Trees API response?", True,
      "Whether the tree response was truncated because the repository exceeded GitHub's tree entry limit.",
      ["09_git_and_repository_management/github_git_trees_api.md"], ["## Get a tree"],
      ["truncated"], "09_git_and_repository_management", "api_design", "medium"),

    # 10_technical_writing (3 ans)
    q("kb_held_50", "Why does Google Technical Writing One recommend using active voice over passive voice?", True,
      "Active voice makes sentences clearer, shorter, and explicitly identifies who performs the action.",
      ["10_technical_writing/google_tech_writing_one.md"], ["## Page Summary"],
      ["active voice"], "10_technical_writing", "direct_factual", "easy"),
    q("kb_held_51", "What elements should an effective developer error message include according to Google Technical Writing?", True,
      "Clear description of what went wrong, context, and actionable steps the user can take to resolve it.",
      ["10_technical_writing/google_tech_writing_error_messages.md"], ["# Error Messages"],
      ["actionable", "error messages"], "10_technical_writing", "troubleshooting", "medium"),
    q("kb_held_52", "Why should technical documentation define terms and maintain consistent terminology?", True,
      "Choosing consistent terminology prevents reader confusion and clarifies technical concepts for the target audience.",
      ["10_technical_writing/google_tech_writing_one.md"], ["## Page Summary"],
      ["terminology"], "10_technical_writing", "conceptual", "easy"),

    # 11_business_analysis_and_project_management (4 ans)
    q("kb_held_53", "What does the Agile Manifesto say about changing requirements late in development?", True,
      "Welcome changing requirements, even late in development, to harness change for the customer's competitive advantage.",
      ["11_business_analysis_and_project_management/agile_manifesto_principles.md"], ["# Principles behind the Agile Manifesto"],
      ["Welcome changing requirements"], "11_business_analysis_and_project_management", "requirements_extraction", "easy"),
    q("kb_held_54", "What are the five formal Scrum Events defined in the 2020 Scrum Guide?", True,
      "The Sprint, Sprint Planning, Daily Scrum, Sprint Review, and Sprint Retrospective.",
      ["11_business_analysis_and_project_management/scrum_guide_2020.md"], ["## Scrum Events"],
      ["Sprint Planning", "Daily Scrum", "Sprint Review", "Sprint Retrospective"], "11_business_analysis_and_project_management", "direct_factual", "easy"),
    q("kb_held_55", "What are the three Scrum Artifacts and their corresponding Commitments?", True,
      "Product Backlog (Product Goal), Sprint Backlog (Sprint Goal), and Increment (Definition of Done).",
      ["11_business_analysis_and_project_management/scrum_guide_2020.md"], ["## Scrum Artifacts"],
      ["Product Backlog", "Sprint Backlog", "Increment", "Definition of Done"], "11_business_analysis_and_project_management", "direct_factual", "medium"),
    q("kb_held_56", "Who is accountable for maximizing the value of the product resulting from the work of the Scrum Team?", True,
      "The Product Owner.",
      ["11_business_analysis_and_project_management/scrum_guide_2020.md"], ["### Product Owner"],
      ["Product Owner", "maximizing the value"], "11_business_analysis_and_project_management", "direct_factual", "easy"),

    # 12_ai_and_machine_learning (3 ans)
    q("kb_held_57", "What two BLEU / translation benchmarks were reported in the original Transformer paper abstract?", True,
      "28.4 BLEU on WMT 2014 English-to-German and 41.8 BLEU on WMT 2014 English-to-French.",
      ["12_ai_and_machine_learning/attention_is_all_you_need_arxiv.md"], ["# Title:Attention Is All You Need"],
      ["28.4 BLEU", "41.8"], "12_ai_and_machine_learning", "direct_factual", "medium"),
    q("kb_held_58", "What does TfidfVectorizer combine in scikit-learn?", True,
      "It combines CountVectorizer and TfidfTransformer into a single estimator.",
      ["12_ai_and_machine_learning/sklearn_tfidf_feature_extraction.md"], ["# scikit-learn: Text Feature Extraction (TF-IDF)"],
      ["TfidfVectorizer", "CountVectorizer", "TfidfTransformer"], "12_ai_and_machine_learning", "technical_implementation", "easy"),
    q("kb_held_59", "How does sublinear_tf scaling affect term frequency in scikit-learn's TF-IDF?", True,
      "It replaces term frequency tf with 1 + log(tf) to dampen the effect of high-frequency terms.",
      ["12_ai_and_machine_learning/sklearn_tfidf_feature_extraction.md"], ["# scikit-learn: Text Feature Extraction (TF-IDF)"],
      ["sublinear_tf", "log"], "12_ai_and_machine_learning", "technical_implementation", "hard"),

    # 13_RAG_and_agentic_systems (4 ans)
    q("kb_held_60", "What advantage did RAG models show over parametric-only seq2seq baselines in Lewis et al. (2020)?", True,
      "RAG generates more specific, diverse, and factual language and achieves state-of-the-art on open-domain QA.",
      ["13_RAG_and_agentic_systems/lewis_rag_paper_arxiv.md"], ["# Title:Retrieval-Augmented Generation"],
      ["specific", "diverse", "factual"], "13_RAG_and_agentic_systems", "comparative", "medium"),
    q("kb_held_61", "Why are traditional collaborative filtering methods inapplicable to personalized web news recommendation according to Li et al. (2010)?", True,
      "Web services have dynamically changing pools of content, so Li et al. model recommendation as a contextual bandit problem using user and article features.",
      ["13_RAG_and_agentic_systems/li_linucb_paper_arxiv.md"], ["# Title:A Contextual-Bandit Approach"],
      ["collaborative filtering", "contextual bandit"], "13_RAG_and_agentic_systems", "conceptual", "medium"),
    q("kb_held_62", "Which mitigations does OWASP LLM01 recommend to defend against prompt injection?", True,
      "Constrain model behavior, enforce privilege control/least privilege, validate inputs/outputs, and require human approval for sensitive actions.",
      ["13_RAG_and_agentic_systems/owasp_llm_prompt_injection.md"], ["### Prevention and Mitigation Strategies"],
      ["privilege", "Prompt Injection"], "13_RAG_and_agentic_systems", "security", "medium"),
    q("kb_held_63", "How does prompt injection differ from jailbreaking according to OWASP LLM01?", True,
      "Prompt injection manipulates inputs to alter behavior or hijack instructions, whereas jailbreaking specifically aims to bypass safety/ethical guardrails.",
      ["13_RAG_and_agentic_systems/owasp_llm_prompt_injection.md"], ["### Description"],
      ["prompt injection", "jailbreaking"], "13_RAG_and_agentic_systems", "comparative", "medium"),

    # Multi-document held-out questions (5 ans)
    q("kb_held_64", "How do OWASP's SQL Injection and XSS prevention guides differ in their primary defense mechanisms?", True,
      "SQL Injection relies primarily on parameterized queries/prepared statements, while XSS relies primarily on context-aware output encoding and CSP.",
      ["06_security/owasp_sql_injection_cheatsheet.md", "06_security/owasp_xss_prevention_cheatsheet.md"],
      ["## Primary Defenses", "## Introduction"],
      ["Parameterized Queries", "output encoding"], "06_security", "multi_document", "hard"),
    q("kb_held_65", "How do Docker multi-stage builds and Kubernetes Services work together in containerized cloud deployments?", True,
      "Docker multi-stage builds produce minimal runtime container images, and Kubernetes Services expose stable network endpoints for Pods running those containers.",
      ["08_devops_and_cloud/docker_multistage_builds.md", "08_devops_and_cloud/k8s_services.md"],
      ["# Multi-stage builds", "# Service"],
      ["multi-stage", "Service", "Pods"], "08_devops_and_cloud", "multi_document", "hard"),
    q("kb_held_66", "Compare how PostgreSQL transactions and the Azure Circuit Breaker pattern handle failures.", True,
      "PostgreSQL transactions use COMMIT/ROLLBACK to keep local database writes atomic, whereas Circuit Breaker trips to block failing remote service calls.",
      ["05_database_engineering/postgres_transactions.md", "02_software_architecture/azure_circuit_breaker_pattern.md"],
      ["## 3.4. Transactions", "## Solution"],
      ["ROLLBACK", "Circuit Breaker"], "02_software_architecture", "multi_document", "hard"),
    q("kb_held_67", "How do NASA's requirements definition process and Google's Technical Writing guidelines both support unambiguous specifications?", True,
      "NASA SE 4.2 requires iterative stakeholder validation of technical requirements, while Google Technical Writing emphasizes clarity, conciseness, and consistent terminology.",
      ["01_requirements_engineering/nasa_technical_requirements.md", "10_technical_writing/google_tech_writing_one.md"],
      ["## 4.2 Technical Requirements Definition", "## Page Summary"],
      ["validated technical requirements", "clarity"], "01_requirements_engineering", "multi_document", "hard"),
    q("kb_held_68", "How does scikit-learn's TF-IDF representation relate to the dense neural retriever in Lewis et al.'s RAG paper?", True,
      "scikit-learn computes sparse TF-IDF lexical weights, whereas Lewis et al.'s RAG uses a neural dense vector index for non-parametric retrieval.",
      ["12_ai_and_machine_learning/sklearn_tfidf_feature_extraction.md", "13_RAG_and_agentic_systems/lewis_rag_paper_arxiv.md"],
      ["# scikit-learn: Text Feature Extraction (TF-IDF)", "# Title:Retrieval-Augmented Generation"],
      ["tf-idf", "non-parametric"], "13_RAG_and_agentic_systems", "multi_document", "hard"),

    # 22 Unanswerable held-out questions (diverse across categories)
    q("kb_held_69", "What is the exact maximum size in bytes of an AWS Lambda deployment zip package?", False, "Insufficient evidence in knowledge base.", [], [], [], "08_devops_and_cloud", "unanswerable", "easy"),
    q("kb_held_70", "Which Redis Cluster hash slot CRC16 polynomial is used for key sharding?", False, "Insufficient evidence in knowledge base.", [], [], [], "05_database_engineering", "unanswerable", "hard"),
    q("kb_held_71", "What is the default garbage collector algorithm in OpenJDK 21?", False, "Insufficient evidence in knowledge base.", [], [], [], "03_api_and_backend", "unanswerable", "medium"),
    q("kb_held_72", "How does Next.js App Router Partial Prerendering stream Suspense boundaries?", False, "Insufficient evidence in knowledge base.", [], [], [], "04_frontend_engineering", "unanswerable", "hard"),
    q("kb_held_73", "What exact model weights URL hosts Mistral-7B-Instruct-v0.3 on Hugging Face?", False, "Insufficient evidence in knowledge base.", [], [], [], "12_ai_and_machine_learning", "unanswerable", "easy"),
    q("kb_held_74", "Which Anthropic MCP JSON-RPC method lists available server prompts?", False, "Insufficient evidence in knowledge base.", [], [], [], "13_RAG_and_agentic_systems", "unanswerable", "medium"),
    q("kb_held_75", "What is the standard IEEE 1016-2009 viewpoint template for concurrency design?", False, "Insufficient evidence in knowledge base.", [], [], [], "02_software_architecture", "unanswerable", "hard"),
    q("kb_held_76", "Which Playwright locator strategy pierces closed Shadow DOM roots?", False, "Insufficient evidence in knowledge base.", [], [], [], "07_testing_and_quality", "unanswerable", "hard"),
    q("kb_held_77", "What GitHub REST API endpoint downloads a repository tarball archive?", False, "Insufficient evidence in knowledge base.", [], [], [], "09_git_and_repository_management", "unanswerable", "medium"),
    q("kb_held_78", "Which ISO/IEC 29148 attribute defines requirement volatility scoring?", False, "Insufficient evidence in knowledge base.", [], [], [], "01_requirements_engineering", "unanswerable", "hard"),
    q("kb_held_79", "What NIST SP 800-63B AAL3 authenticator assurance level requires hardware FIPS 140-3?", False, "Insufficient evidence in knowledge base.", [], [], [], "06_security", "unanswerable", "hard"),
    q("kb_held_80", "How is BPMN 2.0 compensation boundary event notation drawn in business process models?", False, "Insufficient evidence in knowledge base.", [], [], [], "11_business_analysis_and_project_management", "unanswerable", "medium"),
    q("kb_held_81", "Which DITA XML element defines reusable conref content blocks?", False, "Insufficient evidence in knowledge base.", [], [], [], "10_technical_writing", "unanswerable", "hard"),
    q("kb_held_82", "What gRPC HTTP/2 status code corresponds to DEADLINE_EXCEEDED?", False, "Insufficient evidence in knowledge base.", [], [], [], "03_api_and_backend", "unanswerable", "medium"),
    q("kb_held_83", "How does pgvector HNSW index ef_construction affect recall at query time?", False, "Insufficient evidence in knowledge base.", [], [], [], "05_database_engineering", "unanswerable", "hard"),
    q("kb_held_84", "What Helm v3 hook annotation deletes a job upon failure?", False, "Insufficient evidence in knowledge base.", [], [], [], "08_devops_and_cloud", "unanswerable", "medium"),
    q("kb_held_85", "Which Tailwind CSS v4 CSS-first @theme directive defines custom font families?", False, "Insufficient evidence in knowledge base.", [], [], [], "04_frontend_engineering", "unanswerable", "medium"),
    q("kb_held_86", "What is the exact ColBERTv2 MaxSim late-interaction compression bit width?", False, "Insufficient evidence in knowledge base.", [], [], [], "13_RAG_and_agentic_systems", "unanswerable", "hard"),
    q("kb_held_87", "How does AdamW decouple weight decay from adaptive gradient moment estimates?", False, "Insufficient evidence in knowledge base.", [], [], [], "12_ai_and_machine_learning", "unanswerable", "medium"),
    q("kb_held_88", "Which SonarQube quality gate metric blocks pull requests on cognitive complexity?", False, "Insufficient evidence in knowledge base.", [], [], [], "07_testing_and_quality", "unanswerable", "medium"),
    q("kb_held_89", "What OAuth 2.1 PKCE code_challenge_method deprecates plain mode?", False, "Insufficient evidence in knowledge base.", [], [], [], "06_security", "unanswerable", "medium"),
    q("kb_held_90", "Which Kanban WIP limit formula calculates Little's Law cycle time?", False, "Insufficient evidence in knowledge base.", [], [], [], "11_business_analysis_and_project_management", "unanswerable", "medium"),
]


def validate_and_save():
    doc_texts = {}
    for p in KB_DIR.rglob("*"):
        if p.is_file() and p.name not in {"SOURCE_REGISTRY.md", "INGESTION_LOG.md", "KNOWLEDGE_BASE_MANIFEST.md"}:
            rel = p.relative_to(KB_DIR).as_posix()
            doc_texts[rel] = normalize_markdown_text(p.read_text(encoding="utf-8", errors="ignore"))

    failures = []
    for name, qs in [("dev_kb", DEV_QUESTIONS), ("held_out_kb", HELD_OUT_QUESTIONS)]:
        for item in qs:
            if not item["answerable"]:
                assert not item["gold_source"] and not item["gold_evidence"]
                continue
            assert item["gold_source"] and item["gold_evidence"], f"{item['id']} missing gold"
            combined = " ".join(doc_texts.get(src, "") for src in item["gold_source"])
            for src in item["gold_source"]:
                if src not in doc_texts:
                    failures.append(f"{item['id']}: missing source {src}")
            for ev in item["gold_evidence"]:
                if normalize_markdown_text(ev) not in combined:
                    failures.append(f"{item['id']}: evidence '{ev}' not found in {item['gold_source']}")

    if failures:
        print("VALIDATION FAILURES:")
        for f in failures:
            print(" ", f)
        raise SystemExit(1)

    # Cross-split overlap check
    def tok(s):
        return set(re.findall(r"\w+", s.lower()))

    jacc_hits = 0
    for a in DEV_QUESTIONS:
        for b in HELD_OUT_QUESTIONS:
            ta, tb = tok(a["question"]), tok(b["question"])
            if len(ta & tb) / max(1, len(ta | tb)) >= 0.50:
                jacc_hits += 1
                print(f"WARN Jaccard: {a['id']} vs {b['id']}")

    ret = SemanticRetriever()
    dev_emb = ret.model.encode([x["question"] for x in DEV_QUESTIONS], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    held_emb = ret.model.encode([x["question"] for x in HELD_OUT_QUESTIONS], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    sim = np.dot(dev_emb, held_emb.T)
    max_sim = float(sim.max())
    sem_hits = int((sim >= 0.78).sum())

    print(f"Validated dev_kb ({len(DEV_QUESTIONS)}q) & held_out_kb ({len(HELD_OUT_QUESTIONS)}q) | failures=0 | jacc>=0.50: {jacc_hits} | sem>=0.78: {sem_hits} (max={max_sim:.3f})")
    for label, qs in [("dev_kb", DEV_QUESTIONS), ("held_out_kb", HELD_OUT_QUESTIONS)]:
        cats = Counter(x["category"] for x in qs)
        types = Counter(x["question_type"] for x in qs)
        print(f"  {label}: categories={len(cats)}, types={dict(types)}")

    out_dir = Path("evaluation/knowledge_base")
    (out_dir / "dev_kb.json").write_text(json.dumps({"version": "kb-v1-dev", "questions": DEV_QUESTIONS}, indent=2), encoding="utf-8")
    (out_dir / "held_out_kb.json").write_text(json.dumps({"version": "kb-v1-held-out-frozen", "questions": HELD_OUT_QUESTIONS}, indent=2), encoding="utf-8")
    print("Saved dev_kb.json and held_out_kb.json.")


if __name__ == "__main__":
    validate_and_save()
