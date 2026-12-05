"""
Build and anonymise (resume_md, jd_text) evaluation pairs into JSON:
    [{"resume_md": "...", "jd_text": "..."}, ...]

Usage:
  1. From real consented resumes (.pdf/.md/.txt) and JDs (.txt/.md):
       python scripts/build_dataset.py --resumes-dir data/resumes --jds-dir data/jds --output data/eval_pairs.json

  2. Generate the 36-pair (12 profiles x 3 JDs) anonymised synthetic benchmark dataset:
       python scripts/build_dataset.py --synthetic --output data/eval_pairs.json
"""
import argparse
import json
import re
import sys
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ats_engine.extractor import extract_text_from_file
from ats_engine.guardrails import (
    EMAIL_REGEX,
    GITHUB_REGEX,
    LINKEDIN_REGEX,
    PHONE_REGEX,
)


def anonymise_resume_md(text: str, candidate_num: int) -> str:
    """Replace candidate name, email, phone, LinkedIn, and GitHub handles with anonymised placeholders."""
    tag = f"{candidate_num:02d}"
    anon = text.strip()
    anon = re.sub(EMAIL_REGEX, f"candidate_{tag}@anonymised.example", anon)
    anon = re.sub(PHONE_REGEX, f"+1 (555) 010-00{tag}", anon)
    anon = re.sub(LINKEDIN_REGEX, f"linkedin.com/in/candidate-{tag}", anon, flags=re.IGNORECASE)
    anon = re.sub(GITHUB_REGEX, f"github.com/candidate-{tag}", anon, flags=re.IGNORECASE)

    lines = anon.splitlines()
    for idx, line in enumerate(lines[:3]):
        stripped = line.strip()
        if not stripped:
            continue
        cleaned = re.sub(r"^[#*\s]+", "", stripped).strip()
        if cleaned.upper() not in {"SUMMARY", "OBJECTIVE", "EXPERIENCE", "EDUCATION", "SKILLS"}:
            if len(cleaned.split()) <= 5 and "@" not in cleaned and not any(ch.isdigit() for ch in cleaned):
                lines[idx] = f"# Candidate {tag}"
                break
    return "\n".join(lines).strip()


# 12 diverse candidate profiles (each paired with 3 distinct job descriptions = 36 pairs)
SYNTHETIC_PROFILES: List[Tuple[str, List[str]]] = [
    (
        """# Candidate 01
candidate_01@anonymised.example | +1 (555) 010-0001 | linkedin.com/in/candidate-01 | github.com/candidate-01 | Bengaluru, India

## Professional Summary
AI Engineer with 4 years building multi-agent workflows and retrieval systems in Python.

## Technical Skills
- Languages: Python, SQL, TypeScript
- AI & ML: LangChain, LangGraph, OpenAI, Gemini, ChromaDB, Pinecone
- Infrastructure: Docker, AWS, FastAPI, Git

## Professional Experience
### AI Engineer | Horizon Data Systems | 2022 - Present
- Built a multi-agent support triage service with LangGraph, cutting ticket handling time by 38% across 40,000 monthly requests.
- Implemented semantic document retrieval in ChromaDB, improving top-5 answer recall by 24%.

## Key Projects
### Document QA Assistant
- Created a Python and FastAPI pipeline with automated Pydantic output validation.

## Education
### B.Tech in Computer Science | National Institute of Engineering | 2018 - 2022
""",
        [
            "Senior AI Engineer\nDesign and deploy production LLM and multi-agent applications using Python, LangChain, LangGraph, RAG pipelines, ChromaDB, FastAPI, Docker, and AWS.",
            "Generative AI Backend Developer\nBuild scalable REST APIs and vector search services with Python, FastAPI, Pinecone, Docker, CI/CD, and structured LLM evaluation.",
            "Applied NLP Engineer\nDevelop retrieval-augmented generation workflows, prompt evaluation harnesses, Python services, Kubernetes deployments, and observability metrics.",
        ],
    ),
    (
        """# Candidate 02
candidate_02@anonymised.example | +1 (555) 010-0002 | linkedin.com/in/candidate-02 | github.com/candidate-02 | Austin, TX

## Professional Summary
Backend Software Engineer with 5 years developing distributed services and high-throughput APIs.

## Technical Skills
- Languages: Python, Go, SQL
- Data & Messaging: PostgreSQL, Redis, Kafka
- Cloud & DevOps: Docker, Kubernetes, AWS, Terraform

## Professional Experience
### Backend Engineer | Northstar Payments | 2021 - Present
- Engineered idempotent payment settlement APIs in Go and PostgreSQL handling 12,000 transactions per minute at 99.95% uptime.
- Reduced p99 cache lookup latency by 45% by introducing Redis read-through caching and connection pooling.

## Key Projects
### Event Stream Processor
- Developed a Kafka consumer group monitor in Python with Prometheus metrics export.

## Education
### B.S. in Software Engineering | University of Texas | 2017 - 2021
""",
        [
            "Senior Backend Engineer\nArchitect distributed microservices and REST APIs in Go and Python backed by PostgreSQL, Redis, Kafka, Kubernetes, and AWS.",
            "Platform Systems Engineer\nScale payment and ledger infrastructure using Go, PostgreSQL, Terraform, Docker, Kubernetes, and gRPC service contracts.",
            "Distributed Systems Developer\nBuild fault-tolerant event-driven services with Kafka, Redis, Python, microservices architecture, and automated observability.",
        ],
    ),
    (
        """# Candidate 03
candidate_03@anonymised.example | +1 (555) 010-0003 | linkedin.com/in/candidate-03 | github.com/candidate-03 | Seattle, WA

## Professional Summary
Machine Learning Engineer focused on training, evaluating, and serving NLP and tabular models.

## Technical Skills
- Languages: Python, SQL, Bash
- ML Frameworks: PyTorch, scikit-learn, HuggingFace, MLflow
- Data & Cloud: Spark, Airflow, GCP, Docker

## Professional Experience
### ML Engineer | Cascade Retail Analytics | 2021 - Present
- Trained demand forecasting ensembles with scikit-learn and PyTorch, lowering inventory stockouts by 19% across 180 stores.
- Automated weekly retraining DAGs in Airflow and tracked experiment artifacts with MLflow.

## Key Projects
### Text Classification Pipeline
- Fine-tuned transformer encoders in PyTorch and packaged batch inference containers with Docker.

## Education
### M.S. in Data Science | Pacific Tech University | 2019 - 2021
""",
        [
            "Machine Learning Engineer\nDevelop and deploy deep learning and NLP models using PyTorch, HuggingFace, scikit-learn, MLflow, Airflow, Docker, and GCP.",
            "MLOps Platform Engineer\nStandardize model training pipelines, feature stores, experiment tracking with MLflow, Kubernetes serving, Spark, and CI/CD automation.",
            "Applied Scientist - Forecasting\nBuild large-scale time-series and tabular ML models in Python, PyTorch, scikit-learn, SQL, and Apache Spark.",
        ],
    ),
    (
        """# Candidate 04
candidate_04@anonymised.example | +1 (555) 010-0004 | linkedin.com/in/candidate-04 | github.com/candidate-04 | Toronto, Canada

## Professional Summary
Full Stack Developer with 4 years building SaaS web applications with React and Node.js.

## Technical Skills
- Frontend: TypeScript, React, Next.js, Tailwind CSS, HTML5, CSS3
- Backend: Node.js, Express, GraphQL, PostgreSQL
- Testing & Tools: Jest, Playwright, Docker, Git

## Professional Experience
### Full Stack Developer | Maple Cloud Workspace | 2022 - Present
- Built collaborative dashboard views in React and TypeScript, reducing client bundle size by 31% and improving First Contentful Paint.
- Implemented GraphQL resolvers in Node.js backed by PostgreSQL with role-based access control.

## Key Projects
### Issue Tracker Web App
- Created a Next.js and PostgreSQL issue tracker with Playwright end-to-end test coverage.

## Education
### B.Sc. in Computer Science | Ontario Metro University | 2018 - 2022
""",
        [
            "Senior Full Stack Engineer\nBuild end-to-end web products using TypeScript, React, Next.js, Node.js, GraphQL, PostgreSQL, Jest, and Playwright.",
            "Frontend Platform Engineer\nArchitect accessible React and TypeScript component libraries, optimize Next.js rendering, and maintain Tailwind CSS design systems.",
            "Web Application Engineer\nDeliver customer-facing SaaS features across React, Node.js, Express, REST and GraphQL APIs, Docker, and automated testing.",
        ],
    ),
    (
        """# Candidate 05
candidate_05@anonymised.example | +1 (555) 010-0005 | linkedin.com/in/candidate-05 | github.com/candidate-05 | Chicago, IL

## Professional Summary
Data Scientist specializing in experimentation, predictive modeling, and product analytics.

## Technical Skills
- Languages: Python, SQL, R
- Libraries: pandas, NumPy, scikit-learn, SciPy, Matplotlib
- BI & Cloud: BigQuery, Tableau, Git

## Professional Experience
### Data Scientist | Lakefront FinTech | 2021 - Present
- Designed and analyzed 35+ A/B experiments in SQL and Python, lifting checkout conversion by 6.4%.
- Built churn propensity models using scikit-learn and pandas, enabling targeted retention campaigns saving $420K annually.

## Key Projects
### Customer Lifetime Value Estimator
- Developed cohort retention and LTV forecasting notebooks in Python and BigQuery.

## Education
### M.S. in Statistics | Midwest State University | 2019 - 2021
""",
        [
            "Senior Data Scientist\nLead statistical modeling, A/B experimentation, causal inference, Python pandas/scikit-learn analysis, and BigQuery SQL insights.",
            "Product Analytics Data Scientist\nPartner with product teams to design experiments, model user retention in Python and SQL, and build executive Tableau dashboards.",
            "Quantitative Risk Analyst\nDevelop predictive credit and churn models using scikit-learn, SciPy, NumPy, SQL, and reproducible validation reports.",
        ],
    ),
    (
        """# Candidate 06
candidate_06@anonymised.example | +1 (555) 010-0006 | linkedin.com/in/candidate-06 | github.com/candidate-06 | Pune, India

## Professional Summary
Data Engineer with 4+ years designing batch and streaming ELT pipelines on cloud warehouses.

## Technical Skills
- Languages: Python, SQL, Scala
- Data Stack: Apache Spark, dbt, Airflow, Snowflake, BigQuery, Kafka
- Cloud: AWS, Docker, GitHub Actions

## Professional Experience
### Data Engineer | Deccan Logistics Tech | 2021 - Present
- Migrated legacy nightly ETL scripts to dbt and Snowflake, cutting warehouse compute cost by 29% and pipeline runtime from 4 hours to 48 minutes.
- Built PySpark ingestion jobs orchestrated by Airflow processing 1.2 TB of daily telemetry events.

## Key Projects
### Streaming CDC Warehouse Loader
- Implemented a Kafka-to-BigQuery ingestion prototype with schema drift checks in Python.

## Education
### B.E. in Information Technology | Western Engineering College | 2017 - 2021
""",
        [
            "Senior Data Engineer\nBuild reliable ELT pipelines using Python, SQL, dbt, Airflow, Apache Spark, Snowflake, and AWS with automated data quality checks.",
            "Analytics Engineer\nModel dimensional warehouse tables in dbt and BigQuery, optimize SQL transformations, and enforce CI/CD testing with GitHub Actions.",
            "Streaming Data Platform Engineer\nDesign real-time ingestion architectures using Kafka, PySpark, Airflow, Snowflake, and containerized Python microservices.",
        ],
    ),
    (
        """# Candidate 07
candidate_07@anonymised.example | +1 (555) 010-0007 | linkedin.com/in/candidate-07 | github.com/candidate-07 | London, UK

## Professional Summary
Site Reliability and DevOps Engineer experienced in Kubernetes operations, IaC, and observability.

## Technical Skills
- Cloud & IaC: AWS, Terraform, Ansible, Linux
- Containers & CI/CD: Kubernetes, Docker, GitHub Actions, Jenkins
- Monitoring & Scripting: Prometheus, Grafana, Python, Bash

## Professional Experience
### Site Reliability Engineer | Thames Cloud Services | 2021 - Present
- Managed multi-region AWS EKS Kubernetes clusters with Terraform, reducing deployment rollback frequency by 52%.
- Built Prometheus and Grafana SLO alerting dashboards covering 65 production microservices.

## Key Projects
### Self-Service Terraform Modules
- Authored reusable Terraform VPC and EKS modules validated in GitHub Actions pipelines.

## Education
### B.Sc. in Computer Systems | London Tech Institute | 2018 - 2021
""",
        [
            "Senior DevOps / SRE Engineer\nManage production Kubernetes clusters, Terraform infrastructure-as-code, AWS networking, Prometheus, Grafana, and GitHub Actions CI/CD.",
            "Cloud Infrastructure Engineer\nAutomate multi-account AWS provisioning with Terraform, Ansible, Linux hardening, Docker, and Python operational tooling.",
            "Platform Reliability Engineer\nImprove service availability, incident response, SLO monitoring with Prometheus and Grafana, and zero-downtime Kubernetes rollouts.",
        ],
    ),
    (
        """# Candidate 08
candidate_08@anonymised.example | +1 (555) 010-0008 | linkedin.com/in/candidate-08 | github.com/candidate-08 | Berlin, Germany

## Professional Summary
Frontend Engineer focused on fast, accessible TypeScript and React web interfaces.

## Technical Skills
- Languages: TypeScript, JavaScript, HTML5, CSS3
- Frameworks & State: React, Redux, Next.js, Tailwind CSS
- Tooling & Testing: Jest, Cypress, Webpack, Git

## Professional Experience
### Frontend Engineer | Spree Commerce Labs | 2022 - Present
- Rebuilt storefront checkout flows in React and TypeScript, increasing mobile checkout completion by 11%.
- Introduced automated Cypress regression suites and accessibility audits across 40+ UI components.

## Key Projects
### Component Design System
- Published a versioned React and Tailwind CSS component library with Storybook documentation.

## Education
### B.Sc. in Media Informatics | Berlin Applied University | 2018 - 2022
""",
        [
            "Senior Frontend Engineer\nArchitect responsive, accessible web applications using TypeScript, React, Redux, Next.js, HTML5, CSS3, and Jest.",
            "UI Platform Engineer\nLead frontend performance optimization, Webpack bundling, Tailwind CSS design tokens, and Cypress end-to-end test automation.",
            "React Product Engineer\nCollaborate with designers and backend teams to ship interactive React and TypeScript dashboards with high Lighthouse scores.",
        ],
    ),
    (
        """# Candidate 09
candidate_09@anonymised.example | +1 (555) 010-0009 | linkedin.com/in/candidate-09 | github.com/candidate-09 | Boston, MA

## Professional Summary
Cloud Security Engineer specializing in AWS IAM, vulnerability management, and security automation.

## Technical Skills
- Security: IAM, Threat Modeling, Vulnerability Scanning, SOC2, Splunk
- Cloud & Containers: AWS, Kubernetes, Docker, Linux
- Scripting: Python, Bash, Terraform

## Professional Experience
### Cloud Security Engineer | Harbor Health Tech | 2021 - Present
- Automated AWS IAM least-privilege policy audits in Python, remediating 140+ overly permissive roles.
- Integrated container vulnerability scanning into CI/CD pipelines, reducing critical CVE exposure window by 60%.

## Key Projects
### Cloud Posture Scanner
- Built a Python and AWS SDK compliance checker reporting CIS benchmark drift to Splunk.

## Education
### B.S. in Cybersecurity | New England Tech College | 2017 - 2021
""",
        [
            "Senior Cloud Security Engineer\nImplement AWS IAM governance, threat modeling, Kubernetes security controls, SOC2 compliance automation, Splunk SIEM, and Python tooling.",
            "Application & Infrastructure Security Engineer\nEmbed automated vulnerability scanning in CI/CD, harden Docker and Linux hosts, and review Terraform infrastructure changes.",
            "Security Automation Engineer\nDevelop Python security guardrails, cloud posture monitoring, incident playbooks, and least-privilege access policies.",
        ],
    ),
    (
        """# Candidate 10
candidate_10@anonymised.example | +1 (555) 010-0010 | linkedin.com/in/candidate-10 | github.com/candidate-10 | San Diego, CA

## Professional Summary
Mobile Application Developer building native and cross-platform iOS/Android applications.

## Technical Skills
- Mobile: Swift, Kotlin, React Native, Flutter
- Backend Integration: REST APIs, GraphQL, SQLite
- Delivery: GitHub Actions, CI/CD, Jest

## Professional Experience
### Mobile Engineer | Coastal Mobility | 2021 - Present
- Shipped offline-first rider tracking features in Kotlin and Swift, maintaining a 99.7% crash-free session rate across 250,000 monthly active users.
- Cut app release cycle from 2 weeks to 3 days using automated CI/CD build pipelines.

## Key Projects
### Transit Companion App
- Built a cross-platform React Native and SQLite transit planner consuming live REST APIs.

## Education
### B.S. in Computer Engineering | Southern Coast University | 2017 - 2021
""",
        [
            "Senior Mobile Application Engineer\nBuild high-reliability iOS and Android apps using Swift, Kotlin, React Native, offline SQLite caching, REST APIs, and CI/CD pipelines.",
            "Cross-Platform Mobile Developer\nDevelop React Native and Flutter mobile experiences with GraphQL integration, Jest unit tests, and automated store releases.",
            "Android & iOS Client Engineer\nOptimize mobile startup latency, crash-free reliability, local persistence, and background telemetry synchronization.",
        ],
    ),
    (
        """# Candidate 11
candidate_11@anonymised.example | +1 (555) 010-0011 | linkedin.com/in/candidate-11 | github.com/candidate-11 | Hyderabad, India

## Professional Summary
QA Automation Engineer experienced in API contract testing, UI automation, and CI test pipelines.

## Technical Skills
- Automation: Playwright, Selenium, Pytest, Jest
- Languages & APIs: Python, TypeScript, SQL, REST
- CI/CD & Tools: Jenkins, GitHub Actions, Docker, Git

## Professional Experience
### QA Automation Engineer | Cyberabad FinServ | 2021 - Present
- Built a Pytest and Playwright end-to-end suite covering 320 critical user journeys, reducing manual regression time by 70%.
- Added automated REST API schema validation in Jenkins pipelines, catching breaking contract changes before staging deploy.

## Key Projects
### Parallel Test Runner
- Containerized Selenium Grid test runners in Docker to cut suite execution time from 55 minutes to 14 minutes.

## Education
### B.Tech in Electronics & Computer Science | Deccan Technological Institute | 2017 - 2021
""",
        [
            "Senior QA Automation Engineer\nArchitect end-to-end UI and API test frameworks with Playwright, Selenium, Pytest, Python, TypeScript, Docker, and Jenkins CI/CD.",
            "Software Development Engineer in Test (SDET)\nBuild contract, regression, and load testing harnesses for REST microservices using Pytest, Jest, SQL verification, and GitHub Actions.",
            "Quality Engineering Lead\nScale automated release gates, reduce flaky tests in Dockerized CI runners, and partner with Agile engineering squads.",
        ],
    ),
    (
        """# Candidate 12
candidate_12@anonymised.example | +1 (555) 010-0012 | linkedin.com/in/candidate-12 | github.com/candidate-12 | Denver, CO

## Professional Summary
Systems Software Engineer focused on low-latency C++ and Rust networking services.

## Technical Skills
- Languages: C++, Rust, Python, Bash
- Systems: Linux, gRPC, Multithreading, TCP/IP Networking
- Tooling: Docker, CMake, Git, Prometheus

## Professional Experience
### Systems Engineer | Peak Telemetry Corp | 2021 - Present
- Rewrote packet ingestion workers in C++ and Rust, reducing tail p99 processing latency by 41% under 80,000 messages per second load.
- Profiled lock contention and memory allocations on Linux, cutting peak RSS memory usage by 33%.

## Key Projects
### High-Throughput gRPC Broker
- Implemented an asynchronous Rust gRPC message broker with Prometheus latency histograms.

## Education
### B.S. in Computer Science | Rocky Mountain University | 2017 - 2021
""",
        [
            "Senior Systems Software Engineer\nDevelop low-latency backend services in C++ and Rust on Linux with multithreading, gRPC, memory profiling, and performance benchmarking.",
            "Network Infrastructure Engineer\nBuild high-throughput packet processing and TCP/IP telemetry services in C++, Rust, Python, Docker, and Prometheus.",
            "Core Runtime Engineer\nOptimize concurrency, lock-free queues, memory footprint, and p99 tail latency in mission-critical C++ and Linux applications.",
        ],
    ),
]


def build_synthetic_pairs() -> List[dict]:
    """Return 36 anonymised synthetic (resume_md, jd_text) pairs (12 profiles x 3 JDs)."""
    pairs: List[dict] = []
    for resume_md, jds in SYNTHETIC_PROFILES:
        for jd in jds:
            pairs.append({
                "resume_md": resume_md.strip(),
                "jd_text": jd.strip(),
            })
    return pairs


def build_from_directories(
    resumes_dir: str,
    jds_dir: str,
    jds_per_resume: int = 3,
) -> List[dict]:
    """Extract, anonymise, and pair real resume files (.pdf/.md/.txt) with JD files (.txt/.md)."""
    resumes_path = Path(resumes_dir)
    jds_path = Path(jds_dir)
    if not resumes_path.exists() or not resumes_path.is_dir():
        raise FileNotFoundError(
            f"Resumes directory does not exist: '{resumes_dir}'. "
            "Create it and add 10-20 consented resumes (.pdf, .md, or .txt), "
            "or run with --synthetic to use the built-in 36-pair benchmark dataset."
        )
    if not jds_path.exists() or not jds_path.is_dir():
        raise FileNotFoundError(
            f"Job descriptions directory does not exist: '{jds_dir}'. "
            "Create it and add job description files (.txt or .md)."
        )

    resume_files = sorted(
        p for p in resumes_path.iterdir()
        if p.is_file() and p.suffix.lower() in {".pdf", ".md", ".txt"}
    )
    jd_files = sorted(
        p for p in jds_path.iterdir()
        if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    if not resume_files:
        raise FileNotFoundError(
            f"No .pdf, .md, or .txt resumes found in '{resumes_dir}'. "
            "Add your consented resume files there, or use --synthetic."
        )
    if len(jd_files) < jds_per_resume:
        raise ValueError(
            f"Need at least {jds_per_resume} JD files (.txt or .md) in '{jds_dir}', found {len(jd_files)}."
        )

    jd_texts = [p.read_text(encoding="utf-8").strip() for p in jd_files]
    pairs: List[dict] = []
    for idx, r_path in enumerate(resume_files, start=1):
        raw_md = extract_text_from_file(str(r_path))
        anon_md = anonymise_resume_md(raw_md, idx)
        for offset in range(jds_per_resume):
            jd_idx = ((idx - 1) * jds_per_resume + offset) % len(jd_texts)
            pairs.append({
                "resume_md": anon_md,
                "jd_text": jd_texts[jd_idx],
            })
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Build anonymised resume/JD pairs JSON dataset")
    parser.add_argument("--synthetic", action="store_true", help="Generate 36 synthetic anonymised pairs")
    parser.add_argument("--resumes-dir", type=str, help="Directory of consented resumes (.pdf/.md/.txt)")
    parser.add_argument("--jds-dir", type=str, help="Directory of job descriptions (.txt/.md)")
    parser.add_argument("--jds-per-resume", type=int, default=3, help="Number of JDs paired per resume")
    parser.add_argument("--output", type=str, default="data/eval_pairs.json", help="Output JSON path")
    args = parser.parse_args()

    if args.synthetic:
        pairs = build_synthetic_pairs()
    elif args.resumes_dir and args.jds_dir:
        try:
            pairs = build_from_directories(args.resumes_dir, args.jds_dir, jds_per_resume=args.jds_per_resume)
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(f"Error: {exc}")
    else:
        raise SystemExit("Pass --synthetic or both --resumes-dir and --jds-dir.")

    out_file = Path(args.output)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(pairs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(pairs)} pairs to {out_file}")


if __name__ == "__main__":
    main()
