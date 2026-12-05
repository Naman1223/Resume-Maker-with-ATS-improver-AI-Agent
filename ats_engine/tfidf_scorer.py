import math
from collections import Counter
from typing import Dict, List, Optional, Sequence
from .rule_scorer import tokenize_terms
from .schemas import TFIDFScoreBreakdown

# Built-in reference collection of diverse job descriptions used as default IDF corpus
# when an external Collection A is not supplied.
DEFAULT_JD_CORPUS: List[str] = [
    (
        "Senior AI Engineer: Build multi-agent LLM applications using Python, LangChain, "
        "LangGraph, RAG pipelines, ChromaDB, Pinecone, FastAPI, Docker, AWS, and CI/CD."
    ),
    (
        "Backend Software Engineer: Design scalable microservices and REST APIs in Python, "
        "Go, PostgreSQL, Redis, Kafka, Kubernetes, Terraform, and distributed systems."
    ),
    (
        "Machine Learning Engineer: Train and deploy deep learning and NLP models with PyTorch, "
        "TensorFlow, scikit-learn, MLflow, Spark, Airflow, Kubernetes, and GCP Vertex AI."
    ),
    (
        "Full Stack Developer: Develop web applications using TypeScript, React, Next.js, "
        "Node.js, GraphQL, PostgreSQL, Tailwind CSS, Jest, and automated testing."
    ),
    (
        "Data Scientist: Perform statistical modeling, A/B testing, causal inference, SQL queries, "
        "Python pandas analysis, scikit-learn forecasting, and executive visualization."
    ),
    (
        "Data Engineer: Build ETL and ELT pipelines with Apache Spark, dbt, Airflow, Snowflake, "
        "BigQuery, Kafka, Python, SQL, and cloud data warehouses."
    ),
    (
        "DevOps and Site Reliability Engineer: Manage Kubernetes clusters, Terraform IaC, AWS, "
        "Prometheus, Grafana, GitHub Actions, Linux, networking, and incident response."
    ),
    (
        "Frontend Engineer: Architect responsive accessible user interfaces with JavaScript, "
        "TypeScript, React, Redux, HTML5, CSS3, Webpack, and performance optimization."
    ),
    (
        "Cloud Security Engineer: Implement IAM policies, threat modeling, SIEM monitoring, "
        "vulnerability scanning, Kubernetes security, SOC2 compliance, and Python automation."
    ),
    (
        "Mobile Application Developer: Build cross-platform iOS and Android apps with Swift, "
        "Kotlin, React Native, Flutter, REST APIs, offline storage, and CI/CD pipelines."
    ),
    (
        "QA Automation Engineer: Design end-to-end test frameworks using Playwright, Selenium, "
        "Pytest, API contract testing, load testing, Jenkins, and Agile QA workflows."
    ),
    (
        "Product Manager Technical: Define product roadmap, PRDs, user stories, SQL analytics, "
        "A/B experimentation, stakeholder alignment, and cross-functional engineering delivery."
    ),
    (
        "NLP and Generative AI Specialist: Fine-tune transformers, prompt engineering, vector "
        "search, evaluation harnesses, hallucination mitigation, HuggingFace, and vLLM serving."
    ),
    (
        "Systems Software Engineer: Develop low-latency services in C++, Rust, Linux kernel "
        "networking, multithreading, memory profiling, gRPC, and performance benchmarking."
    ),
    (
        "Business Intelligence Analyst: Create dashboards in Tableau and Power BI, write complex "
        "SQL, model dimensional data, track KPIs, and present insights to leadership."
    ),
]


class TFIDFScorer:
    """
    TF-IDF cosine similarity scorer (Eq. 7) fitted on a reference collection of job descriptions:
        S_TFIDF = 100 * (v_J · v_R) / (||v_J|| ||v_R||)
    """

    def __init__(self, reference_jds: Optional[Sequence[str]] = None):
        self.doc_count: int = 0
        self.df: Counter = Counter()
        self.idf: Dict[str, float] = {}
        corpus = list(reference_jds) if reference_jds is not None else list(DEFAULT_JD_CORPUS)
        self.fit(corpus)

    def fit(self, reference_jds: Sequence[str]) -> "TFIDFScorer":
        """Compute inverse document frequency over a reference collection of job descriptions."""
        docs = [jd for jd in reference_jds if jd and jd.strip()]
        self.doc_count = len(docs)
        self.df = Counter()

        for doc in docs:
            unique_terms = set(tokenize_terms(doc, remove_stopwords=True))
            for term in unique_terms:
                self.df[term] += 1

        self.idf = {
            term: math.log((1.0 + self.doc_count) / (1.0 + freq)) + 1.0
            for term, freq in self.df.items()
        }
        return self

    def _idf_for(self, term: str) -> float:
        if term in self.idf:
            return self.idf[term]
        return math.log((1.0 + self.doc_count) / 1.0) + 1.0

    def vectorize(self, text: str) -> Dict[str, float]:
        """Convert text into a sparse TF-IDF weight vector (stop words removed)."""
        tokens = tokenize_terms(text, remove_stopwords=True)
        if not tokens:
            return {}
        tf_counts = Counter(tokens)
        total = float(len(tokens))
        return {
            term: (count / total) * self._idf_for(term)
            for term, count in tf_counts.items()
        }

    @staticmethod
    def _cosine_similarity(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
        if not vec_a or not vec_b:
            return 0.0
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0

        # Iterate over smaller vector for efficiency
        if len(vec_a) > len(vec_b):
            vec_a, vec_b = vec_b, vec_a
        dot = sum(val * vec_b.get(term, 0.0) for term, val in vec_a.items())
        return max(0.0, min(1.0, dot / (norm_a * norm_b)))

    def score(
        self,
        resume_text: str,
        jd_text: str,
        top_missing_n: int = 10,
    ) -> TFIDFScoreBreakdown:
        """Compute S_TFIDF (0-100) and identify high-weight JD terms missing from resume."""
        v_j = self.vectorize(jd_text)
        v_r = self.vectorize(resume_text)

        sim = self._cosine_similarity(v_j, v_r)
        s_tfidf = round(100.0 * sim, 4)

        sorted_jd_terms = sorted(v_j.items(), key=lambda item: (-item[1], item[0]))
        top_jd_terms = [term for term, _ in sorted_jd_terms[:top_missing_n]]
        missing_terms = [term for term, _ in sorted_jd_terms if term not in v_r][:top_missing_n]

        return TFIDFScoreBreakdown(
            score=s_tfidf,
            high_weight_missing_terms=missing_terms,
            top_jd_terms=top_jd_terms,
        )
