import re
import difflib
from typing import Dict, List, Set, Tuple
from .rule_scorer import extract_job_title, tokenize_terms
from .schemas import GuardCheckResult


EMAIL_REGEX = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
PHONE_REGEX = r'(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
URL_REGEX = r'https?://(?:www\.)?[a-zA-Z0-9./\-_#]+'
LINKEDIN_REGEX = r'(?:https?://)?(?:www\.)?linkedin\.com/in/[a-zA-Z0-9_\-]+'
GITHUB_REGEX = r'(?:https?://)?(?:www\.)?github\.com/[a-zA-Z0-9_\-]+'

GENERIC_SOFT_SKILLS: Set[str] = {
    "adaptability", "agile", "analytical", "attention to detail", "coaching",
    "collaboration", "collaborative", "communication", "communications",
    "critical thinking", "cross functional", "cross-functional", "decision making",
    "detail oriented", "detail-oriented", "empathy", "flexibility", "initiative",
    "interpersonal", "leadership", "mentoring", "mentorship", "multitasking",
    "negotiation", "organization", "organizational", "ownership", "presentation",
    "proactive", "problem solving", "problem-solving", "project management",
    "scrum", "self motivated", "self-motivated", "stakeholder management",
    "strategic", "strategic thinking", "teamwork", "time management",
    "verbal communication", "written communication",
}

# Known hard technical skills / tools (lowercased) to ensure lowercase mentions are tracked
KNOWN_TECH_TERMS: Set[str] = {
    "python", "java", "javascript", "typescript", "golang", "rust", "c++", "c#",
    "ruby", "php", "swift", "kotlin", "scala", "sql", "nosql", "graphql", "grpc",
    "rest", "restful", "html", "html5", "css", "css3", "bash", "powershell",
    "langchain", "langgraph", "llamaindex", "autogen", "crewai", "pytorch",
    "tensorflow", "keras", "scikit-learn", "sklearn", "pandas", "numpy", "scipy",
    "matplotlib", "seaborn", "huggingface", "transformers", "vllm", "openai",
    "gemini", "anthropic", "claude", "rag", "llm", "llms", "nlp", "mlflow",
    "fastapi", "django", "flask", "spring", "react", "next.js", "nextjs",
    "node.js", "nodejs", "angular", "vue", "redux", "tailwind", "express",
    "docker", "kubernetes", "k8s", "terraform", "ansible", "jenkins", "ci/cd",
    "github actions", "gitlab", "aws", "gcp", "azure", "vertex ai", "sagemaker",
    "chromadb", "pinecone", "faiss", "milvus", "weaviate", "qdrant", "pgvector",
    "postgresql", "postgres", "mysql", "sqlite", "mongodb", "redis", "kafka",
    "spark", "pyspark", "airflow", "dbt", "snowflake", "bigquery", "redshift",
    "linux", "git", "prometheus", "grafana", "datadog", "splunk", "tableau",
    "power bi", "looker", "pytest", "selenium", "playwright", "jest", "cypress",
    "reportlab", "pymupdf", "pymupdf4llm", "pydantic", "asyncio", "microservices",
}

_SECTION_AND_BOILERPLATE_IGNORE: Set[str] = {
    "summary", "professional summary", "objective", "experience",
    "professional experience", "work experience", "skills", "technical skills",
    "projects", "key projects", "key projects & portfolio", "portfolio",
    "education", "education & certifications", "certifications", "contact",
    "present", "current", "remote", "hybrid", "india", "usa", "uk",
    "ats", "x-y-z", "xyz", "languages", "ai frameworks", "cloud & data",
    "frameworks", "tools", "cloud", "data", "databases", "database",
}

_DEGREE_REGEX = re.compile(
    r"\b(?:b\.?tech|m\.?tech|b\.?e\.?|m\.?e\.?|b\.?s\.?c?|m\.?s\.?c?|b\.?a\.?|m\.?a\.?|"
    r"m\.?b\.?a\.?|ph\.?d\.?|bachelor(?:'s)?|master(?:'s)?|doctorate|"
    r"aws certified(?:\s+[a-z0-9-]+){0,3}|cka|ckad|pmp|cissp)\b",
    re.IGNORECASE,
)

_NUMBER_YEAR_REGEX = re.compile(
    r"(?:\$\s?\d+(?:,\d{3})*(?:\.\d+)?[kKmMbB]?|\b\d+(?:,\d{3})*(?:\.\d+)?%|\b\d+(?:,\d{3})*\+?x?\b)"
)

_CAMEL_OR_ACRONYM_REGEX = re.compile(
    r"\b(?:[A-Z]{2,8}|[A-Z][a-z]+[A-Z][a-zA-Z0-9]*|[A-Za-z]+\.(?:js|py|net))\b"
)


def _normalize_entity(entity: str) -> str:
    text = re.sub(r"[*_`#]", "", entity).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(".,;:!?()[]{}\"'")


def _canonical_entity(entity: str) -> str:
    norm = _normalize_entity(entity)
    # Remove commas in numbers and trailing '+' on counts (e.g., 50,000 -> 50000, 4+ -> 4)
    norm = re.sub(r"(?<=\d),(?=\d)", "", norm)
    norm = re.sub(r"^(\d+(?:\.\d+)?)\+$", r"\1", norm)
    return re.sub(r"[\s./_-]+", "", norm)


def _word_order_key(entity: str) -> Tuple[str, ...]:
    words = re.findall(r"[a-z0-9+#]+", _normalize_entity(entity))
    return tuple(sorted(words))


def extract_entities(text: str) -> Set[str]:
    """
    Extract entities E(text) across skills, tools, employers, degrees, numbers, and years
    for Eq. (8).
    """
    entities: Set[str] = set()
    if not text:
        return entities

    # Strip contact URLs/emails/phones before number extraction to avoid noise,
    # while still keeping normalized email/domain anchors separately if needed
    text_no_urls = re.sub(URL_REGEX, " ", text)
    text_no_urls = re.sub(EMAIL_REGEX, " ", text_no_urls)
    text_no_urls = re.sub(PHONE_REGEX, " ", text_no_urls)

    # 1. Numbers & years (ignore single-digit list markers and trivial '1'/'0' unless % or $)
    for match in _NUMBER_YEAR_REGEX.findall(text_no_urls):
        norm = _normalize_entity(match).replace(" ", "")
        digits_only = re.sub(r"[^\d]", "", norm)
        if not digits_only:
            continue
        if len(digits_only) == 1 and "%" not in norm and "$" not in norm and "+" not in norm and "x" not in norm:
            continue
        entities.add(norm)

    # 2. Degrees & certifications
    for match in _DEGREE_REGEX.findall(text):
        norm = _normalize_entity(match)
        if norm:
            entities.add(norm)

    # 3. Employers / Organizations from structured subheadings (### Role | Company | Dates)
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("### "):
            parts = [p.strip() for p in stripped[4:].split("|")]
            if len(parts) >= 2:
                # Middle part(s) typically hold organization / institution
                for part in parts[1:]:
                    # Skip pure date ranges like "2022 - Present"
                    if re.fullmatch(r"[\d\s\-–—presentcurrent]+", part, re.IGNORECASE):
                        continue
                    norm = _normalize_entity(part)
                    if norm and norm not in _SECTION_AND_BOILERPLATE_IGNORE:
                        entities.add(norm)

        # 4. Explicit comma/pipe-separated items inside Skills lines
        if ":" in stripped and (
            stripped.startswith(("-", "*", "•"))
            or any(k in stripped.lower() for k in ("skills", "languages", "frameworks", "tools", "cloud", "technologies", "stack"))
        ):
            _, rhs = stripped.split(":", 1)
            for item in re.split(r"[,|/]", rhs):
                norm = _normalize_entity(item)
                if norm and len(norm) >= 2 and norm not in _SECTION_AND_BOILERPLATE_IGNORE:
                    entities.add(norm)

    # 5. Curated technical skills/tools anywhere in text (word-boundary scan)
    lower_text = text.lower()
    for term in KNOWN_TECH_TERMS:
        escaped = re.escape(term)
        if re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", lower_text):
            entities.add(term)

    # 6. CamelCase, dotted tech, and uppercase acronyms
    for match in _CAMEL_OR_ACRONYM_REGEX.findall(text_no_urls):
        norm = _normalize_entity(match)
        if norm and norm not in _SECTION_AND_BOILERPLATE_IGNORE and norm not in GENERIC_SOFT_SKILLS:
            entities.add(norm)

    return {e for e in entities if e and e not in _SECTION_AND_BOILERPLATE_IGNORE}


def _is_entity_supported(
    candidate: str,
    orig_entities: Set[str],
    orig_canon: Set[str],
    orig_word_orders: Set[Tuple[str, ...]],
    orig_text_lower: str,
) -> bool:
    """Match candidate entity against original entities ignoring word order and minor spelling diffs."""
    norm = _normalize_entity(candidate)
    if norm in orig_entities:
        return True

    canon = _canonical_entity(norm)
    if canon and canon in orig_canon:
        return True

    wo = _word_order_key(norm)
    if wo and len(wo) >= 2 and wo in orig_word_orders:
        return True

    # Direct word-boundary presence in original text (handles multi-word orgs/skills in prose)
    if re.search(rf"(?<![a-z0-9]){re.escape(norm)}(?![a-z0-9])", orig_text_lower):
        return True

    # Small spelling variation check for non-numeric tokens of length >= 5
    if not any(ch.isdigit() for ch in norm) and len(norm) >= 5:
        for orig_ent in orig_entities:
            if any(ch.isdigit() for ch in orig_ent) or len(orig_ent) < 5:
                continue
            if difflib.SequenceMatcher(None, norm, orig_ent).ratio() >= 0.88:
                return True

    return False


def check_truthfulness_guard(
    original_md: str,
    rewritten_md: str,
    job_description: str = "",
) -> GuardCheckResult:
    r"""
    Compute U(R', R) = |E(R') \ E(R)| (Eq. 8), excluding generic soft skills
    and the target job title.
    """
    orig_entities = extract_entities(original_md)
    rewritten_entities = extract_entities(rewritten_md)

    # Build exclusion set: generic soft skills + target job title tokens/phrases
    allowlist: Set[str] = set(GENERIC_SOFT_SKILLS)
    if job_description:
        jd_title = extract_job_title(job_description)
        if jd_title:
            allowlist.add(_normalize_entity(jd_title))
            for tok in tokenize_terms(jd_title, remove_stopwords=True):
                allowlist.add(tok)

    # Also allow candidate contact name tokens
    orig_contacts = extract_contact_info(original_md)
    if orig_contacts.get("candidate_name"):
        allowlist.add(_normalize_entity(orig_contacts["candidate_name"]))

    orig_canon = {_canonical_entity(e) for e in orig_entities}
    orig_word_orders = {_word_order_key(e) for e in orig_entities}
    orig_text_lower = original_md.lower()

    unsupported: List[str] = []
    for ent in sorted(rewritten_entities):
        norm = _normalize_entity(ent)
        if norm in allowlist or _canonical_entity(norm) in {_canonical_entity(a) for a in allowlist}:
            continue
        if not _is_entity_supported(norm, orig_entities, orig_canon, orig_word_orders, orig_text_lower):
            unsupported.append(ent)

    warnings = [f"Unsupported claim detected: '{item}'" for item in unsupported]

    return GuardCheckResult(
        unsupported_count=len(unsupported),
        unsupported_claims=unsupported,
        original_entities=sorted(orig_entities),
        rewritten_entities=sorted(rewritten_entities),
        warnings=warnings,
    )


def extract_contact_info(text: str) -> Dict[str, List[str]]:
    """Extract contact information anchors from resume text."""
    emails = list(set(re.findall(EMAIL_REGEX, text)))
    phones = list(set(re.findall(PHONE_REGEX, text)))
    linkedin = list(set(re.findall(LINKEDIN_REGEX, text, re.IGNORECASE)))
    github = list(set(re.findall(GITHUB_REGEX, text, re.IGNORECASE)))
    
    # Extract likely candidate name from top 3 non-empty lines
    lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
    candidate_name = ""
    for line in lines[:3]:
        cleaned = re.sub(r'[*#_]', '', line).strip()
        # Avoid section headers
        if cleaned.upper() not in ["OBJECTIVE", "SUMMARY", "EXPERIENCE", "EDUCATION", "SKILLS"]:
            if len(cleaned.split()) <= 4 and not re.search(r'[@\d]', cleaned):
                candidate_name = cleaned
                break
                
    return {
        "candidate_name": candidate_name,
        "emails": emails,
        "phones": phones,
        "linkedin": linkedin,
        "github": github,
    }


def extract_text_from_llm_content(raw_content: object) -> str:
    """Normalize LangChain AIMessage.content (str or Gemini 3.x list of blocks) to str."""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") != "thinking" and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts).strip()
    return str(raw_content)


def clean_markdown_fences(text: object) -> str:
    """Strip code fences (e.g., ```markdown ... ```) and conversational preamble."""
    content = extract_text_from_llm_content(text).strip()
    
    # Strip markdown code blocks if wrapped
    fence_pattern = r'^```(?:markdown)?\s*\n([\s\S]*?)\n```$'
    match = re.search(fence_pattern, content, re.IGNORECASE)
    if match:
        content = match.group(1).strip()
    else:
        # Also handle lines that start with ```markdown or end with ```
        lines = content.split("\n")
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        content = "\n".join(lines).strip()
        
    # Strip conversational LLM greetings at start (e.g., "Here is the rewritten resume:")
    lines = content.split("\n")
    if lines and len(lines) > 1:
        first_line = lines[0].strip().lower()
        if any(first_line.startswith(p) for p in [
            "here is the", "here's the", "certainly", "below is the", "revised resume:"
        ]):
            lines = lines[1:]
            content = "\n".join(lines).strip()
            
    return content


def verify_and_heal_resume(original_md: str, rewritten_md: str) -> Tuple[str, List[str]]:
    """
    Validate rewritten resume against original to prevent hallucination / information loss.
    Heals any missing contact data and returns (cleaned_content, warning_list).
    """
    cleaned = clean_markdown_fences(rewritten_md)
    warnings = []
    
    original_contacts = extract_contact_info(original_md)
    rewritten_contacts = extract_contact_info(cleaned)
    
    # Check emails
    missing_emails = [e for e in original_contacts["emails"] if e not in cleaned]
    if missing_emails:
        warnings.append(f"Restored missing email: {missing_emails[0]}")
        # Inject restored email near top of resume if header exists
        lines = cleaned.split("\n")
        insert_idx = 1 if len(lines) > 1 else 0
        lines.insert(insert_idx, f"Email: {missing_emails[0]}")
        cleaned = "\n".join(lines)
        
    # Check phone
    missing_phones = [p for p in original_contacts["phones"] if p not in cleaned]
    if missing_phones:
        warnings.append(f"Detected missing phone number: {missing_phones[0]}")
        
    # Check LinkedIn
    missing_linkedin = [l for l in original_contacts["linkedin"] if l not in cleaned]
    if missing_linkedin:
        warnings.append(f"Detected missing LinkedIn profile: {missing_linkedin[0]}")
        
    # Check GitHub
    missing_github = [g for g in original_contacts["github"] if g not in cleaned]
    if missing_github:
        warnings.append(f"Detected missing GitHub profile: {missing_github[0]}")

    # Check essential section preservation
    for sec in ["EXPERIENCE", "EDUCATION", "SKILLS"]:
        if sec in original_md.upper() and sec not in cleaned.upper():
            warnings.append(f"CRITICAL WARNING: Original section '{sec}' appears to be missing in rewritten resume!")
            
    return cleaned, warnings


def compute_resume_diff_stats(original_text: str, updated_text: str) -> Dict[str, any]:
    """Calculate diff metrics between original and improved resume."""
    orig_words = set(re.findall(r'\b[a-zA-Z0-9_\-+#]{3,}\b', original_text.lower()))
    updated_words = set(re.findall(r'\b[a-zA-Z0-9_\-+#]{3,}\b', updated_text.lower()))
    
    added_terms = updated_words - orig_words
    removed_terms = orig_words - updated_words
    
    orig_lines = original_text.splitlines()
    updated_lines = updated_text.splitlines()
    
    diff = list(difflib.unified_diff(orig_lines, updated_lines, lineterm=""))
    added_lines_count = sum(1 for line in diff if line.startswith("+") and not line.startswith("+++"))
    removed_lines_count = sum(1 for line in diff if line.startswith("-") and not line.startswith("---"))
    
    return {
        "words_before": len(original_text.split()),
        "words_after": len(updated_text.split()),
        "added_terms_count": len(added_terms),
        "sample_added_terms": sorted(list(added_terms))[:15],
        "lines_modified": added_lines_count + removed_lines_count,
    }
