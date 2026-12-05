import re
from collections import Counter
from typing import Dict, List, Set, Tuple
from .schemas import RuleScoreBreakdown

# Standard English stop words plus ultra-generic JD filler terms
STOP_WORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "yourself", "yourselves",
    # Generic JD boilerplate words
    "ability", "able", "across", "also", "apply", "candidate", "candidates", "company",
    "day", "days", "degree", "demonstrated", "description", "duties", "equal",
    "equivalent", "etc", "including", "job", "join", "looking", "must", "need",
    "new", "opportunity", "plus", "position", "preferred", "qualifications",
    "related", "required", "requirements", "responsibilities", "responsible", "role",
    "seeking", "skills", "strong", "team", "teams", "using", "well", "within",
    "work", "working", "year", "years",
}

_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9+#./_-]*[a-zA-Z0-9+#]|[a-zA-Z0-9+#]")
_SINGLE_CHAR_TECH = {"c", "r"}


def normalize_token(token: str) -> str:
    """Normalize a technical or lexical token for matching."""
    cleaned = token.strip(".,;:!?()[]{}'\"`*_<>").lower()
    return cleaned


def canonical_form(token: str) -> str:
    """Collapse separators so variants like ci/cd vs cicd or node.js vs nodejs match."""
    return re.sub(r"[./_-]+", "", normalize_token(token))


def tokenize_terms(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenize text while preserving technical tokens (e.g., C++, CI/CD, Node.js)."""
    tokens: List[str] = []
    for raw in _TOKEN_RE.findall(text):
        tok = normalize_token(raw)
        if not tok:
            continue
        if len(tok) == 1 and tok not in _SINGLE_CHAR_TECH:
            continue
        if remove_stopwords and tok in STOP_WORDS:
            continue
        if tok.isdigit():
            continue
        tokens.append(tok)
    return tokens


def extract_job_title(jd_text: str) -> str:
    """Extract the target job title from a job description."""
    lines = [line.strip() for line in jd_text.splitlines() if line.strip()]
    if not lines:
        return ""

    title_prefix = re.compile(
        r"^(?:job\s*title|title|role|position)\s*[:\-]\s*(.+)$",
        re.IGNORECASE,
    )
    for line in lines[:5]:
        cleaned = re.sub(r"^[#*\-\s]+", "", line).strip()
        m = title_prefix.match(cleaned)
        if m:
            return m.group(1).strip(" *#_")

    first = re.sub(r"^[#*\-\s]+", "", lines[0]).strip(" *#_")
    # Strip trailing location/company separators when short
    first = re.split(r"\s+[|\-–—]\s+", first)[0].strip()
    if len(first.split()) <= 8:
        return first
    return " ".join(first.split()[:5])


def extract_informative_keywords(text: str, top_k: int = 20) -> List[str]:
    """
    Pick the most informative terms from text by frequency and earlier position.
    """
    tokens = tokenize_terms(text, remove_stopwords=True)
    if not tokens:
        return []

    counts = Counter(tokens)
    first_pos: Dict[str, int] = {}
    for idx, tok in enumerate(tokens):
        if tok not in first_pos:
            first_pos[tok] = idx

    total = max(len(tokens), 1)
    scored: List[Tuple[float, int, str]] = []
    for tok, tf in counts.items():
        pos_weight = 1.0 + 0.5 * (1.0 - first_pos[tok] / total)
        scored.append((tf * pos_weight, -first_pos[tok], tok))

    scored.sort(reverse=True)
    return [tok for _, _, tok in scored[:top_k]]


def compute_keyword_coverage(
    resume_text: str,
    jd_text: str,
    top_k: int = 20,
) -> Tuple[float, List[str], List[str], List[str], List[str]]:
    """
    Compute keyword coverage K = |K_J ∩ K_R| / |K_J| (Eq. 6).
    Returns (K, jd_keywords, resume_keywords, matched_keywords, missing_keywords).
    """
    jd_keywords = extract_informative_keywords(jd_text, top_k=top_k)
    resume_tokens = tokenize_terms(resume_text, remove_stopwords=True)
    resume_set = set(resume_tokens)
    resume_canon = {canonical_form(t) for t in resume_tokens}

    matched: List[str] = []
    missing: List[str] = []
    for kw in jd_keywords:
        if kw in resume_set or canonical_form(kw) in resume_canon:
            matched.append(kw)
        else:
            missing.append(kw)

    coverage = len(matched) / len(jd_keywords) if jd_keywords else 0.0
    resume_keywords = sorted(resume_set)
    return coverage, jd_keywords, resume_keywords, matched, missing


class RuleBasedScorer:
    """
    Deterministic ATS rule-based scorer implementing Eq. (5) and Eq. (6):
        S_rule = 100 * (0.6 * K + 0.25 * C + 0.15 * F)
    """

    SECTION_PATTERNS: Dict[str, Tuple[str, ...]] = {
        "education": ("education", "academic", "university", "b.tech", "b.s.", "m.s.", "ph.d.", "bachelor", "master"),
        "experience": ("experience", "employment", "work history", "career history"),
        "skills": ("skills", "technical skills", "core competencies", "technologies", "tech stack"),
        "projects": ("projects", "key projects", "portfolio"),
        "contact": ("@", "linkedin.com", "github.com", "phone", "tel:"),
    }

    def __init__(self, top_k_keywords: int = 20):
        self.top_k_keywords = top_k_keywords

    def _check_sections(self, resume_text: str) -> Tuple[float, List[str], List[str]]:
        upper = resume_text.upper()
        lower = resume_text.lower()
        present: List[str] = []
        missing: List[str] = []

        for section, cues in self.SECTION_PATTERNS.items():
            if section == "contact":
                has_phone = bool(re.search(r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", resume_text))
                found = has_phone or any(cue in lower for cue in cues)
            else:
                found = any(cue.upper() in upper for cue in cues)

            if found:
                present.append(section)
            else:
                missing.append(section)

        completeness = len(present) / len(self.SECTION_PATTERNS)
        return completeness, present, missing

    def _check_format(self, resume_text: str, jd_text: str) -> Tuple[float, List[str], List[str]]:
        passed: List[str] = []
        failed: List[str] = []
        lines = [line.strip() for line in resume_text.splitlines() if line.strip()]

        # 1. Job title present
        jd_title = extract_job_title(jd_text)
        title_tokens = [t for t in tokenize_terms(jd_title, remove_stopwords=True)]
        resume_lower = resume_text.lower()
        if not jd_title:
            title_ok = True
        elif jd_title.lower() in resume_lower:
            title_ok = True
        elif title_tokens:
            hits = sum(1 for t in title_tokens if t in resume_lower)
            title_ok = (hits / len(title_tokens)) >= 0.6
        else:
            title_ok = False
        (passed if title_ok else failed).append("job_title_present")

        # 2. Bullet points
        bullet_count = sum(1 for line in lines if line.startswith(("- ", "* ", "• ")))
        (passed if bullet_count >= 3 else failed).append("bullet_points")

        # 3. Markdown headings
        heading_count = sum(1 for line in lines if line.startswith(("# ", "## ", "### ")))
        (passed if heading_count >= 2 else failed).append("headings")

        # 4. Reasonable length (150 - 1200 words)
        word_count = len(resume_text.split())
        (passed if 150 <= word_count <= 1200 else failed).append("length")

        # 5. No tables (markdown pipe tables or HTML <table>)
        has_md_table = bool(re.search(r"^\s*\|.*\|\s*$\n\s*\|[\s:\-\|]+\|\s*$", resume_text, re.MULTILINE))
        has_html_table = "<table" in resume_lower
        (passed if not (has_md_table or has_html_table) else failed).append("no_tables")

        format_score = len(passed) / 5.0
        return format_score, passed, failed

    def score(self, resume_text: str, jd_text: str) -> RuleScoreBreakdown:
        """Compute S_rule, K, C, F, and actionable notes for the critic."""
        k, jd_kw, res_kw, matched, missing = compute_keyword_coverage(
            resume_text, jd_text, top_k=self.top_k_keywords
        )
        c, present_sec, missing_sec = self._check_sections(resume_text)
        f_score, passed_fmt, failed_fmt = self._check_format(resume_text, jd_text)

        s_rule = 100.0 * (0.6 * k + 0.25 * c + 0.15 * f_score)
        s_rule = round(max(0.0, min(100.0, s_rule)), 4)

        notes: List[str] = []
        if missing:
            notes.append(f"Missing JD keywords ({len(missing)}/{len(jd_kw)}): {', '.join(missing[:10])}")
        if missing_sec:
            notes.append(f"Missing standard sections: {', '.join(missing_sec)}")
        if failed_fmt:
            notes.append(f"Failed ATS format checks: {', '.join(failed_fmt)}")
        if not notes:
            notes.append("All rule-based section and format checks passed.")

        return RuleScoreBreakdown(
            score=s_rule,
            keyword_coverage=round(k, 4),
            section_completeness=round(c, 4),
            format_score=round(f_score, 4),
            jd_keywords=jd_kw,
            resume_keywords=res_kw,
            matched_keywords=matched,
            missing_keywords=missing,
            present_sections=present_sec,
            missing_sections=missing_sec,
            passed_format_checks=passed_fmt,
            failed_format_checks=failed_fmt,
            notes=notes,
        )
