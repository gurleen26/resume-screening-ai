"""
Resume Screening ATS System
Core ML Pipeline: TF-IDF + Cosine Similarity + Classification
"""

import re
import math
import json
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Optional


# ─────────────────────────────────────────────
# 1. TEXT PREPROCESSING PIPELINE
# ─────────────────────────────────────────────

STOPWORDS = {
    "the", "and", "for", "with", "are", "was", "has", "have", "been",
    "that", "this", "from", "they", "will", "but", "not", "can", "our",
    "all", "you", "your", "who", "its", "more", "also", "any", "may",
    "must", "into", "over", "than", "their", "which", "some", "upon",
    "very", "just", "when", "then", "what", "there", "here", "about",
    "would", "could", "should", "such", "each", "other", "these", "those"
}


def preprocess(text: str) -> list[str]:
    """
    Full text preprocessing pipeline:
    1. Lowercase
    2. Remove special characters (keep alphanumeric + spaces)
    3. Tokenize
    4. Remove stopwords
    5. Remove short tokens (len <= 2)
    """
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s\+#]', ' ', text)     # keep + and # for C++, C#
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    return tokens


def extract_keywords(text: str, top_n: int = 20) -> list[str]:
    """Extract top-N most frequent meaningful keywords from text."""
    tokens = preprocess(text)
    freq = Counter(tokens)
    return [word for word, _ in freq.most_common(top_n)]


# ─────────────────────────────────────────────
# 2. TF-IDF IMPLEMENTATION (from scratch)
# ─────────────────────────────────────────────

def compute_tf(tokens: list[str]) -> dict[str, float]:
    """Term Frequency: count / total tokens"""
    if not tokens:
        return {}
    freq = Counter(tokens)
    total = len(tokens)
    return {word: count / total for word, count in freq.items()}


def compute_idf(corpus: list[list[str]]) -> dict[str, float]:
    """
    Inverse Document Frequency: log((N+1) / (df+1)) + 1
    Smooth IDF to avoid zero division.
    """
    N = len(corpus)
    df = {}
    for doc in corpus:
        for word in set(doc):
            df[word] = df.get(word, 0) + 1
    return {word: math.log((N + 1) / (count + 1)) + 1 for word, count in df.items()}


def compute_tfidf_vectors(texts: list[str]) -> list[dict[str, float]]:
    """
    Compute TF-IDF vectors for a list of texts.
    Returns list of dicts {word: tfidf_score}.
    """
    tokenized = [preprocess(t) for t in texts]
    idf = compute_idf(tokenized)
    vectors = []
    for tokens in tokenized:
        tf = compute_tf(tokens)
        vec = {word: tf_val * idf.get(word, 1.0) for word, tf_val in tf.items()}
        vectors.append(vec)
    return vectors


# ─────────────────────────────────────────────
# 3. COSINE SIMILARITY
# ─────────────────────────────────────────────

def cosine_similarity(v1: dict[str, float], v2: dict[str, float]) -> float:
    """
    Cosine similarity between two sparse TF-IDF vectors.
    = dot(v1, v2) / (||v1|| * ||v2||)
    """
    all_keys = set(v1) | set(v2)
    dot = sum(v1.get(k, 0) * v2.get(k, 0) for k in all_keys)
    norm1 = math.sqrt(sum(x ** 2 for x in v1.values()))
    norm2 = math.sqrt(sum(x ** 2 for x in v2.values()))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


# ─────────────────────────────────────────────
# 4. CLASSIFICATION MODEL
# ─────────────────────────────────────────────

@dataclass
class ScreeningResult:
    candidate_name: str
    score: int                          # 0-100 composite score
    verdict: str                        # "Selected" | "Review" | "Rejected"
    cosine_sim: float                   # raw cosine similarity
    keyword_coverage: float             # % of JD keywords found in resume
    resume_completeness: float          # normalized resume length signal
    matched_keywords: list[str]
    missing_keywords: list[str]
    explanation: str                    # human-readable why


def classify(score: int, threshold_select: int = 65, threshold_review: int = 45) -> str:
    """
    Rule-based classifier on composite score.
    Thresholds are tunable — see threshold_sweep() below.
    """
    if score >= threshold_select:
        return "Selected"
    elif score >= threshold_review:
        return "Review"
    else:
        return "Rejected"


def screen_resume(
    resume_text: str,
    jd_text: str,
    candidate_name: str = "Candidate",
    threshold_select: int = 65,
    threshold_review: int = 45,
) -> ScreeningResult:
    """
    Full screening pipeline for a single resume vs. job description.

    Scoring weights:
        50%  cosine similarity (semantic match)
        40%  keyword coverage  (explicit JD terms present)
        10%  resume completeness (length signal)
    """
    # TF-IDF vectors (always include JD first so IDF is shared)
    vectors = compute_tfidf_vectors([jd_text, resume_text])
    jd_vec, res_vec = vectors[0], vectors[1]

    # Cosine similarity
    sim = cosine_similarity(jd_vec, res_vec)

    # Keyword coverage
    jd_keywords = extract_keywords(jd_text, top_n=20)
    resume_keywords = set(extract_keywords(resume_text, top_n=40))
    matched = [k for k in jd_keywords if k in resume_keywords]
    missing = [k for k in jd_keywords if k not in resume_keywords]
    kw_coverage = len(matched) / max(len(jd_keywords), 1)

    # Resume completeness (word count signal)
    word_count = len(resume_text.split())
    completeness = min(word_count / 300, 1.0)

    # Composite score (0–100)
    raw_score = (sim * 0.50) + (kw_coverage * 0.40) + (completeness * 0.10)
    score = min(int(raw_score * 100), 98)

    # Classify
    verdict = classify(score, threshold_select, threshold_review)

    # Explanation
    if verdict == "Selected":
        explanation = (
            f"Strong match. {len(matched)} of {len(jd_keywords)} required keywords found. "
            f"Semantic similarity at {sim:.0%}. Recommend proceeding to interview."
        )
    elif verdict == "Review":
        explanation = (
            f"Partial match. {len(matched)} of {len(jd_keywords)} keywords found. "
            f"Missing: {', '.join(missing[:4])}. Recommend manual review."
        )
    else:
        explanation = (
            f"Low match. Only {len(matched)} of {len(jd_keywords)} keywords found. "
            f"Core gaps: {', '.join(missing[:5])}. Not recommended at this time."
        )

    return ScreeningResult(
        candidate_name=candidate_name,
        score=score,
        verdict=verdict,
        cosine_sim=round(sim, 4),
        keyword_coverage=round(kw_coverage, 4),
        resume_completeness=round(completeness, 4),
        matched_keywords=matched,
        missing_keywords=missing,
        explanation=explanation,
    )


# ─────────────────────────────────────────────
# 5. RANK MULTIPLE CANDIDATES
# ─────────────────────────────────────────────

def rank_candidates(
    candidates: list[dict],   # [{"name": str, "resume": str}, ...]
    jd_text: str,
    threshold_select: int = 65,
    threshold_review: int = 45,
) -> list[ScreeningResult]:
    """
    Screen and rank multiple candidates against the same JD.
    Returns list sorted by score descending.
    """
    results = [
        screen_resume(
            resume_text=c["resume"],
            jd_text=jd_text,
            candidate_name=c.get("name", f"Candidate {i+1}"),
            threshold_select=threshold_select,
            threshold_review=threshold_review,
        )
        for i, c in enumerate(candidates)
    ]
    return sorted(results, key=lambda r: r.score, reverse=True)


# ─────────────────────────────────────────────
# 6. THRESHOLD SWEEP UTILITY
# ─────────────────────────────────────────────

def threshold_sweep(
    scored_candidates: list[dict],  # [{"score": int, "label": int (1=selected, 0=rejected)}]
    thresholds: list[int] = None,
) -> list[dict]:
    """
    Sweep different selection thresholds and return precision/recall at each.
    Use this to tune the classifier threshold for your dataset.

    Args:
        scored_candidates: list of dicts with 'score' (int) and 'label' (0 or 1)
        thresholds: list of threshold values to test (default: 40–80 step 5)

    Returns:
        List of dicts with threshold, precision, recall, f1
    """
    if thresholds is None:
        thresholds = list(range(40, 85, 5))

    results = []
    for t in thresholds:
        tp = sum(1 for c in scored_candidates if c["score"] >= t and c["label"] == 1)
        fp = sum(1 for c in scored_candidates if c["score"] >= t and c["label"] == 0)
        fn = sum(1 for c in scored_candidates if c["score"] < t  and c["label"] == 1)
        tn = sum(1 for c in scored_candidates if c["score"] < t  and c["label"] == 0)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        accuracy  = (tp + tn) / len(scored_candidates) if scored_candidates else 0

        results.append({
            "threshold": t,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "accuracy": round(accuracy, 3),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        })

    return results


# ─────────────────────────────────────────────
# DEMO — run directly to test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    JD = """
    Senior Data Scientist — 5+ years experience in machine learning, Python, deep learning.
    Required: TensorFlow or PyTorch, NLP, data pipeline design, AWS or GCP, SQL.
    Strong communication skills. MLOps and model deployment a plus.
    """

    RESUMES = [
        {
            "name": "Alice Chen",
            "resume": """
            Senior Data Scientist, 6 years. Expert in Python, TensorFlow, PyTorch, NLP, BERT.
            Built ML pipelines on AWS SageMaker and GCP Vertex AI. Strong SQL and PostgreSQL.
            Led MLOps practices and deployed production models. Published NLP research.
            """
        },
        {
            "name": "Bob Martinez",
            "resume": """
            Software engineer, 3 years. JavaScript, React, Node.js. Basic Python scripting.
            Built REST APIs and microservices. Agile development. No ML background.
            """
        },
        {
            "name": "Carol Singh",
            "resume": """
            Data Analyst, 5 years. Python, SQL, pandas, numpy, scikit-learn.
            Built predictive models and dashboards. Some TensorFlow experience. AWS certified.
            Exploring deep learning and NLP.
            """
        },
    ]

    print("=" * 60)
    print("ATS RESUME SCREENING SYSTEM")
    print("=" * 60)

    ranked = rank_candidates(RESUMES, JD)
    for i, r in enumerate(ranked, 1):
        print(f"\nRank #{i}: {r.candidate_name}")
        print(f"  Score   : {r.score}/100")
        print(f"  Verdict : {r.verdict}")
        print(f"  Sim     : {r.cosine_sim:.2%}")
        print(f"  KW cov  : {r.keyword_coverage:.2%}")
        print(f"  Matched : {', '.join(r.matched_keywords[:5])}")
        print(f"  Missing : {', '.join(r.missing_keywords[:5])}")
        print(f"  Why     : {r.explanation}")

    print("\n" + "=" * 60)
    print("Exporting results to results.json")
    with open("results.json", "w") as f:
        json.dump([asdict(r) for r in ranked], f, indent=2)
