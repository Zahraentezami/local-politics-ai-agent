"""Closed-corpus search engine.
MiniLM + FAISS retrieval -> heuristic reranking -> conservative evidence checks
and local SQuAD2 extractive QA -> cited extracts, timeline, or abstention.
Model downloads are required on first use.
FAISS runs in a separate Python process to avoid native OpenMP conflicts.
"""

import argparse
import json
import os
import subprocess
import sys
import re
from collections import defaultdict
from datetime import datetime, timezone, date
from functools import lru_cache
from calendar import monthrange
import math
import warnings
from pathlib import Path
from urllib.parse import urlparse

from sentence_transformers import SentenceTransformer

import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_TOP_K = 8
DEFAULT_RERANK_CANDIDATE_MULTIPLIER = 15
DEFAULT_MIN_TOP_SEMANTIC_SCORE = 0.30

DEFAULT_MAX_SYNTHESIS_SOURCES = 7
DEFAULT_MAX_SENTENCES_PER_SOURCE = 3
DEFAULT_MAX_TIMELINE_EVENTS = 10

DEFAULT_QUERY_LOG_FILE = "agent_query_log.jsonl"
DEFAULT_VOID_LOG_FILE = "candidate_voids.jsonl"

AGENT_VERSION = "2.0.4-financial-concepts"
DEFAULT_QA_MODEL = "deepset/roberta-base-squad2"
DEFAULT_MIN_QA_SCORE = 0.20  # provisional, NOT calibrated


# Optional domain -> author mapping used for clickable author-date citations.
# Extend or replace this dictionary for another jurisdiction/corpus.
DEFAULT_AUTHOR_MAP = {
    "secure.toronto.ca": "City of Toronto",
    "www.toronto.ca": "City of Toronto",
    "toronto.ca": "City of Toronto",
    "www.ttc.ca": "Toronto Transit Commission",
    "ttc.ca": "Toronto Transit Commission",
    "www.waterfrontoronto.ca": "Waterfront Toronto",
    "waterfrontoronto.ca": "Waterfront Toronto",
    "stevemunro.ca": "Munro",
    "www.stevemunro.ca": "Munro",
}

def safe_text(value):
    if value is None:
        return ""
    return str(value).strip()


def source_domain(url):
    try:
        return urlparse(safe_text(url)).netloc.lower()
    except Exception:
        return ""


from dataclasses import dataclass


@dataclass
class Settings:
    index_dir: Path
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    top_k: int = DEFAULT_TOP_K
    rerank_candidate_multiplier: int = DEFAULT_RERANK_CANDIDATE_MULTIPLIER
    min_top_semantic_score: float = DEFAULT_MIN_TOP_SEMANTIC_SCORE
    max_synthesis_sources: int = DEFAULT_MAX_SYNTHESIS_SOURCES
    max_sentences_per_source: int = DEFAULT_MAX_SENTENCES_PER_SOURCE
    max_timeline_events: int = DEFAULT_MAX_TIMELINE_EVENTS
    query_log_file: str = DEFAULT_QUERY_LOG_FILE
    void_log_file: str = DEFAULT_VOID_LOG_FILE
    enable_query_log: bool = True
    author_map: dict = None
    qa_model: str = DEFAULT_QA_MODEL
    qa_revision: str | None = None
    min_qa_score: float = DEFAULT_MIN_QA_SCORE
    reference_date: str | None = None
    source_suggestions: dict | None = None

    def __post_init__(self):
        if self.author_map is None:
            self.author_map = dict(DEFAULT_AUTHOR_MAP)
        self.index_dir = Path(self.index_dir)
        if not -1 <= self.min_top_semantic_score <= 1:
            raise ValueError("Semantic threshold must be in [-1, 1].")
        if not 0 <= self.min_qa_score <= 1:
            raise ValueError("QA score threshold must be in [0, 1].")
        if min(self.top_k, self.rerank_candidate_multiplier, self.max_synthesis_sources,
               self.max_sentences_per_source, self.max_timeline_events) < 1:
            raise ValueError("Retrieval and answer limits must be positive.")
        if self.reference_date:
            date.fromisoformat(self.reference_date)
        if self.source_suggestions is None:
            self.source_suggestions = {}


def load_json_config(path):
    if not path:
        return {}

    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_settings(args):
    cfg = load_json_config(args.config)

    index_value = args.index_dir or cfg.get("index_dir", "")

    if not index_value:
        raise ValueError(
            "An index directory is required. Use --index-dir PATH "
            "or provide index_dir in a JSON config file."
        )

    author_map = dict(DEFAULT_AUTHOR_MAP)
    author_map.update(cfg.get("author_map", {}))

    return Settings(
        index_dir=Path(index_value).expanduser().resolve(),
        embedding_model=cfg.get("embedding_model", DEFAULT_EMBEDDING_MODEL),
        top_k=int(cfg.get("top_k", DEFAULT_TOP_K)),
        rerank_candidate_multiplier=int(
            cfg.get(
                "rerank_candidate_multiplier",
                DEFAULT_RERANK_CANDIDATE_MULTIPLIER,
            )
        ),
        min_top_semantic_score=float(
            cfg.get(
                "min_top_semantic_score",
                DEFAULT_MIN_TOP_SEMANTIC_SCORE,
            )
        ),
        max_synthesis_sources=int(
            cfg.get(
                "max_synthesis_sources",
                DEFAULT_MAX_SYNTHESIS_SOURCES,
            )
        ),
        max_sentences_per_source=int(
            cfg.get(
                "max_sentences_per_source",
                DEFAULT_MAX_SENTENCES_PER_SOURCE,
            )
        ),
        max_timeline_events=int(
            cfg.get(
                "max_timeline_events",
                DEFAULT_MAX_TIMELINE_EVENTS,
            )
        ),
        query_log_file=cfg.get(
            "query_log_file",
            DEFAULT_QUERY_LOG_FILE,
        ),
        void_log_file=cfg.get(
            "void_log_file",
            DEFAULT_VOID_LOG_FILE,
        ),
        enable_query_log=not args.no_log,
        author_map=author_map,
        qa_model=cfg.get("qa_model", DEFAULT_QA_MODEL),
        qa_revision=cfg.get("qa_revision"),
        min_qa_score=float(cfg.get("min_qa_score", DEFAULT_MIN_QA_SCORE)),
        reference_date=cfg.get("reference_date"),
        source_suggestions=cfg.get("source_suggestions", {}),
    )


DECISION_QUERY_TERMS = {
    "decision", "decisions", "approved", "approval", "adopted",
    "adoption", "vote", "voted", "motion", "motions", "council",
    "committee", "directed", "direction", "authorized",
    "authorization", "funding",
}

STAKEHOLDER_QUERY_TERMS = {
    "stakeholder", "stakeholders", "reaction", "reactions", "responded",
    "response", "criticized", "criticism", "support", "opposition",
    "consultation", "public", "resident", "residents", "community",
}

TIMELINE_QUERY_TERMS = {
    "timeline", "history", "historical", "developed", "development",
    "evolved", "evolution", "progressed", "progress", "over", "time",
    "chronology", "chronological", "milestone", "milestones",
}


def classify_query_intent(query, model=None):
    q = safe_text(query).lower()
    tokens = set(re.findall(r"[a-z]+", q))

    if is_financial_question(q):
        return "financial"
    if is_status_question(q):
        return "status"
    if is_broad_timeline(q) and broad_intent_eligible(q):
        return "timeline"

    decision_hits = len(tokens & DECISION_QUERY_TERMS)
    stakeholder_hits = len(tokens & STAKEHOLDER_QUERY_TERMS)
    if decision_hits > stakeholder_hits and decision_hits > 0:
        return "decision"

    if stakeholder_hits > decision_hits and stakeholder_hits > 0:
        return "stakeholder"

    if model is not None:
        return semantic_broad_intent(query, model)
    return "general"


OFFICIAL_DOMAINS = set(DEFAULT_AUTHOR_MAP.keys())


def count_stakeholder_evidence_hits(record):
    section = safe_text(record.get("section_name", "")).lower()
    chunk_text = safe_text(record.get("chunk_text", "")).lower()

    strong_terms = [
        "stakeholder advisory committee",
        "public consultation",
        "public workshop",
        "community liaison committee",
        "residents association",
        "resident association",
        "neighbourhood association",
        "neighborhood association",
        "business improvement area",
        "letter from",
        "e-mail from",
        "email from",
        "submission from",
        "petition from",
        "concern",
        "concerns",
        "opposition",
        "feedback",
        "public input",
        "public meeting",
    ]

    section_terms = [
        "consultation",
        "communications",
        "speaker",
        "speakers",
    ]

    hits = sum(1 for term in strong_terms if term in chunk_text)
    hits += sum(1 for term in section_terms if term in section)
    return hits


def count_decision_evidence_hits(record):
    section = safe_text(record.get("section_name", "")).lower()
    chunk_text = safe_text(record.get("chunk_text", "")).lower()

    hits = 0

    decision_sections = {
        "city council decision",
        "committee decision",
        "committee recommendations",
        "recommendations",
        "recommendation",
        "motions",
        "motion",
        "motions (committee)",
        "motions (city council)",
        "votes",
        "vote",
    }

    if section in decision_sections:
        hits += 2

    strong_terms = [
        "city council adopted",
        "city council approve",
        "city council approved",
        "city council direct",
        "city council authorized",
        "council adopted",
        "council approved",
        "committee recommends",
        "executive committee recommends",
        "authorized",
        "authorization",
        "funding and direction",
        "recommendations were subsequently adopted",
    ]

    hits += sum(1 for term in strong_terms if term in chunk_text)
    return hits


def source_authority_bonus(record, query_intent, settings):
    url = safe_text(record.get("V13_SourceLink", ""))
    domain = source_domain(url)
    title = safe_text(record.get("V04_Title", "")).lower()
    section = safe_text(record.get("section_name", "")).lower()
    tier = safe_text(record.get("V16_Tier", "")).lower()
    source_class = safe_text(record.get("V10_SourceClass", ""))

    official = domain in settings.author_map
    bonus = 0.0

    if query_intent == "decision":
        decision_hits = count_decision_evidence_hits(record)

        formal_decision_sections = {
            "city council decision",
            "committee decision",
            "committee recommendations",
            "recommendations",
            "recommendation",
            "motions",
            "motion",
            "motions (committee)",
            "motions (city council)",
            "votes",
            "vote",
        }

        bonus += min(decision_hits * 0.020, 0.060)

        if domain == "secure.toronto.ca":
            bonus += 0.060
            if section in formal_decision_sections:
                bonus += 0.035
        elif official and ("backgroundfile" in url.lower() or ".pdf" in url.lower()):
            bonus += 0.025
        elif official:
            bonus += 0.005

        if source_class == "1":
            bonus += 0.015
        elif source_class == "2":
            bonus += 0.005

        if "p0" in tier:
            bonus += 0.010

        if "background" in title and domain != "secure.toronto.ca":
            bonus -= 0.030

    elif query_intent == "financial":
        if domain in {"secure.toronto.ca", "www.toronto.ca", "toronto.ca", "www.ttc.ca", "ttc.ca"}:
            bonus += 0.025
        if re.search(r"financial impacts?|budget|funding|capital plan|city council decision", section):
            bonus += 0.035

    elif query_intent == "stakeholder":
        stakeholder_hits = count_stakeholder_evidence_hits(record)

        if any(
            term in section
            for term in ["consultation", "communications", "speaker", "speakers"]
        ):
            bonus += 0.040

        bonus += min(stakeholder_hits * 0.015, 0.075)

        if any(term in title for term in ["consultation", "stakeholder", "community"]):
            bonus += 0.015

        if official and stakeholder_hits > 0:
            bonus += 0.005

        if stakeholder_hits == 0:
            bonus -= 0.040

        if section == "attendance" and stakeholder_hits < 2:
            bonus -= 0.020

    else:
        if official:
            bonus += 0.015

        if "p0" in tier:
            bonus += 0.010

        if source_class == "1":
            bonus += 0.010
        elif source_class == "2":
            bonus += 0.005

    return bonus


def load_chunks(index_dir):
    path = index_dir / "chunks.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing chunks file: {path}")

    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return enrich_source_dates(records)


def enrich_source_dates(records, metadata_path=None):
    """Preserve original dates; enrich matching document versions only.
    No event date or capture date is used as a publication/update date.
    """
    metadata_path = Path(metadata_path or Path(__file__).with_name("source_date_metadata.json"))
    corrections = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else []
    by_version = {(r["source_url"], r["normalized_text_hash"]): r for r in corrections}
    for record in records:
        key = (safe_text(record.get("V13_SourceLink")), safe_text(record.get("normalized_text_hash")))
        correction = by_version.get(key) if key[1] else None
        if correction:
            record["last_modified_date"] = correction["last_modified_date"]
            record["source_date_provenance"] = correction["provenance"]
    return records


def source_version_date(record):
    """Use explicit update date, otherwise original document date."""
    for field in ("last_modified_date", "publication_date", "normalized_date", "V01_Date"):
        value = safe_text(record.get(field))
        if value:
            return value
    return ""


class IsolatedFaissIndex:
    """Use the saved FAISS index without loading FAISS into the model process."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.worker = Path(__file__).resolve().with_name("faiss_worker.py")
        if not self.worker.is_file():
            raise FileNotFoundError(f"Missing FAISS worker: {self.worker}")
        info = self._request("inspect")
        self.d = int(info["d"])
        self.ntotal = int(info["ntotal"])
        if self.d < 1 or self.ntotal < 0:
            raise ValueError("Invalid FAISS index metadata.")

    def _request(self, action, **payload):
        env = os.environ.copy()
        env.pop("KMP_DUPLICATE_LIB_OK", None)
        env["OMP_NUM_THREADS"] = "1"
        request = {"action": action, "index_path": str(self.path), **payload}
        try:
            completed = subprocess.run(
                [sys.executable, str(self.worker)],
                input=json.dumps(request, allow_nan=False),
                capture_output=True, text=True, env=env, timeout=120,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("FAISS worker timed out; search was not completed.") from exc
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip() or "No diagnostic output."
            raise RuntimeError(
                f"FAISS worker failed (exit {completed.returncode}). "
                f"Search was not completed.\n{detail}"
            )
        try:
            return json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError("FAISS worker returned an invalid response.") from exc

    def search(self, query_embedding, k):
        if k < 1 or k > self.ntotal:
            raise ValueError("Invalid FAISS search depth.")
        vectors = np.asarray(query_embedding, dtype=np.float32)
        result = self._request(
            "search", vectors=vectors.tolist(), k=int(k),
            expected_ntotal=self.ntotal, expected_d=self.d,
        )
        scores = np.asarray(result["scores"], dtype=np.float32)
        indices = np.asarray(result["indices"], dtype=np.int64)
        if scores.shape != (len(vectors), k) or indices.shape != scores.shape:
            raise RuntimeError("FAISS worker returned unexpected result dimensions.")
        if not np.isfinite(scores).all() or np.any(indices < 0) or np.any(indices >= self.ntotal):
            raise RuntimeError("FAISS worker returned invalid scores or indices.")
        return scores, indices


def load_retrieval_system(settings):
    index_dir = settings.index_dir

    chunks = load_chunks(index_dir)

    faiss_path = index_dir / "faiss.index"
    if not faiss_path.exists():
        raise FileNotFoundError(f"Missing FAISS index: {faiss_path}")

    index = IsolatedFaissIndex(faiss_path)
    metadata_path = index_dir / "index_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected = metadata.get("embedding_model")
        if expected and expected != settings.embedding_model:
            raise ValueError(f"Index uses {expected}, not {settings.embedding_model}.")

    if index.ntotal != len(chunks):
        raise ValueError(
            "FAISS/chunk mismatch: "
            f"{index.ntotal} vectors vs {len(chunks)} chunk rows."
        )

    model = SentenceTransformer(settings.embedding_model)
    if hasattr(model, "get_embedding_dimension"):
        embedding_dimension = model.get_embedding_dimension()
    else:
        embedding_dimension = model.get_sentence_embedding_dimension()
    if embedding_dimension != index.d:
        raise ValueError("Embedding model dimension does not match FAISS index.")
    return model, index, chunks


def retrieve_evidence(question, model, index, chunk_records, settings):
    question = safe_text(question)
    if not question or not chunk_records:
        return classify_query_intent(question), []

    intent = classify_query_intent(question, model=model)

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    target_k = max(settings.top_k, 24) if intent in {"timeline", "status", "financial"} else settings.top_k
    candidate_k = min(
        max(target_k * settings.rerank_candidate_multiplier, target_k),
        len(chunk_records),
    )

    scores, indices = index.search(query_embedding, candidate_k)

    candidates = []

    for semantic_score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue

        record = dict(chunk_records[int(idx)])
        bonus = source_authority_bonus(record, intent, settings)
        if intent == "financial":
            if any(financial_excerpt(question, m.group().strip(), record, settings)[0] for m in passage_sentences(safe_text(record.get("chunk_text")))):
                bonus += 0.08
        if intent in {"status", "timeline"}:
            sentences = [m.group().strip() for m in passage_sentences(safe_text(record.get("chunk_text"))) ]
            if intent == "status":
                valid = any(status_excerpt(question, sent, record, settings, sentences[i-1] if i else "") for i, sent in enumerate(sentences))
            else:
                valid = any(timeline_event(question, sent, record, settings) for sent in sentences)
            if valid:
                bonus += 0.08

        record["semantic_score"] = float(semantic_score)
        record["rerank_bonus"] = float(bonus)
        record["retrieval_score"] = float(semantic_score + bonus)

        candidates.append(record)

    candidates.sort(
        key=lambda record: record["retrieval_score"],
        reverse=True,
    )

    # Broad summaries need multiple passages from long documents.
    max_per_document = 5 if intent in {"timeline", "status", "financial"} else 1 if intent in {"decision", "stakeholder"} else 2
    selection_limit = target_k

    selected = []
    per_document = defaultdict(int)

    for record in candidates:
        document_id = safe_text(record.get("document_id", ""))

        if per_document[document_id] >= max_per_document:
            continue

        selected.append(record)
        per_document[document_id] += 1

        if len(selected) >= selection_limit:
            break

    return intent, selected


def get_corporate_author(record, settings):
    """
    Derive an author/organization label deterministically.

    Domain mappings come from settings.author_map. Unmapped sources fall
    back to a shortened document title.
    """
    url = safe_text(record.get("V13_SourceLink", ""))
    domain = source_domain(url)

    if domain in settings.author_map:
        return settings.author_map[domain]

    title = safe_text(record.get("V04_Title", ""))

    if title:
        title = re.sub(
            r"\s+[|–—-]\s+[^|–—-]+$",
            "",
            title,
        ).strip()

        if len(title) > 45:
            title = title[:42].rstrip() + "..."

        return title

    return "Source"


def get_citation_year(record):
    """
    Return a four-digit year from source metadata (explicit update date preferred).
    """
    date = source_version_date(record)

    match = re.search(r"\b(?:19|20)\d{2}\b", date)

    if match:
        return match.group(0)

    return "n.d."


def citation_label(record, settings):
    """
    Author-date label used for clickable in-text citations.
    """
    return f"{get_corporate_author(record, settings)}, {get_citation_year(record)}"



# ============================================================
# ANSWERABILITY (independent of semantic retrieval)
# ============================================================

SUPPORTED = "SUPPORTED"
PARTIAL = "PARTIALLY_SUPPORTED"
INSUFFICIENT = "INSUFFICIENT_EVIDENCE"
WELRT = r"\b(?:WELRT|Waterfront East (?:Light Rail Transit(?: \(LRT\))?|LRT|Rapid Transit Line|Network Expansion)|Waterfront (?:LRT|Light Rail Transit) East)\b"
# The shorter name is ambiguous outside the WELRT pilot. Use only as a query alias.
WELRT_QUERY = WELRT + r"|\bWaterfront (?:LRT|Light Rail Transit)\b"
MONTHS = "January February March April May June July August September October November December".split()
MONTH_PATTERN = "|".join(MONTHS)
YEAR = r"\b(?:19|20)\d{2}\b"
STOP = set("what when where which who whom whose why how has have had did does do was were is are the a an of to for and or in on with about over time by from at as this that it its please tell me can could would should there any project information regarding give explain list describe show".split())


def words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 2}


def source_link(record):
    url = safe_text(record.get("V13_SourceLink"))
    parsed = urlparse(url)
    return url if parsed.scheme in {"http", "https"} and parsed.netloc else ""


def citation(record, settings):
    return f"[{citation_label(record, settings)}]({source_link(record)})"


def passage_sentences(text):
    # Preserve original wording; split on terminal punctuation or line breaks.
    return [
        m for m in re.finditer(r".+?(?:[.!?](?=\s+[A-Z0-9]|$)|(?=\n)|$)", text)
        if m.group().strip()
    ]


# Controlled lexical concepts. Used for topical screening only, never as proof
# that a financial action took place. Commitment, approval and spend are separate.
CONCEPT_GROUPS = (
    frozenset("budget budgets funding funds financing funded fund".split()),
    frozenset("allocate allocated allocation allocations approve approved approval authorize authorised authorized authorise authorization appropriation appropriated".split()),
    frozenset("commit committed commitment commitments pledged pledge".split()),
    frozenset("spend spent spending expenditure expenditures disbursed disbursement".split()),
    frozenset("estimated estimate estimates projected projection forecast".split()),
    frozenset("cost costs costing".split()),
    frozenset("stage stages phase phases progress advancement".split()),
)


def expand_concepts(tokens):
    expanded = set(tokens)
    for group in CONCEPT_GROUPS:
        if tokens & group:
            expanded.update(group)
    return expanded


# Financial intent is limited to questions asking for monetary quantities.
# Ticket prices/fare and procurement identity remain in the factual QA path.
FINANCE_TERMS = r"\b(?:budget|budgets|funding|financing|funds|allocation|appropriation|cost|costs|expenditure|expenditures|spending|spent|money|funded|committed|pledged)\b"
MONEY = re.compile(r"(?<!\w)(?:\$\s*\d[\d,]*(?:\.\d+)?(?:\s*[- ]?\s*(?:billion|million|thousand|bn|mn|[bmk]))?(?!\w)|(?:CAD\s+)?\d[\d,]*(?:\.\d+)?\s+(?:(?:million|billion|thousand)\s+)?(?:Canadian\s+)?dollars\b)", re.I)
FINANCE_LABELS = {"approved": "Approved funding / budget", "committed": "Reported funding commitment", "estimated": "Estimated cost", "spent": "Reported expenditure"}
FINANCE_RELATIONS = {
    "approved": r"\b(?:approved|allocated|authorized|authorised|appropriated)\b",
    "committed": r"\b(?:committed|pledged)\b",
    "estimated": r"\b(?:estimated|projected|forecast)\s+(?:capital\s+|project\s+|construction\s+|total\s+|full\s+)*(?:cost|costs)\b|\b(?:cost|costs)\s+(?:is|are|was|were)\s+(?:estimated|projected|forecast)\b",
    "spent": r"\b(?:spent|expended|disbursed|actual expenditures?|actual spending)\b",
}


def is_financial_question(question):
    q = question.lower().replace("’", "'")
    if not re.search(FINANCE_TERMS, q):
        return False
    if re.search(r"\b(?:fare|ticket|ridership|salary|salaries|percent|percentage|per cent|ratio|interest rate|contractor|per kilometre|per kilometer|per km|per year|annual|funding source|funding sources|budget process|funding process|funding mechanism|funding model|budget breakdown|funding breakdown|who|when|where|why)\b", q):
        return False
    return bool(re.search(r"^\s*(?:how much|what(?:'s| is| was| were| are| amount| budget| funding| cost| money)|which amount)\b", q))


def monetary_key(span):
    """Normalize monetary notation for duplicate detection, not calculations."""
    from decimal import Decimal
    m = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*[- ]?\s*(billion|million|thousand|bn|mn|[bmk])?", span, re.I)
    if not m:
        return span.casefold()
    factor = {"billion": 10**9, "bn": 10**9, "b": 10**9, "million": 10**6, "mn": 10**6, "m": 10**6, "thousand": 10**3, "k": 10**3}.get((m[2] or "").lower(), 1)
    return str((Decimal(m[1].replace(",", "")) * factor).normalize())


def requested_financial_types(question, explicit_only=False):
    q = question.lower()
    types = set()
    if re.search(r"\b(?:allocated|allocation|approved|approval|authorized|authorised|appropriated|appropriation|budget)\b", q):
        types.add("approved")
    if re.search(r"\b(?:committed|commitment|pledged|pledge)\b", q):
        types.add("committed")
    if re.search(r"\b(?:cost|costs|estimate|estimated|projected|forecast)\b", q):
        types.add("estimated")
    if re.search(r"\b(?:spent|spending|expenditures?|disbursed)\b", q):
        types.add("spent")
    # Unqualified "how much funding" may return approval and commitments,
    # but never estimates or expenditure as if these were funding.
    return types if explicit_only else types or {"approved", "committed"}


FINANCIAL_QUERY_WORDS = set().union(*CONCEPT_GROUPS) | set("amount money budgeted total full current latest actual confirmed exact much allocated allocation cost capital project overall currently financial finance".split())


def financial_excerpt(question, passage, record, settings):
    """Conservative sentence-level monetary extraction. No QA score: this path
    uses explicit amount/action/scope rules instead of single-span inference.
    Reject ambiguous multiple amounts and unsupported qualifiers rather than
    infer ownership, aggregate amounts, or infer a current budget from old data.
    """
    if not source_link(record):
        return None, "missing_source_url"
    if len(passage.split()) < 6 or len(passage) > 900:
        return None, "no_substantive_financial_sentence"
    if not re.search(r"[.!?]$", passage) or passage.endswith("?"):
        return None, "incomplete_or_question_sentence"
    ok, reason = scope_matches(question, passage)
    if not ok:
        return None, reason
    q = re.sub(WELRT_QUERY, "", question, flags=re.I)
    # Retain all remaining qualifiers: e.g., construction, Council, segment,
    # specific funder, year and month. Do not replace missing facts with synonyms.
    required = {w for w in words(q) if not w.isdigit()} - FINANCIAL_QUERY_WORDS
    if not required.issubset(words(passage)):
        return None, "financial_qualifier_missing"
    if not re.search(WELRT_QUERY, question, re.I) and not required:
        return None, "financial_subject_unspecified"
    if re.search(r"\b(?:nationally|nationwide|across Canada|Canada-wide|Eglinton East|EELRT|East Harbour Transit Hub|Ontario Line|Transit City|Scarborough Subway|other projects)\b", passage, re.I):
        return None, "financial_scope_ambiguous"
    if re.search(r"\b(?:not|never|no longer|subject to|pending|proposed|proposes?|requested|requests?|recommends?|recommended|seeks?|would|could|may|might|should|will|if|assuming|hypothetical|unapproved|to be approved|to be allocated)\b", passage, re.I):
        return None, "financial_action_qualified"
    amounts = list(MONEY.finditer(passage))
    if not amounts:
        return None, "expected_money_span_missing"
    if len(amounts) != 1:
        return None, "multiple_financial_amounts_ambiguous"
    amount = amounts[0]
    # Require the money and action to be near one another; a distant term in
    # the same long sentence is not sufficient evidence of the relationship.
    types = {kind for kind, pattern in FINANCE_RELATIONS.items()
             if any(max(0, amount.start()-m.end(), m.start()-amount.end()) <= 75
                    for m in re.finditer(pattern, passage, re.I))}
    if len(types) != 1:
        return None, "financial_action_missing_or_ambiguous"
    kind = next(iter(types))
    if kind not in requested_financial_types(question):
        return None, "financial_type_mismatch"
    # Approval must actually concern funding, not a design approval mentioning
    # a cost figure. Do not infer total project funding from a preparatory grant.
    if kind == "approved":
        before, after = passage[:amount.start()], passage[amount.end():]
        action = r"(?:approved|allocated|authorized|authorised|appropriated)"
        funding = r"(?:funding|funds|budget|capital plan|financing|appropriation)"
        direct = re.search(r"\b" + action + r"\s+(?:(?:additional|previously|up to|a total of|an additional|the|a|capital|project|construction)\s+)*(?:" + funding + r"\s+(?:of\s+|totalling\s+|totaling\s+)?)?$", before, re.I)
        passive = re.search(r"\b" + funding + r"\s+(?:of\s+)?$", before, re.I) and re.match(r"\s+(?:(?:has|had)\s+been|was|were|is)\s+" + action + r"\b", after, re.I)
        if not (direct or passive):
            return None, "financial_approval_not_explicit"
        # Explicit project name should be near the amount in a single clause.
        if re.search(WELRT_QUERY, question, re.I):
            aliases = list(re.finditer(WELRT, passage, re.I))
            if not any(max(0, amount.start()-m.end(), m.start()-amount.end()) <= 110 and not re.search(r"[;]|\b(?:whereas|while|however|but|separately)\b", passage[min(m.end(), amount.end()):max(m.start(), amount.start())], re.I) for m in aliases):
                return None, "financial_project_amount_link_unclear"
            # Require explicit project linkage, not merely a name somewhere in
            # the sentence. Allow "for WELRT", "to advance WELRT", and a
            # project-specific budget/funding phrase before the amount.
            project_link = re.search(r"\b(?:for|to (?:advance|fund|build|construct|deliver|design))\s+(?:the\s+)?" + WELRT, after, re.I)
            prior_link = re.search(r"\bfor\s+(?:the\s+)?" + WELRT + r"(?: project)?\s*,?\s*(?:City Council|Council|the City|funding|budget|has|had|was|were)", before, re.I) or re.search(WELRT + r"(?: project)?(?:['’]s)?\s+(?:capital\s+|construction\s+|approved\s+)*(?:budget|funding|allocation)\b", before, re.I)
            if not (project_link or prior_link):
                return None, "financial_project_amount_link_unclear"
    if kind != "approved" and re.search(WELRT_QUERY, question, re.I):
        before, after = passage[:amount.start()], passage[amount.end():]
        project_link = re.search(r"\b(?:for|on|to (?:advance|fund|build|construct|deliver|design))\s+(?:the\s+)?" + WELRT, after, re.I)
        prior_link = re.search(r"\b(?:costs?|expenditures?|spending|funding|commitment)\s+(?:of|for|on)\s+(?:the\s+)?" + WELRT, before, re.I) or re.search(WELRT + r"(?: project)?(?:['’]s)?\s+(?:estimated\s+|actual\s+|projected\s+|capital\s+)*(?:costs?|funding|expenditures?|spending|commitment)\b", before, re.I)
        if not (project_link or prior_link):
            return None, "financial_project_amount_link_unclear"
    if kind == "estimated" and re.search(r"\b(?:actual|final|outturn)\b", question, re.I):
        return None, "actual_cost_not_established"
    if re.search(r"\b(?:total|full|overall|construction budget)\b", question, re.I) and not re.search(r"\b(?:total|full|overall|entire)\s+(?:project|construction|capital|budget|cost|funding)\b", passage, re.I):
        return None, "full_amount_not_established"
    # Explicit current/confirmed/actual claims need their own evidence; merely
    # having a recent report is not proof of a present-day approved total.
    if re.search(r"\b(?:current|currently|latest|as of today)\b", question, re.I):
        ref = settings.reference_date or datetime.now(timezone.utc).date().isoformat()
        if source_version_date(record) != ref:
            return None, "current_financial_amount_not_established"
    if re.search(r"\b(?:confirmed|exact)\b", question, re.I) and not re.search(r"\b(?:confirmed|exact)\b", passage, re.I):
        return None, "financial_certainty_not_established"
    return {"span": amount.group(), "quote": passage, "qa_score": None,
            "financial_type": kind, "record": record}, "explicit_financial_evidence"


def scope_matches(question, passage, broad=False):
    # Explicit pilot aliases. Generic topics use token overlap as a conservative
    # screening heuristic, not a general-purpose named-entity recognizer.
    if re.search(WELRT_QUERY, question, re.I):
        if not re.search(WELRT, passage, re.I):
            return False, "project_not_explicit_in_passage"
    q = re.sub(WELRT_QUERY, "", question, flags=re.I)
    qwords = {w for w in words(q) if not w.isdigit()} - {"timeline", "history", "historical", "developed", "development", "evolved", "progressed", "progress", "milestones", "milestone", "chronology", "chronological"}
    if broad or is_broad_timeline(question) or is_status_question(question):
        qwords -= BROAD_WORDS
    pwords = words(passage)
    # Small lexical overlap gate; no claim that it proves entailment.
    if qwords and not (expand_concepts(qwords) & expand_concepts(pwords)):
        return False, "no_question_term_overlap"
    years = set(re.findall(YEAR, question))
    if not years.issubset(set(re.findall(YEAR, passage))):
        return False, "requested_year_missing"
    for month in MONTHS:
        if re.search(r"\b" + month + r"\b", question, re.I) and not re.search(r"\b" + month + r"\b", passage, re.I):
            return False, "requested_month_missing"
    pair = re.search(r"\bsegments?\s+(\d+)\s*(?:and|&)\s*(\d+)\b", question, re.I)
    if pair and not re.search(r"\bsegments?\s+" + pair[1] + r"\s*(?:and|&)\s*" + pair[2] + r"\b", passage, re.I):
        return False, "requested_segment_pair_missing"
    segments = re.findall(r"\bsegment\s+(\d+)\b", question, re.I)
    for segment in segments:
        if not re.search(r"\bsegments?\s+" + segment + r"\b", passage, re.I):
            return False, "requested_segment_missing"
    return True, "scope_gate_passed"


def span_checks(question, span, passage):
    q, p = question.lower(), passage.lower()
    ok, reason = scope_matches(question, passage)
    if not ok:
        return ok, reason
    # Explicit question-type checks: these are necessary, not sufficient.
    if re.search(r"\b(how much|what amount|what cost|what price|ticket price|fare price)\b", q):
        if not re.search(r"(?:\$\s*\d|\d[\d,.]*\s*(?:million|billion|dollars|cents|cad)\b)", span, re.I):
            return False, "expected_money_span_missing"
    if re.search(r"^\s*how many\b", q) and not re.search(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b", span, re.I):
        return False, "expected_count_span_missing"
    if re.search(r"\b(when|what date|which year|what year)\b", q) and not re.search(YEAR + r"|\b(?:" + MONTH_PATTERN + r")\b", span, re.I):
        return False, "expected_date_span_missing"
    if "design" in q and re.search(r"\b(percent|percentage|stage|level)\b", q):
        if not re.search(r"\d+\s*(?:%|per\s*cent|percent)", span, re.I):
            return False, "expected_design_percentage_missing"
    if re.search(r"\b(approved|approval|adopted|authorized|authorised)\b", q):
        if not re.search(r"\b(approved|adopted|authorized|authorised|provided funding and direction)\b", p):
            return False, "approval_not_explicit"
        if re.search(r"\b(not approved|not adopted|not authorized|subject to approval|recommended approval|seeks approval|seeks council approval)\b", p):
            return False, "approval_qualified_or_negated"
    # Pilot-specific relation checks prevent matching a different kind of event.
    relation_patterns = [
        (r"\b(?:opening|opened|opening date|open to passengers)\b", r"\b(?:opening|opened|open to (?:the public|passengers)|in service|enter service)\b"),
        (r"\b(?:ribbon.cut|ribbon.cutting|ceremony)\b", r"\b(?:ribbon.cut|ribbon.cutting|ceremony)\b"),
        (r"\b(?:fare|ticket price|ticket cost)\b", r"\b(?:fare|ticket price|ticket cost)\b"),
        (r"\b(?:funding|funds|financing)\b", r"\b(?:funding|funds|financing|funded|fund|budget)\b"),
        (r"\b(?:construction contract|contractor)\b", r"\b(?:construction contract|contractor)\b"),
        (r"\b(?:completion|completed|finish)\b", r"\b(?:completion|completed|complete|finish|finished)\b"),
    ]
    for requested, required in relation_patterns:
        if re.search(requested, q) and not re.search(required, p):
            return False, "requested_relation_missing"
    if re.search(r"\b(confirmed|actual|definite|firm|guaranteed)\b", q):
        if not re.search(r"\b(confirmed|actual|definite|firm|guaranteed)\b", p) or re.search(r"\b(planned|anticipated|expected|target(?:ed)?|projected|proposed|estimated|tentative|could|may)\b", p):
            return False, "certainty_not_supported"
    if re.search(r"\b(contract|contractor)\b", q) and re.search(r"\b(won|award(?:ed)?|selected)\b", q):
        if not re.search(r"\b(awarded|won|selected)\b", p) or re.search(r"\b(preferred|proposed|planned|to be awarded|will be awarded)\b", p):
            return False, "contract_award_not_explicit"
    return True, "constraints_passed"


@lru_cache(maxsize=2)
def load_qa_reader(model_name, revision=None):
    # Local inference after the first download. Do not fall back to the old
    # answer generator on model-loading errors.
    from transformers import pipeline
    return pipeline("question-answering", model=model_name, revision=revision, device=-1)


def qa_prediction(question, passage, settings, reader=None):
    reader = reader if reader is not None else load_qa_reader(settings.qa_model, settings.qa_revision)
    prediction = reader(question=question, context=passage, top_k=1,
                        handle_impossible_answer=True, max_answer_len=40)
    if isinstance(prediction, list):
        prediction = prediction[0] if prediction else {}
    return prediction


def is_broad_timeline(question):
    return bool(re.search(r"\b(timeline|chronology|history of|over time|how has .+? (?:developed|evolved|progressed)|development (?:process|history)|project development)\b", question, re.I)) and not re.search(YEAR, question) and not re.search(r"^\s*(?:who|when|where|why|did|is|are|was|were)\b", question, re.I) and not re.search(r"\b(?:cost|funding|budget|percentage|contract|ridership|fare|consultation)\b", question, re.I)


BROAD_WORDS = set("process like current currently stage status latest phase now today far along update updates development project progress progressed progressing stand stands standing reached reach come coming going moving moved ahead happening happen point position state situation overview summary overall so recent recently getting getting-on get been done work works completed completion advancement advanced advancing evolved evolution developed timeline milestones history historical chronology chronological".split())


def broad_intent_eligible(question):
    # Keep dates, quantities, actors, procurement, opening events and other
    # specific requests on the factual path, not the broad-summary path.
    return not re.search(YEAR, question) and not re.search(
        r"^\s*(?:who|when|where was|why|did|is|are|was|were|will|can|could|should)\b|\b(?:how much|how many|percentage|percent|what date|who|when|why|contract|fare|ridership|opening|ceremony|ribbon|cost|budget|funding|segment\s+\d)\b", question, re.I)


def is_status_question(question):
    return broad_intent_eligible(question) and bool(re.search(
        r"\b(?:(?:current|development|latest|present) (?:stage|status|phase)|latest progress|what (?:stage|phase) .+? (?:at|in|reached)|how far (?:along|has|have|is)|where (?:does|is) .+? (?:stand|at)|what(?:'s| is) happening .+? now|where .+? stand(?:s)? now)\b", question, re.I))


def semantic_broad_intent(question, model):
    """Experimental semantic fallback for broad pilot paraphrases only.
    Prototypes are routing examples, not corpus facts. Scores uncalibrated.
    Explicit factual requests and queries with unrecognized qualifiers stay general.
    """
    if not broad_intent_eligible(question) or not re.search(WELRT_QUERY, question, re.I):
        return "general"
    remaining = words(re.sub(WELRT_QUERY, "", question, flags=re.I)) - BROAD_WORDS
    if remaining:
        return "general"
    text = re.sub(WELRT_QUERY, "the project", question, flags=re.I)
    examples = ["What stage has the project reached?", "Where does the project stand now?", "How far along is the project?", "How has the project developed over time?", "What is the history of the project?", "Describe the project's development process."]
    vectors = model.encode([text] + examples, convert_to_numpy=True, normalize_embeddings=True)
    scores = np.asarray(vectors[1:]) @ np.asarray(vectors[0])
    status, timeline = float(max(scores[:3])), float(max(scores[3:]))
    if max(status, timeline) < 0.55 or abs(status - timeline) < 0.08:
        return "general"
    return "status" if status > timeline else "timeline"


def status_excerpt(question, passage, record, settings, preceding=""):
    # Do not use short QA spans for a broad project-status question. Require
    # an explicit stage/action statement in the sentence, not merely a title.
    # The pilot-specific subject check is intentionally conservative.
    if re.search(WELRT_QUERY, question, re.I):
        scoped = bool(re.search(WELRT, passage, re.I))
        # Only a narrow explicit reference to the full LRT can inherit scope
        # from the immediately preceding sentence in the same chunk.
        scoped = scoped or bool(re.search(r"\b(?:construction timelines for the full LRT project|full LRT project)\b", passage, re.I) and re.search(WELRT, preceding, re.I))
        if not scoped or not scope_matches(question, preceding + " " + passage, broad=True)[0]:
            return None
    elif not scope_matches(question, passage, broad=True)[0]:
        return None
    if len(passage.split()) < 7 or len(passage) > 900 or not re.search(r"[.!?]$", passage):
        return None
    if re.search(r"^\s*(?:subject to (?:council )?approval|progress the city|the most recent report on)", passage, re.I):
        return None
    if re.search(r"\b(?:board reports|reports city of toronto reports|further information|see attachment|is comprised of|has been divided into)\b", passage, re.I):
        return None
    # Stage evidence rather than generic funding/roadwork/meeting mentions.
    stage = re.search(r"\b(?:design|engineering|constructability|construction|procurement|enabling works|early works|phasing and delivery plan)\b", passage, re.I)
    action = re.search(r"\b(?:completed|completion|advanced|advancing|underway|ongoing|in progress|remains|being designed|being advanced|undetermined|pending|scheduled|approved|approve|authorized|authorize|readiness|ready to begin|progress on)\b", passage, re.I)
    if not stage or not action:
        return None
    # Dates of reports and plans are not proof that the work occurred.
    # Require an identifiable reporting/event date, not a guessed current date.
    parsed = date_interval(passage)
    meta = safe_text(record.get("normalized_date")) or safe_text(record.get("V01_Date"))
    try:
        reported = date.fromisoformat(meta[:10])
    except ValueError:
        reported = None
    ref = date.fromisoformat(settings.reference_date) if settings.reference_date else datetime.now(timezone.utc).date()
    if reported and reported > ref:
        return None
    if not reported and (not parsed or parsed[0] > ref):
        return None
    label = (f"{parsed[2]} (date mentioned in source)" if parsed and (not reported or parsed[0] > reported) and parsed[0] <= ref else f"Reported {reported.isoformat()}")
    # A living page can contain later explicitly dated events than its metadata.
    # Keep both dates distinct rather than silently treating metadata as event date.
    sort = max(reported or date.min, parsed[0] if parsed and parsed[0] <= ref else date.min)
    return {"quote": passage, "record": record, "span": passage, "qa_score": None,
            "date_label": label, "sort_date": sort.isoformat()}



def date_interval(sentence):
    # A quarter is more precise than a year and must not be classified as
    # current merely because the reference date is in the same calendar year.
    quarter = re.search(r"\bQ([1-4])\s+((?:19|20)\d{2})\b", sentence, re.I)
    if quarter and len(re.findall(YEAR, sentence)) == 1:
        q, year = int(quarter[1]), int(quarter[2])
        month = q * 3
        return date(year, month-2, 1), date(year, month, monthrange(year, month)[1]), quarter.group()
    # Do not use the source publication date as the event date.
    pattern = rf"\b(?:({MONTH_PATTERN})\s+(?:(\d{{1,2}}),?\s+)?((?:19|20)\d{{2}})|((?:19|20)\d{{2}})-(\d{{2}})-(\d{{2}})|((?:19|20)\d{{2}}))\b"
    matches = list(re.finditer(pattern, sentence, re.I))
    if len(matches) != 1:
        return None
    m = matches[0]
    try:
        if m[1]:
            year, month = int(m[3]), MONTHS.index(m[1].title()) + 1
            if m[2]:
                start = end = date(year, month, int(m[2]))
            else:
                start = date(year, month, 1); end = date(year, month, monthrange(year, month)[1])
        elif m[4]:
            start = end = date(int(m[4]), int(m[5]), int(m[6]))
        else:
            year = int(m[7]); start, end = date(year, 1, 1), date(year, 12, 31)
        return start, end, m.group()
    except ValueError:
        return None


def timeline_event(question, passage, record, settings):
    if not scope_matches(question, passage, broad=True)[0]:
        return None
    if not re.search(r"[.!?]$", passage) or re.search(r"\b(?:decision type:|committee recommendations|board reports|provided below|see attachment)\b", passage, re.I):
        return None
    parsed = date_interval(passage)
    if not parsed:
        return None
    start, end, label = parsed
    if not re.search(r"\b(approved|adopted|reported|completed|advanced|authorized|authorised|announced|provided|began|started|launched|scheduled|planned|expected|anticipated|underway|ongoing|targeted|directed|will)\b", passage, re.I):
        return None
    ref = date.fromisoformat(settings.reference_date) if settings.reference_date else datetime.now(timezone.utc).date()
    future_cue = bool(re.search(r"\b(scheduled|planned|expected|anticipated|targeted|projected|will|proposed|report back|subject to)\b", passage, re.I))
    if end < ref:
        group = "PAST"
        note = "Historical plan/target; completion not established" if future_cue else ""
    elif start > ref and future_cue:
        group = "FUTURE / SCHEDULED"
        note = "Reported plan or target, not a guarantee"
    elif start <= ref <= end:
        group = "PRESENT / CURRENT PERIOD"
        note = "Dated to the current period; live status not verified"
    else:
        return None
    return {"date_label": label, "sort_date": start.isoformat(), "group": group,
            "note": note, "quote": passage, "record": record}


def split_question(question):
    # Only split explicit coordinated interrogatives. No invented subquestions.
    parts = re.split(r"\s*(?:;|\band\b)\s*(?=(?:what|which|who|when|where|how|why|did|was|were|is|are|has|have)\b)", question, flags=re.I)
    return [p.strip(" ,?") + "?" for p in parts if p.strip(" ,?")]


def evaluate_part(question, evidence, settings, reader=None, intent=None):
    """Return candidate checks and supported extracts for one question.
    A high similarity score alone is never sufficient for a factual answer.
    """
    intent = intent or classify_query_intent(question)
    timeline = intent == "timeline" and broad_intent_eligible(question)
    status_query = intent == "status" and broad_intent_eligible(question)
    financial_query = intent == "financial"
    decisions, accepted = [], []
    if not evidence:
        return {"question": question, "intent": intent, "accepted": [], "checks": [], "reason": "no_retrievable_evidence", "timeline": timeline}
    eligible = [r for r in evidence if float(r.get("semantic_score", -1)) >= settings.min_top_semantic_score]
    if not eligible:
        return {"question": question, "intent": intent, "accepted": [], "checks": [], "reason": "below_relevance_threshold", "timeline": timeline}
    if not timeline and re.match(r"^\s*(?:did|does|do|is|are|was|were|has|have|had|can|could|will|would|should|why)\b", question, re.I):
        return {"question": question, "intent": intent, "accepted": [], "checks": [], "reason": "question_type_not_validated", "timeline": False}
    for record in eligible:
        check = {"chunk_id": record.get("chunk_id"), "semantic_score": record.get("semantic_score"), "qa_score": None, "reason": ""}
        decisions.append(check)
        if not source_link(record):
            check["reason"] = "missing_source_url"; continue
        context = safe_text(record.get("chunk_text"))
        if not context:
            check["reason"] = "empty_passage"; continue
        if financial_query:
            extracts, reasons = [], []
            for match in passage_sentences(context):
                item, reason = financial_excerpt(question, match.group().strip(), record, settings)
                if item:
                    extracts.append(item)
                else:
                    reasons.append(reason)
            check["financial_rejection_reasons"] = reasons
            check["reason"] = "explicit_financial_evidence" if extracts else (reasons[0] if len(reasons) == 1 else "no_explicit_financial_evidence")
            accepted.extend(extracts[:settings.max_sentences_per_source]); continue
        if status_query:
            matches = [m.group().strip() for m in passage_sentences(context)]
            extracts = [status_excerpt(question, sentence, record, settings, matches[i-1] if i else "") for i, sentence in enumerate(matches)]
            extracts = [e for e in extracts if e is not None]
            check["reason"] = "explicit_stage_evidence" if extracts else "no_explicit_stage_evidence"
            accepted.extend(extracts[:settings.max_sentences_per_source]); continue
        if timeline:
            events = [timeline_event(question, m.group().strip(), record, settings) for m in passage_sentences(context)]
            events = [e for e in events if e is not None]
            check["reason"] = "dated_event_found" if events else "no_explicit_scoped_event"
            accepted.extend(events[:settings.max_sentences_per_source]); continue
        scope, why = scope_matches(question, context)
        if not scope:
            check["reason"] = why; continue
        pred = qa_prediction(question, context, settings, reader)
        span = safe_text(pred.get("answer")); score = float(pred.get("score", 0))
        check["qa_score"] = score if math.isfinite(score) else None
        check["candidate_span"] = span
        if not span:
            check["reason"] = "qa_no_answer"; continue
        if not math.isfinite(score) or score < settings.min_qa_score:
            check["reason"] = "below_qa_threshold"; continue
        start, end = pred.get("start"), pred.get("end")
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(context) or context[start:end].strip() != span:
            check["reason"] = "span_not_exact_source_text"; continue
        # Require the evidence constraints in the sentence containing the answer,
        # not somewhere else in the chunk. Reject cross-sentence spans.
        quote = next((m.group().strip() for m in passage_sentences(context) if m.start() <= start and end <= m.end()), "")
        if not quote:
            check["reason"] = "span_without_single_sentence_context"; continue
        ok, why = span_checks(question, span, quote)
        check["reason"] = why
        if ok:
            accepted.append({"span": span, "quote": quote, "qa_score": score, "record": record})
    if timeline:
        accepted.sort(key=lambda a: (a["sort_date"], a["quote"]))
        seen = set(); accepted = [a for a in accepted if not (a["quote"].casefold() in seen or seen.add(a["quote"].casefold()))]
        limit = settings.max_timeline_events
        if len(accepted) > limit:
            groups = [[e for e in accepted if e["group"] == g] for g in ("PAST", "PRESENT / CURRENT PERIOD", "FUTURE / SCHEDULED")]
            anchors = ([groups[0][-1]] if groups[0] else []) + (groups[1][-1:] if groups[1] else []) + (groups[2][:1] if groups[2] else [])
            chosen = anchors[:limit]
            for event in accepted:
                if len(chosen) >= limit:
                    break
                if event not in chosen:
                    chosen.append(event)
            accepted = sorted(chosen, key=lambda a: (a["sort_date"], a["quote"]))
    elif financial_query:
        # Prefer primary records, then retrieval score; retain distinct amounts
        # and financial categories, never sum them or call one the latest total.
        primary = {"secure.toronto.ca", "www.toronto.ca", "toronto.ca", "www.ttc.ca", "ttc.ca"}
        accepted.sort(key=lambda a: (source_domain(source_link(a["record"])) in primary, a["record"].get("retrieval_score", 0), len(a["quote"])), reverse=True)
        seen = set()
        unique = []
        for a in accepted:
            # Only collapse equivalent general project approvals within the
            # same source/version. Distinct purposes or years are preserved.
            generic = a["financial_type"] == "approved" and re.search(WELRT, a["quote"], re.I) and not re.search(r"\b(?:segment|construction|design|early works|enabling works|phase|additional|increase|year|(?:19|20)\d{2})\b", a["quote"], re.I)
            key = (source_link(a["record"]), source_version_date(a["record"]), a["financial_type"], monetary_key(a["span"])) if generic else (a["quote"].casefold(),)
            if key not in seen:
                seen.add(key)
                unique.append(a)
        accepted = unique
        accepted = accepted[:settings.max_synthesis_sources]
    elif status_query:
        accepted.sort(key=lambda a: (a["sort_date"], a["record"].get("retrieval_score", 0)), reverse=True)
        seen = set(); accepted = [a for a in accepted if not (a["quote"].casefold() in seen or seen.add(a["quote"].casefold()))]
        accepted = accepted[:settings.max_synthesis_sources]
    else:
        accepted.sort(key=lambda a: (a["qa_score"], a["record"].get("retrieval_score", 0)), reverse=True)
        # Deduplicate exact extracts, preserve distinct evidence (including disagreement).
        seen = set(); accepted = [a for a in accepted if not (a["quote"].casefold() in seen or seen.add(a["quote"].casefold()))]
        accepted = accepted[:settings.max_synthesis_sources]
    missing_types = sorted(requested_financial_types(question, explicit_only=True) - {a["financial_type"] for a in accepted}) if financial_query and accepted else []
    return {"question": question, "intent": intent, "accepted": accepted, "checks": decisions,
            "missing_financial_types": missing_types,
            "reason": "partial_financial_evidence" if missing_types else "validated_candidate_found" if accepted else "no_passage_passed_answerability_checks", "timeline": timeline}


def suggested_sources(question, settings):
    # Administrator-curated URLs only. No live web search or invented links.
    results = []
    for pattern, links in settings.source_suggestions.items():
        if re.search(pattern, question, re.I):
            for link in links:
                url = safe_text(link.get("url")); parsed = urlparse(url)
                if parsed.scheme in {"http", "https"} and parsed.netloc and link not in results:
                    results.append(link)
    return results


def render_part(part, settings):
    if not part["accepted"]:
        if part["reason"] == "question_type_not_validated":
            return "I could not establish an answer to this question from the available records."
        return "The available records do not provide enough information to answer this question reliably."
    if part["timeline"]:
        lines = ["**Project timeline**"]
        for group in ("PAST", "PRESENT / CURRENT PERIOD", "FUTURE / SCHEDULED"):
            events = [e for e in part["accepted"] if e["group"] == group]
            lines.append(f"**{group}**")
            if not events:
                lines.append("No dated events identified in the retrieved evidence for this period.")
            for e in events:
                lines.append(f"- **{e['date_label']}** — {e['quote']} {citation(e['record'], settings)}" + (f" ({e['note']})" if e['note'] else ""))
        return "\n\n".join(lines)
    if part["intent"] == "financial":
        lines = []
        for kind, label in FINANCE_LABELS.items():
            items = [e for e in part["accepted"] if e["financial_type"] == kind]
            if items:
                lines.append(f"**{label}**")
                for e in items:
                    lines.append(f"- {e['quote']} {citation(e['record'], settings)}")
        missing = part.get("missing_financial_types", [])
        if missing:
            lines.append("The available records do not establish the requested " + ", ".join(FINANCE_LABELS[k].lower() for k in missing) + ".")
        lines.append("The cited amounts should not be assumed to represent the current total construction budget or added together.")
        return "\n\n".join(lines)
    if part["intent"] == "status":
        lines = ["**Project status as reported in the available records**"]
        for e in part["accepted"]:
            lines.append(f"- **{e['date_label']}:** {e['quote']} {citation(e['record'], settings)}")
        lines.append("These records describe progress at the dates indicated; subsequent changes are not established here.")
        return "\n\n".join(lines)
    # Preserve the answer in context instead of displaying bare QA spans as
    # independent conclusions. Distinct extracts do not imply agreement.
    return "\n\n".join(f"- {e['quote']} {citation(e['record'], settings)}" for e in part["accepted"])


def assemble_result(question, parts, evidence, settings):
    n = sum(bool(p["accepted"]) for p in parts)
    status = SUPPORTED if n == len(parts) and n and not any(p.get("missing_financial_types") for p in parts) else PARTIAL if n else INSUFFICIENT
    sections = []
    for p in parts:
        prefix = f"**{p['question']}**\n\n" if len(parts) > 1 else ""
        sections.append(prefix + render_part(p, settings))
    if status != SUPPORTED:
        links = suggested_sources(question, settings)
        if links:
            sections.append("**Potential sources for further investigation (not verified answers):**\n\n" + "\n".join(f"- [{l['label']}]({l['url']})" for l in links))
    return {"question": question, "intent": parts[0]["intent"] if len(parts) == 1 else "multiple", "status": status,
            "answer": "\n\n".join(sections), "parts": parts, "evidence": evidence,
            "top_semantic_score": max((r.get("semantic_score", -1) for r in evidence), default=None)}


def append_log(path, row):
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    except (OSError, ValueError) as exc:
        warnings.warn(f"Could not write log {path}: {exc}", RuntimeWarning)


def log_result(result, settings):
    if not settings.enable_query_log:
        return
    row = {"timestamp": datetime.now(timezone.utc).isoformat(), "agent_version": AGENT_VERSION,
           "embedding_model": settings.embedding_model, "qa_model": settings.qa_model,
           "qa_revision": settings.qa_revision, "semantic_threshold": settings.min_top_semantic_score,
           "qa_threshold": settings.min_qa_score, "reference_date": settings.reference_date or datetime.now(timezone.utc).date().isoformat(),
           **result}
    append_log(settings.index_dir / settings.query_log_file, row)
    if result["status"] != SUPPORTED:
        append_log(settings.index_dir / settings.void_log_file, {**row, "candidate_void": True,
            "void_reasons": [p["reason"] for p in result["parts"] if not p["accepted"] or p.get("missing_financial_types")],
            "review_status": "candidate_void_needs_review"})


def search(question, model, index, chunks, settings, reader=None):
    """Shared CLI/UI entry point; exactly one validated answer path."""
    if not safe_text(question):
        raise ValueError("Enter a non-empty question.")
    parts, evidence = [], []
    for part in split_question(question):
        intent, records = retrieve_evidence(part, model, index, chunks, settings)
        evidence.extend(records)
        parts.append(evaluate_part(part, records, settings, reader, intent=intent))
    result = assemble_result(question, parts, evidence, settings)
    log_result(result, settings)
    return result


def answer_question(question, model, index, chunks, settings):
    return search(question, model, index, chunks, settings)["answer"]


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Closed-corpus civic search agent with deterministic "
            "extractive QA validation and clickable citations."
        )
    )

    parser.add_argument(
        "--index-dir",
        type=str,
        default="",
        help="Directory containing chunks.jsonl and faiss.index.",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="Optional JSON configuration file.",
    )

    parser.add_argument(
        "--question",
        "-q",
        type=str,
        default="",
        help="Ask one question and exit; omit for interactive mode.",
    )

    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Disable query and candidate-void JSONL logging.",
    )

    args = parser.parse_args()

    settings = build_settings(args)

    print("Loading retrieval system...")
    print(f"Index directory: {settings.index_dir}")

    model, index, chunks = load_retrieval_system(settings)

    print(f"Loaded {len(chunks)} chunks.")
    print(
        "Answer mode: local extractive QA + conservative evidence checks "
        "(no LLM API required)"
    )

    if args.question:
        answer = answer_question(
            args.question,
            model,
            index,
            chunks,
            settings,
        )
        print("\n" + answer)
        return

    print("\nInteractive mode. Type 'exit' to quit.")

    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() in {"exit", "quit", "q"}:
            break

        if not question:
            continue

        try:
            answer = answer_question(
                question,
                model,
                index,
                chunks,
                settings,
            )

            print("\nAnswer:\n")
            print(answer)

        except Exception as exc:
            print(
                "\nERROR:",
                type(exc).__name__,
                str(exc),
            )


if __name__ == "__main__":
    main()
