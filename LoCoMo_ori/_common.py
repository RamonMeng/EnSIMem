from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from llm import OpenAIClient, VLLMClient


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
ATOMIC_FIELDS = (
    "entity",
    "entity_type",
    "property",
    "value",
    "condition_property",
    "condition_value",
)
FIELD_WEIGHTS = {
    "entity": 0.25,
    "entity_type": 0.08,
    "property": 0.22,
    "value": 0.18,
    "condition_property": 0.12,
    "condition_value": 0.15,
}
ENTITY_TYPES = {"person", "organization", "place", "object", "event", "activity", "concept", "other"}
THEME_TYPES = {"entity", "event", "topic"}
PLACEHOLDER_RE = re.compile(r"^\$(h\d+)\.bridge$")
QUERY_CONDITION_PROPERTIES = {
    "",
    "after",
    "before",
    "during",
    "because_of",
    "while",
    "when",
    "for",
    "at",
    "with",
    "since",
    "until",
    "if",
    "without",
    "about",
    "following",
}

# Kept for compatibility with older checkpoints.  New runs do not use a
# hand-written property ontology: the prompt chooses the semantic head and
# the embedding scorer handles ordinary paraphrase.
PROPERTY_FAMILIES = (
    # ``activity`` is intentionally a standalone last-resort predicate.
    frozenset({"attend", "participate", "participation", "join"}),
    frozenset({"travel", "fly_to", "drive_to", "go_to", "take_flight", "visit", "visited", "be_in", "be_at"}),
    frozenset({"camp", "camping"}),
    frozenset({"volunteer", "volunteering"}),
    frozenset({"paint", "painting", "draw", "drawing", "make_art", "create_art"}),
    frozenset({"research", "explore", "investigate", "look_into"}),
    frozenset({"support", "help", "assist", "encourage", "back"}),
    frozenset({"preference", "prefer", "like", "enjoy"}),
    frozenset({"identity", "status", "attribute"}),
    frozenset({"move", "relocate", "relocation"}),
    frozenset({"time", "date", "year", "period"}),
    frozenset({"location", "place"}),
    frozenset({"have", "own", "possess"}),
    frozenset({"relationship", "family"}),
    frozenset({"read", "book", "has_book"}),
    frozenset({"birthday", "celebrate"}),
    frozenset({"learn", "study", "teach"}),
    frozenset({"buy", "purchase"}),
    # Surface predicates emitted by GPT sometimes include a speaker/object
    # projection prefix (``personfeel``) or a generic wording (``decision``).
    # These are safe paraphrase families, not permission to match arbitrary
    # activity records.
    frozenset({"feel", "feeling", "emotion", "sentiment", "personfeel"}),
    frozenset({"recognize", "recognized", "recognition", "noticed_by", "personrecognize", "personnoticed_by"}),
    frozenset({"advise", "advice", "personadvice", "personadvise"}),
    frozenset({"offer", "offer_help", "personoffer_help"}),
    frozenset({"favorite_dance_style", "dance_style", "persondance_style", "personfavorite_dance_style"}),
    frozenset({"say", "mention", "quote", "quote_owner", "mentioned", "statement", "acknowledge", "compliment", "promise"}),
    frozenset({"collaborate", "collaboration", "compare", "share_challenges", "desire", "want", "wish", "aspiration"}),
    frozenset({"decision", "plan", "intent", "goal", "start_business", "plan_start_business", "career_goal"}),
)
CONTROLLED_PROPERTIES = frozenset(item for family in PROPERTY_FAMILIES for item in family)

# ``activity`` is a legacy representation found in older Step-3 indexes.  It
# is never a semantic equivalent of a specific predicate.  Retrieval may use
# it only as a value-gated compatibility path (for example
# ``research:value=research`` against an old ``activity:value=research`` row).
GENERIC_INDEX_PROPERTIES = frozenset({"activity", "event", "thing", "other"})

GENERIC_QUERY_VALUES = {
    "book", "art", "family", "kids", "kid", "child", "children", "event", "activity",
    "person", "object", "thing", "location", "team", "group", "time", "favorite",
}

GENERIC_ANCHOR_VALUES = frozenset(GENERIC_QUERY_VALUES)


def is_generic_query_value(property_value: Any, value: Any) -> bool:
    """Return whether an anchor value is merely a copy of its predicate.

    A copied predicate carries no additional discriminative information.
    """
    value_norm = normalize(value)
    if not value_norm:
        return False
    if value_norm in GENERIC_ANCHOR_VALUES:
        return True
    prop_norm = normalize_property(property_value).replace("_", " ")
    if not prop_norm:
        return False
    compact_prop = prop_norm.replace(" ", "")
    return value_norm in {prop_norm, compact_prop}


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(destination)


def add_vllm_arguments(parser: Any) -> None:
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen3-32B")
    parser.add_argument("--provider", choices=("vllm", "openai"), default="vllm")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--timeout", type=int, default=180)


def make_client(args: Any) -> VLLMClient:
    if args.provider == "openai":
        import os
        key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise ValueError("--provider openai requires OPENAI_API_KEY or --api-key")
        return OpenAIClient(args.base_url, args.model, key, args.timeout)
    return VLLMClient(args.base_url, args.model, args.api_key or "EMPTY", args.timeout)


def normalize(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def normalize_property(value: Any) -> str:
    text = normalize(value).replace("-", "_").replace(" ", "_")
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9_]+", "", text)).strip("_")


QUERY_STOPWORDS = frozenset(
    "a an the and or but if then than to of for from in on at by with about as into "
    "is are was were be been being do does did have has had can could would should "
    "will may might what when where why who which how much many more most any all "
    "my your his her their our its this that these those i me we you they them "
    "both common really just please tell"
    .split()
)

def query_content_terms(question: str) -> list[str]:
    """Extract bounded lexical cues for a recall-only episode fallback.

    The function intentionally excludes question grammar and keeps explicit
    nouns/proper names.  It is not used as an answer generator.
    """
    raw = normalize(question)
    tokens = [
        token
        for token in re.findall(r"[a-z0-9]+", raw)
        if len(token) >= 3 and token not in QUERY_STOPWORDS
    ]
    terms: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        term = normalize(term)
        if len(term) < 3 or term in QUERY_STOPWORDS or term in seen:
            return
        seen.add(term)
        terms.append(term)

    for token in tokens:
        add(token)
    # Preserve discriminative adjacent phrases directly present in the query.
    for size in (4, 3, 2):
        for index in range(len(tokens) - size + 1):
            phrase_tokens = tokens[index : index + size]
            if any(token in QUERY_STOPWORDS for token in phrase_tokens):
                continue
            add(" ".join(phrase_tokens))
    return terms


def rank_episodes_for_answer(question: str, episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Put lexical/query-relevant episodes first without dropping any evidence."""
    if len(episodes) <= 1:
        return list(episodes)
    query_entity, _ = _query_entity(question)
    subject = normalize(query_entity)
    # Speaker names occur in almost every serialized episode header. They are
    # already enforced by the structured retrieval gate, so exclude them from
    # lexical relevance scoring.
    terms = [term for term in query_content_terms(question) if normalize(term) != subject]

    def occurrence(text: str, term: str) -> int:
        if " " in term:
            return len(re.findall(rf"\b{re.escape(term)}\b", text))
        return len(re.findall(rf"\b{re.escape(term)}[a-z]*\b", text))

    document_frequency = {
        term: sum(
            1
            for episode in episodes
            if occurrence(normalize(episode.get("text", "")), term) > 0
        )
        for term in terms
    }
    episode_count = max(1, len(episodes))
    scored = []
    for position, episode in enumerate(episodes):
        text = normalize(episode.get("text", ""))
        score = sum(
            4 * occurrence(text, term)
            * (1.0 + math.log((episode_count + 1) / (document_frequency.get(term, 0) + 1)))
            for term in terms if " " in term
        )
        score += sum(
            occurrence(text, term)
            * (1.0 + math.log((episode_count + 1) / (document_frequency.get(term, 0) + 1)))
            for term in terms if " " not in term
        )
        scored.append((-score, position, episode))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [episode for _, _, episode in scored]


def broaden_property(value: Any) -> str:
    """Normalize the model-emitted predicate without imposing an ontology.

    Semantic granularity is decided by the extraction/planning prompts.  This
    boundary only makes a label safe as a JSON/index key (case, punctuation,
    and whitespace); it must not rewrite one predicate into another.  That
    keeps the method open-ended rather than encoding a benchmark-specific
    canonical vocabulary.
    """
    return normalize_property(value)


def canonical_query_property(value: Any) -> str:
    # Backward-compatible function name for callers of older checkpoints.
    # Deliberately no alias/canonical mapping is performed here.
    return normalize_property(value)


def infer_surface_predicate(question: str) -> str:
    """Compatibility shim; semantic predicates come only from the generated plan."""
    del question
    return ""


def infer_surface_value(question: str, predicate: str) -> str:
    """Compatibility shim; answer-bearing values are never inferred in code."""
    del question, predicate
    return ""


def sanitize_generic_query_values(question: str, plan: dict[str, Any]) -> dict[str, Any]:
    """Remove only values that duplicate their own predicate."""
    del question
    result = json.loads(json.dumps(plan, ensure_ascii=False))
    for hop in result.get("hops", []):
        anchor = hop.get("anchor") or {}
        if is_generic_query_value(anchor.get("property", ""), anchor.get("value", "")):
            anchor["value"] = ""
    for item in result.get("required_properties", []):
        if not isinstance(item, dict):
            continue
        prop = item.get("broad_property") or item.get("property") or ""
        if is_generic_query_value(prop, item.get("value", "")):
            item["value"] = ""
    return result


def specialize_index_property(property_value: str, value: str) -> str:
    """Compatibility shim; predicate meaning comes from extraction."""
    del value
    return normalize_property(property_value)


def enforce_minimum_sufficient_predicates(question: str, plan: dict[str, Any]) -> dict[str, Any]:
    """Compatibility shim that performs no semantic or answer-specific rewrite."""
    return sanitize_generic_query_values(question, plan)


def _query_entity(question: str) -> tuple[str, str]:
    """Return an explicitly named person used as a query subject.

    This helper is intentionally conservative.  It is used only to add a
    recall-preserving navigation handle when a model plan is too generic; it
    never fabricates an answer entity. Possessive forms are normalized to
    their bare entity.
    """
    excluded = {
        "what", "when", "where", "why", "who", "which", "how", "can", "could",
        "would", "did", "does", "do", "is", "are", "was", "were", "should",
        "please", "tell", "my", "the", "i", "we",
    }
    for candidate in re.findall(r"\b[A-Z][A-Za-z'-]+\b", str(question or "")):
        if candidate.lower() not in excluded:
            # Possessive forms name the same entity as the bare person name.
            candidate = re.sub(r"['’]s$", "", candidate, flags=re.IGNORECASE)
            if candidate:
                return candidate, "person"
    if re.search(r"\b(my|i|we|the user)\b", str(question or ""), flags=re.IGNORECASE):
        return "user", "person"
    return "", ""


def _query_entities(question: str) -> list[str]:
    """Return all explicit person-name candidates in question order."""
    excluded = {
        "what", "when", "where", "why", "who", "which", "how", "can", "could",
        "would", "did", "does", "do", "is", "are", "was", "were", "should",
        "please", "tell", "my", "the", "i", "we", "user", "both", "have",
    }
    result: list[str] = []
    for candidate in re.findall(r"\b[A-Z][A-Za-z'-]+\b", str(question or "")):
        candidate = re.sub(r"['’]s$", "", candidate, flags=re.IGNORECASE)
        if candidate and candidate.lower() not in excluded and candidate not in result:
            result.append(candidate)
    return result


def augment_query_plan_with_surface_constraints(question: str, plan: dict[str, Any]) -> dict[str, Any]:
    """Compatibility no-op: query semantics are produced by the model plan."""
    del question
    return json.loads(json.dumps(plan, ensure_ascii=False))


def normalize_condition_property(value: Any) -> str:
    """Keep condition predicates within the retrieval vocabulary."""
    prop = normalize_property(value)
    aliases = {
        "through": "during",
        "in": "during",
        "around": "during",
        "by": "before",
        "of": "about",
        "like": "with",
        "to": "for",
        "valid_time": "when",
    }
    prop = aliases.get(prop, prop)
    return prop if prop in QUERY_CONDITION_PROPERTIES else ""


def select_questions(qa: list[dict[str, Any]], per_category: int) -> list[dict[str, Any]]:
    if per_category <= 0:
        return list(qa)
    counts: dict[int, int] = {}
    selected = []
    for item in qa:
        category = int(item.get("category", 0))
        if counts.get(category, 0) >= per_category:
            continue
        selected.append(item)
        counts[category] = counts.get(category, 0) + 1
    return selected


def evidence_text(turn: dict[str, Any], include_image_captions: bool) -> str:
    text = str(turn.get("text", ""))
    # Preserve every source field that can help bind a turn to an image.  The
    # caption and retrieval query are textual auxiliary evidence; the URL is
    # shown for auditability but is explicitly opaque to the language model.
    # Keeping these fields in the same rendered turn makes the information
    # available consistently to Step 3 extraction and Step 6 answering.
    if not include_image_captions:
        return text
    parts = [text]
    seen: set[str] = set()
    for key, label in (
        ("blip_caption", "Image caption"),
        ("image_caption", "Image caption"),
        ("caption", "Image caption"),
        ("query", "Image retrieval query"),
        ("img_url", "Image URL"),
    ):
        raw = turn.get(key, "")
        values = raw if isinstance(raw, list) else [raw]
        for value in values:
            candidate = str(value or "").strip()
            if not candidate or candidate in seen:
                continue
            seen.add(candidate)
            parts.append(f"[{label}: {candidate}]")
    return "\n".join(parts)


def format_turns(turns: list[dict[str, Any]], include_image_captions: bool) -> str:
    return "\n".join(
        f"{turn.get('speaker', 'Unknown')} [{turn.get('dia_id', '')}]: "
        f"{evidence_text(turn, include_image_captions)}"
        for turn in turns
    )


def construct_theme_episodes(session: dict[str, Any], raw_segments: Any) -> list[dict[str, Any]]:
    """Validate a complete contiguous partition and construct immutable theme episodes."""
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("segments must be a non-empty list")
    turns = [dict(turn) for turn in session["turns"]]
    dia_ids = [str(turn.get("dia_id", "")) for turn in turns]
    if not all(dia_ids) or len(set(dia_ids)) != len(dia_ids):
        raise ValueError("session dia_ids must be non-empty and unique")
    positions = {dia_id: position for position, dia_id in enumerate(dia_ids)}
    expected_start, validated = 0, []
    for number, raw in enumerate(raw_segments, 1):
        if not isinstance(raw, dict):
            raise ValueError(f"segment {number} is not an object")
        start_id, end_id = str(raw.get("start_dia_id", "")), str(raw.get("end_dia_id", ""))
        if start_id not in positions or end_id not in positions:
            raise ValueError(f"segment {number} uses an unknown boundary")
        start, end = positions[start_id], positions[end_id]
        if start != expected_start:
            raise ValueError(f"segment {number} must start at {dia_ids[expected_start]}")
        if end < start:
            raise ValueError(f"segment {number} ends before it starts")
        theme = str(raw.get("theme", "")).strip()
        theme_type = normalize(raw.get("theme_type"))
        if not theme or theme_type not in THEME_TYPES:
            raise ValueError(f"segment {number} has an invalid theme or theme_type")
        validated.append((start, end, {**raw, "theme": theme, "theme_type": theme_type}))
        expected_start = end + 1
    if expected_start != len(turns):
        raise ValueError(f"partition stops before {dia_ids[-1]}")

    episodes = []
    for number, (start, end, segment) in enumerate(validated, 1):
        selected = turns[start : end + 1]
        selected_ids = [str(turn["dia_id"]) for turn in selected]
        episode_id = f"{session['conversation_id']}::{session['session_id']}::episode_{number:03d}"
        text = "\n".join(
            [
                f"Episode timestamp: {session.get('observed_at', '')}",
                f"Theme: {segment['theme']} ({segment['theme_type']})",
                format_turns(selected, bool(session.get("include_image_captions"))),
            ]
        )
        episodes.append(
            {
                "episode_id": episode_id,
                "conversation_id": session["conversation_id"],
                "session_id": session["session_id"],
                "episode_number": number,
                "observed_at": session.get("observed_at", ""),
                "theme": segment["theme"],
                "theme_type": segment["theme_type"],
                "theme_description": str(segment.get("theme_description", "")).strip(),
                "boundary_reason": str(segment.get("boundary_reason", "")).strip(),
                "start_dia_id": selected_ids[0],
                "end_dia_id": selected_ids[-1],
                "dia_ids": selected_ids,
                "speakers": list(dict.fromkeys(str(turn.get("speaker", "Unknown")) for turn in selected)),
                "turns": selected,
                "text": text,
                "metadata": {
                    "source_session_id": session["session_id"],
                    "source_session_timestamp": session.get("observed_at", ""),
                    "partition_is_contiguous": True,
                    "include_image_captions": bool(session.get("include_image_captions")),
                },
            }
        )
    return episodes


def build_episode_index_units(episode: dict[str, Any], context_radius: int) -> list[dict[str, Any]]:
    """Build target-turn extraction contexts that never cross an episode boundary."""
    turns = episode["turns"]
    include_captions = bool(episode.get("metadata", {}).get("include_image_captions"))
    units = []
    for target_position, turn in enumerate(turns):
        start = max(0, target_position - context_radius)
        end = min(len(turns), target_position + context_radius + 1)
        context_turns, lines = [], []
        for position in range(start, end):
            context_turn = turns[position]
            is_target = position == target_position
            context_turns.append({**context_turn, "is_target": is_target})
            lines.append(
                f"[{'TARGET' if is_target else 'CONTEXT'}] {context_turn.get('speaker', 'Unknown')} "
                f"[{context_turn.get('dia_id', '')}]: {evidence_text(context_turn, include_captions)}"
            )
        dia_id = str(turn["dia_id"])
        units.append(
            {
                "index_unit_id": f"{episode['episode_id']}::{dia_id}",
                "episode_id": episode["episode_id"],
                "conversation_id": episode["conversation_id"],
                "session_id": episode["session_id"],
                "observed_at": episode["observed_at"],
                "episode_theme": episode["theme"],
                "episode_theme_type": episode["theme_type"],
                "speaker": str(turn.get("speaker", "Unknown")),
                "dia_id": dia_id,
                "context_turns": context_turns,
                "context_text": "\n".join(lines),
            }
        )
    return units


def normalize_record(raw: dict[str, Any], unit: dict[str, Any], position: int) -> dict[str, Any] | None:
    entity = str(raw.get("entity", "")).strip()
    entity_type = normalize(raw.get("entity_type"))
    raw_prop = normalize_property(raw.get("property"))
    prop = broaden_property(raw_prop)
    value = str(raw.get("value", "")).strip()
    prop = specialize_index_property(prop, value)
    if not entity or not prop:
        return None
    if entity_type not in ENTITY_TYPES:
        entity_type = "other"
    evidence = raw.get("evidence_dia_ids") or [unit["dia_id"]]
    if isinstance(evidence, str):
        evidence = [evidence]
    allowed = {str(turn.get("dia_id", "")) for turn in unit["context_turns"]}
    evidence = [str(item).strip() for item in evidence if str(item).strip() in allowed]
    if unit["dia_id"] not in evidence:
        evidence.insert(0, unit["dia_id"])
    conditions = raw.get("conditions") or []
    if isinstance(conditions, str):
        conditions = [conditions]
    clean_conditions = []
    for condition in conditions if isinstance(conditions, list) else []:
        if isinstance(condition, dict):
            relation = normalize_property(
                condition.get("condition_property") or condition.get("property")
            )
            related_value = str(
                condition.get("condition_value") or condition.get("value") or ""
            ).strip()
            condition_text = " ".join(part for part in (relation, related_value) if part)
        else:
            condition_text = str(condition).strip()
        if condition_text:
            clean_conditions.append(condition_text)
    try:
        confidence = max(0.0, min(1.0, float(raw.get("confidence", 1.0))))
    except (TypeError, ValueError):
        confidence = 1.0
    return {
        "index_id": f"{unit['index_unit_id']}::index_{position:03d}",
        "episode_id": unit["episode_id"],
        "conversation_id": unit["conversation_id"],
        "entity": entity,
        "entity_type": entity_type,
        "property": prop,
        "raw_property": raw_prop if raw_prop != prop else "",
        "value": value,
        "condition_property": normalize_condition_property(raw.get("condition_property")),
        "condition_value": str(raw.get("condition_value", "")).strip(),
        "property_kind": normalize(raw.get("property_kind")) if normalize(raw.get("property_kind")) in {"aspect", "relation"} else "relation",
        "modality": normalize(raw.get("modality")) or "observed",
        "conditions": list(dict.fromkeys(clean_conditions)),
        "valid_time": str(raw.get("valid_time", "")).strip(),
        "observed_at": unit["observed_at"],
        "source": str(raw.get("source") or unit["speaker"]).strip(),
        "evidence_dia_ids": list(dict.fromkeys(evidence)),
        "projection_kind": normalize(raw.get("projection_kind")) or "direct",
        "confidence": confidence,
        "provenance": {
            "session_id": unit["session_id"],
            "target_dia_id": unit["dia_id"],
            "speaker": unit["speaker"],
        },
    }


def normalize_episode_record(
    raw: dict[str, Any], episode: dict[str, Any], position: int
) -> dict[str, Any] | None:
    """Normalize one record extracted from a complete theme episode."""
    pseudo_unit = {
        "index_unit_id": episode["episode_id"],
        "episode_id": episode["episode_id"],
        "conversation_id": episode["conversation_id"],
        "session_id": episode["session_id"],
        "observed_at": episode["observed_at"],
        "speaker": str(raw.get("source", "Unknown")),
        "dia_id": "",
        "context_turns": episode["turns"],
    }
    record = normalize_record(raw, pseudo_unit, position)
    if not record:
        return None
    evidence = raw.get("evidence_dia_ids") or []
    if isinstance(evidence, str):
        evidence = [evidence]
    allowed = set(episode["dia_ids"])
    evidence = list(dict.fromkeys(str(item) for item in evidence if str(item) in allowed))
    if not evidence:
        return None
    record["evidence_dia_ids"] = evidence
    record["provenance"] = {
        "session_id": episode["session_id"],
        "episode_id": episode["episode_id"],
        "episode_theme": episode["theme"],
        "extraction_unit": "complete_theme_episode",
    }
    return record


def deduplicate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result, seen = [], set()
    for record in records:
        identity = (
            record["episode_id"],
            normalize(record["entity"]),
            record["entity_type"],
            record["property"],
            normalize(record["value"]),
            record.get("condition_property", ""),
            normalize(record.get("condition_value", "")),
            tuple(record["evidence_dia_ids"]),
        )
        if identity in seen:
            continue
        seen.add(identity)
        result.append(record)
    return result


def normalize_anchor(raw: Any) -> dict[str, str]:
    raw = raw if isinstance(raw, dict) else {}
    entity_type = normalize(raw.get("entity_type"))
    if entity_type and entity_type not in ENTITY_TYPES:
        entity_type = "other"
    # GPT models occasionally use the names from required_properties (for
    # example ``broad_property``) when filling an anchor.  Accept those
    # harmless aliases at the normalization boundary, while keeping one
    # canonical representation internally.  This prevents a single malformed
    # hop from aborting the whole query-plan batch.
    entity = (
        raw.get("entity")
        or raw.get("subject")
        or raw.get("target_entity")
        or raw.get("entity_name")
    )
    property_value = (
        raw.get("property")
        or raw.get("broad_property")
        or raw.get("property_text")
        or raw.get("predicate")
    )
    value = raw.get("value") or raw.get("property_value") or raw.get("answer_value")
    return {
        "entity": str(entity or "").strip(),
        "entity_type": entity_type,
        "property": canonical_query_property(property_value),
        "value": str(value or "").strip(),
        "condition_property": normalize_condition_property(raw.get("condition_property")),
        "condition_value": str(raw.get("condition_value", "")).strip(),
    }


def normalize_required_properties(raw: Any, hops: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Keep an auditable, exhaustive property checklist alongside searchable hops."""
    requirements = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            broad = canonical_query_property(item.get("broad_property") or item.get("property"))
            if not broad:
                continue
            entity_type = normalize(item.get("entity_type"))
            if entity_type not in ENTITY_TYPES:
                entity_type = ""
            requirements.append(
                {
                    "entity": str(item.get("entity", "")).strip(),
                    "entity_type": entity_type,
                    "broad_property": broad,
                    "property_text": str(item.get("property_text") or broad).strip(),
                    "value": str(item.get("value", "")).strip(),
                    "role": normalize(item.get("role")) or "answer_property",
                }
            )
    if not requirements:
        for hop in hops:
            anchor = hop["anchor"]
            requirements.append(
                {
                    "entity": anchor["entity"],
                    "entity_type": anchor["entity_type"],
                    "broad_property": anchor["property"],
                    "property_text": anchor["property"],
                    "value": anchor["value"],
                    "role": "answer_property",
                }
            )
    deduped, seen = [], set()
    for item in requirements:
        identity = (
            normalize(item["entity"]),
            item["entity_type"],
            item["broad_property"],
            normalize(item["value"]),
            item["role"],
        )
        if identity in seen:
            continue
        seen.add(identity)
        deduped.append(item)
    return deduped


def normalize_query_plan(raw: dict[str, Any]) -> dict[str, Any]:
    target = raw.get("answer_target") if isinstance(raw.get("answer_target"), dict) else {}
    target_type = normalize(target.get("type"))
    if target_type not in {"time", "value", "entity", "location", "count", "list", "boolean", "likelihood", "explanation"}:
        target_type = "value"
    raw_hops = raw.get("hops") or []
    if not isinstance(raw_hops, list) or not raw_hops:
        raise ValueError("query plan must contain at least one hop")
    hops, known_ids = [], set()
    for position, item in enumerate(raw_hops, 1):
        if not isinstance(item, dict):
            continue
        hop_id = str(item.get("hop_id") or f"h{position}").strip().lower()
        if not re.fullmatch(r"h\d+", hop_id) or hop_id in known_ids:
            hop_id = f"h{position}"
        anchor = normalize_anchor(item.get("anchor"))
        if not anchor["entity"] or not anchor["property"]:
            raise ValueError(f"{hop_id} requires a known entity and property")
        dependencies = item.get("depends_on") or []
        if isinstance(dependencies, str):
            dependencies = [dependencies]
        dependencies = [normalize(dep) for dep in dependencies if normalize(dep)]
        for field in ("entity", "value", "condition_value"):
            match = PLACEHOLDER_RE.fullmatch(anchor[field])
            if match and match.group(1) not in dependencies:
                dependencies.append(match.group(1))
        hops.append(
            {
                "hop_id": hop_id,
                "purpose": str(item.get("purpose", "")).strip(),
                "anchor": anchor,
                "depends_on": list(dict.fromkeys(dependencies)),
                "bridge_request": str(item.get("bridge_request", "")).strip(),
            }
        )
        known_ids.add(hop_id)
    if not hops:
        raise ValueError("query plan contains no valid hops")
    positions = {hop["hop_id"]: index for index, hop in enumerate(hops)}
    for hop in hops:
        for dependency in hop["depends_on"]:
            if dependency not in positions or positions[dependency] >= positions[hop["hop_id"]]:
                raise ValueError(f"{hop['hop_id']} has invalid or forward dependency {dependency}")
    required_properties = normalize_required_properties(raw.get("required_properties"), hops)
    reasoning_type = normalize(raw.get("reasoning_type"))
    if reasoning_type not in {"direct", "aggregation", "comparison", "temporal", "causal", "counterfactual", "commonsense_inference", "multi_hop", "unanswerable"}:
        reasoning_type = "direct"
    retrieval_scope = normalize(raw.get("retrieval_scope"))
    if retrieval_scope not in {"point", "all_matching"}:
        retrieval_scope = (
            "all_matching"
            if reasoning_type in {"aggregation", "comparison"}
            or target_type in {"count", "list"}
            else "point"
        )
    return {
        "answer_target": {
            "type": target_type,
            "description": str(target.get("description", "")).strip(),
        },
        "reasoning_type": reasoning_type,
        "retrieval_scope": retrieval_scope,
        "required_properties": required_properties,
        "hops": hops,
    }


def validate_query_plan(question: str, plan: dict[str, Any]) -> None:
    """Validate the plan schema without dataset-specific intent rules.

    Semantic coverage is requested from the planner through the prompt and is
    then auditable in ``required_properties``/``hops``.  This validator only
    checks generic schema invariants, so a new domain does not require adding
    another hand-written question trigger.
    """
    errors = []
    hops = plan["hops"]
    for hop in hops:
        anchor = hop["anchor"]
        if len(anchor["property"].split("_")) > 2:
            errors.append(
                f"{hop['hop_id']} property={anchor['property']!r} is too specific; use a broad one- or two-word predicate"
            )
        condition = anchor["condition_property"]
        if condition not in QUERY_CONDITION_PROPERTIES:
            errors.append(
                f"{hop['hop_id']} condition_property={condition!r} is not a contextual relation"
            )
        if bool(condition) != bool(anchor["condition_value"]):
            errors.append(f"{hop['hop_id']} must fill both condition fields or neither")
        if (
            anchor["entity_type"] == "concept"
            and hop["depends_on"]
            and anchor["property"] in {"include", "contains", "is_a", "type", "category"}
        ):
            errors.append(f"{hop['hop_id']} incorrectly searches episodic memory for world knowledge")
    if plan["reasoning_type"] == "counterfactual":
        if len(hops) < 3:
            errors.append("counterfactual plan needs target, removed-condition, and causal-link hops")
        has_causal = any(
            hop["anchor"]["condition_property"] == "because_of"
            or hop["anchor"]["property"] in {"motivation", "influence", "career_motivation"}
            for hop in hops
        )
        if not has_causal:
            errors.append("counterfactual plan lacks an explicit causal or motivational evidence hop")
    if errors:
        raise ValueError("; ".join(errors))


def resolve_anchor(anchor: dict[str, str], bridges: dict[str, str]) -> dict[str, str]:
    result = dict(anchor)
    for field in ("entity", "value", "condition_value"):
        match = PLACEHOLDER_RE.fullmatch(result[field])
        if match:
            result[field] = bridges.get(match.group(1), "")
    return result


def atomic_text(field: str, value: Any) -> str:
    value = normalize(value)
    return f"{field}: {value}" if value else ""


def index_fingerprint(records: list[dict[str, Any]]) -> str:
    payload = [
        {"index_id": record["index_id"], **{field: normalize(record.get(field)) for field in ATOMIC_FIELDS}}
        for record in records
    ]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def lexical_similarity(left: str, right: str) -> float:
    a = set(re.findall(r"[a-z0-9]+", normalize(left)))
    b = set(re.findall(r"[a-z0-9]+", normalize(right)))
    return len(a & b) / len(a | b) if a and b else 0.0


PERSON_ALIASES: dict[str, str] = {}


def exact_atomic(field: str, left: str, right: str) -> bool:
    left_norm, right_norm = normalize(left), normalize(right)
    if field == "entity":
        left_norm = PERSON_ALIASES.get(left_norm, left_norm)
        right_norm = PERSON_ALIASES.get(right_norm, right_norm)
    return bool(left_norm) and left_norm == right_norm


def property_compatible(query_property: str, record_property: str) -> bool:
    """Return exact compatibility; semantic paraphrase uses embeddings.

    This intentionally avoids a fixed domain/property ontology.  If the
    prompt emits ``checkup`` and the index says ``medical_visit``, the dense
    property score can still recover the match; no code rewrites either label.
    """
    left = normalize_property(query_property)
    right = normalize_property(record_property)
    return bool(left and right and left == right)


def align_property_to_index(property_value: str, known_properties: set[str] | None) -> str:
    """Return the planner's predicate unchanged.

    The observed index vocabulary is shown to GPT-4.1-mini as a hint, but a
    post-hoc rewrite would make the method dataset-specific and can erase the
    distinction between predicates such as research, travel, and activity.
    """
    return normalize_property(property_value)


def align_query_plan_to_index(
    plan: dict[str, Any],
    known_properties: set[str] | None,
    known_properties_by_entity: dict[tuple[str, str], set[str]] | None = None,
) -> dict[str, Any]:
    """Keep a plan auditable; semantic alignment is prompt-driven.

    This function remains as a compatibility entry point for old runners, but
    it does not rewrite predicates or inject values from the question.
    """
    result = json.loads(json.dumps(plan, ensure_ascii=False))
    return result


def retrieval_anchor_variants(anchor: dict[str, str]) -> list[dict[str, str]]:
    """Return only the planner's explicit anchor.

    Earlier versions expanded anchors with benchmark-specific predicate and
    value aliases.  That silently changed the query semantics and made the
    method non-scalable.  Cross-word paraphrase is handled by the embedding
    scorer and by the shared prompt contract; no post-hoc alternate intent is
    manufactured here.
    """
    fields = (
        "entity", "entity_type", "property", "value", "condition_property", "condition_value"
    )
    candidate = {field: str(anchor.get(field, "")).strip() for field in fields}
    return [candidate] if candidate["entity"] and candidate["property"] else []


def value_compatible(query_value: str, record_value: str, cosine: float, *, threshold: float) -> bool:
    """Gate a known value before semantic ranking can give it false credit."""
    query_norm, record_norm = normalize(query_value), normalize(record_value)
    if query_norm in GENERIC_QUERY_VALUES:
        # These words identify a type/role rather than a particular answer
        # value (e.g. `read/book`), so requiring the literal word in a title
        # would incorrectly remove otherwise valid records.
        return bool(record_norm)
    if not query_norm or not record_norm:
        return False
    if query_norm == record_norm or query_norm in record_norm or record_norm in query_norm:
        return True
    query_tokens = set(re.findall(r"[a-z0-9]+", query_norm))
    record_tokens = set(re.findall(r"[a-z0-9]+", record_norm))
    if query_tokens and record_tokens and query_tokens & record_tokens:
        return True
    # Preserve recall for ordinary inflections when a query verb is retained
    # as the value of a broad predicate (research -> researching, attend ->
    # attended).  This is still a lexical check, not an unrestricted semantic
    # match: only reasonably contentful tokens may prefix one another.
    for query_token in query_tokens:
        if len(query_token) < 4:
            continue
        if any(
            len(record_token) >= 4
            and (record_token.startswith(query_token) or query_token.startswith(record_token))
            for record_token in record_tokens
        ):
            return True
    return float(cosine) >= threshold


def rank_records_for_hop(
    records: list[dict[str, Any]],
    anchor: dict[str, str],
    similarities: dict[str, Any],
    *,
    minimum_score: float,
    property_semantic_threshold: float = 0.78,
    value_semantic_threshold: float = 0.86,
) -> list[dict[str, Any]]:
    known_fields = [field for field in ATOMIC_FIELDS if anchor.get(field)]
    if "entity" not in known_fields or "property" not in known_fields:
        raise ValueError("resolved hop anchor requires entity and property")
    wildcard_property = normalize_property(anchor.get("property")) in {
        "all_properties", "all_facts", "all_attributes"
    }
    wildcard_entity = normalize(anchor.get("entity")) in {"*", "any_entity", "unknown_entity"}
    if wildcard_property:
        # Explicit commonality comparisons need the complete per-person
        # inventory.  Do not apply a property/value gate here; the caller has
        # already constrained this wildcard to a named comparison subject.
        ranked = []
        for position, record in enumerate(records):
            if not wildcard_entity and not exact_atomic(
                "entity", anchor["entity"], str(record.get("entity", ""))
            ):
                continue
            if anchor.get("entity_type") and not exact_atomic(
                "entity_type", anchor["entity_type"], str(record.get("entity_type", ""))
            ):
                continue
            details = {
                "entity": {
                    "query": anchor.get("entity", ""),
                    "record": str(record.get("entity", "")),
                    "exact": not wildcard_entity,
                    "cosine": 0.0,
                    "lexical": 0.0,
                    "score": 1.0,
                    "weight": FIELD_WEIGHTS["entity"],
                },
                "entity_type": {
                    "query": anchor.get("entity_type", ""),
                    "record": str(record.get("entity_type", "")),
                    "exact": bool(anchor.get("entity_type")),
                    "cosine": 0.0,
                    "lexical": 0.0,
                    "score": 1.0,
                    "weight": FIELD_WEIGHTS["entity_type"],
                },
            }
            ranked.append({
                **record,
                "score": 1.0,
                "field_scores": details,
            })
        ranked.sort(key=lambda item: (item["episode_id"], item["index_id"]))
        return ranked
    entity_records = [
        record
        for record in records
        if exact_atomic("entity", anchor["entity"], str(record.get("entity", "")))
        and (
            not anchor.get("entity_type")
            or exact_atomic("entity_type", anchor["entity_type"], str(record.get("entity_type", "")))
        )
    ]
    # Semantic property fallback is used only when the index has no exact or
    # controlled-family property for this entity.  Otherwise one unusually
    # high embedding similarity (for example move~emotion) must not bypass
    # the routing key.
    has_structural_property_match = any(
        property_compatible(anchor["property"], str(record.get("property", "")))
        for record in entity_records
    )
    ranked = []
    for position, record in enumerate(records):
        # Entity and property are routing keys, not soft evidence.  The old
        # weighted-average-only policy allowed an exact entity/person pair to
        # compensate for a completely unrelated property, which made almost
        # every episode for a named entity a candidate. Gate these keys
        # before calculating the ranking score.
        if not wildcard_entity and not exact_atomic("entity", anchor["entity"], str(record.get("entity", ""))):
            continue
        if anchor.get("entity_type") and not exact_atomic(
            "entity_type", anchor["entity_type"], str(record.get("entity_type", ""))
        ):
            continue
        record_property = str(record.get("property", ""))
        query_property = normalize_property(anchor["property"])
        normalized_record_property = normalize_property(record_property)
        legacy_generic_match = False
        # A migrated v1 index may contain only activity rows.  Allow one of
        # those rows to satisfy a specific predicate only when the explicit
        # query value is present in the row.  This is deliberately stricter
        # than semantic property matching and avoids research->all-activities
        # or travel->all-trips fan-out.
        if (
            query_property not in GENERIC_INDEX_PROPERTIES
            and normalized_record_property in GENERIC_INDEX_PROPERTIES
            and anchor.get("value")
            and value_compatible(
                anchor["value"],
                str(record.get("value", "")),
                # Legacy-property compatibility is intentionally lexical.
                # A high embedding score alone must not turn a soccer record
                # into evidence for a research query.
                0.0,
                threshold=1.01,
            )
        ):
            legacy_generic_match = True
        property_exact_or_family = property_compatible(anchor["property"], record_property) or legacy_generic_match
        property_cosine = float(similarities["property"][position]) if record_property else 0.0
        if (
            query_property not in GENERIC_INDEX_PROPERTIES
            and normalized_record_property in GENERIC_INDEX_PROPERTIES
            and not legacy_generic_match
        ):
            continue
        if not property_exact_or_family and (
            has_structural_property_match or property_cosine < property_semantic_threshold
        ):
            continue
        if anchor.get("value") and not value_compatible(
            anchor["value"], str(record.get("value", "")), float(similarities["value"][position]), threshold=value_semantic_threshold
        ):
            continue
        # Conditions are contextual hints, not routing keys.  A relative
        # query phrase such as "recently" or "4 years ago" may be stored in
        # the episode timestamp/turn text rather than in the index condition
        # fields.  Keep the condition in the score, but never discard an
        # otherwise valid entity/property record solely because its condition
        # representation differs.
        details, weighted_sum, weight_total = {}, 0.0, 0.0
        for field in known_fields:
            record_value = str(record.get(field, "")).strip()
            exact = bool(record_value) and exact_atomic(field, anchor[field], record_value)
            cosine = float(similarities[field][position]) if record_value else 0.0
            lexical = lexical_similarity(anchor[field], record_value) if record_value else 0.0
            if field == "property" and legacy_generic_match:
                # The compatibility gate above is the evidence for this
                # property match; make that fact visible in diagnostics and
                # keep it from being penalized by the embedding vocabulary.
                exact = True
            score = 1.0 if exact else max(0.0, cosine, lexical)
            weight = FIELD_WEIGHTS[field]
            details[field] = {
                "query": anchor[field],
                "record": record_value,
                "exact": exact,
                "cosine": round(cosine, 6),
                "lexical": round(lexical, 6),
                "score": round(score, 6),
                "weight": weight,
            }
            weighted_sum += weight * score
            weight_total += weight
        score = weighted_sum / weight_total
        if score >= minimum_score:
            ranked.append({**record, "score": round(score, 6), "field_scores": details})
    ranked.sort(key=lambda item: (-item["score"], item["index_id"]))
    return ranked


def aggregate_hop_episodes(ranked_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_episode: dict[str, list[dict[str, Any]]] = {}
    for record in ranked_records:
        by_episode.setdefault(record["episode_id"], []).append(record)
    result = []
    for episode_id, matches in by_episode.items():
        matches.sort(key=lambda item: (-item["score"], item["index_id"]))
        result.append(
            {
                "episode_id": episode_id,
                "score": matches[0]["score"],
                "best_index_id": matches[0]["index_id"],
                "best_index": {
                    field: matches[0].get(field, "")
                    for field in (*ATOMIC_FIELDS, "evidence_dia_ids", "score", "field_scores")
                },
                "matched_index_ids": [item["index_id"] for item in matches],
            }
        )
    result.sort(key=lambda item: (-item["score"], item["episode_id"]))
    return result


def render_episodes(episodes: list[dict[str, Any]]) -> str:
    if not episodes:
        return "(none)"
    blocks = []
    for episode in episodes:
        # Prefer the raw turns when present.  This makes answer-time rendering
        # robust to an older episode text checkpoint: the turns still carry
        # blip_caption, image_caption/caption, retrieval query, and img_url,
        # so Step 6 receives the complete source without a hidden metadata
        # drop.  Newly prepared episodes take the same path.
        turns = episode.get("turns") or []
        include_image_fields = bool(
            episode.get("metadata", {}).get("include_image_captions")
            or any(
                turn.get(key)
                for turn in turns
                if isinstance(turn, dict)
                for key in ("blip_caption", "image_caption", "caption", "query", "img_url")
            )
        )
        body = (
            format_turns(turns, include_image_fields)
            if turns
            else str(episode.get("text", ""))
        )
        blocks.append(
            f"Episode ID: {episode['episode_id']}\n"
            f"Observed at: {episode.get('observed_at', '')}\n"
            f"{body}"
        )
    return "\n\n---\n\n".join(blocks)


def expanded_evidence(values: list[Any]) -> list[str]:
    return [part.strip() for value in values for part in str(value).split(";") if part.strip()]


def token_f1(prediction: str, answer: str) -> float:
    from collections import Counter

    def answer_tokens(value: str) -> list[str]:
        text = re.sub(r"[^\w\s]", " ", str(value).lower())
        text = re.sub(r"\b(a|an|the)\b", " ", text)
        return text.split()

    pred = answer_tokens(prediction)
    gold = answer_tokens(answer)
    if not pred or not gold:
        return float(pred == gold)
    common = sum((Counter(pred) & Counter(gold)).values())
    if not common:
        return 0.0
    precision, recall = common / len(pred), common / len(gold)
    return 2 * precision * recall / (precision + recall)


def evidence_coverage(gold: list[str], retrieved: list[str]) -> float | None:
    gold_set, retrieved_set = set(gold), set(retrieved)
    return len(gold_set & retrieved_set) / len(gold_set) if gold_set else None


def is_unknown(value: str) -> bool:
    normalized = re.sub(r"\b(a|an|the)\b", " ", re.sub(r"[^\w\s]", " ", str(value).lower()))
    normalized = " ".join(normalized.split())
    return normalized in {
        "unknown",
        "cannot be determined",
        "not enough information",
        "insufficient information",
        "no information available",
    }


def _observed_date(value: Any) -> datetime | None:
    """Parse the date portion of common LoCoMo observed_at strings."""
    text = str(value or "").strip()
    match = re.search(r"\bon\s+(\d{1,2}\s+[A-Za-z]+,?\s+\d{4})", text)
    candidates = [match.group(1)] if match else []
    candidates.extend(
        found
        for found in re.findall(r"\b\d{1,2}\s+[A-Za-z]+,?\s+\d{4}\b", text)
        if found not in candidates
    )
    candidates.extend(re.findall(r"\b\d{4}-\d{1,2}-\d{1,2}\b", text))
    for candidate in candidates:
        for pattern in ("%d %B, %Y", "%d %B %Y", "%Y-%m-%d"):
            try:
                return datetime.strptime(candidate, pattern)
            except ValueError:
                continue
    return None


def _next_month(value: datetime) -> datetime:
    """Return the first day of the calendar month after ``value``."""
    if value.month == 12:
        return value.replace(year=value.year + 1, month=1, day=1)
    return value.replace(month=value.month + 1, day=1)


def normalize_temporal_prediction(
    question: str,
    prediction: str,
    answer_target: dict[str, Any] | None,
    episodes: list[dict[str, Any]],
) -> tuple[str, str]:
    """Return the model answer unchanged; temporal reasoning belongs to the evidence model."""
    del question, answer_target, episodes
    return str(prediction or "").strip(), "none"
