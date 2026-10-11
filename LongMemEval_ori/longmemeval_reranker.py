"""Gold-blind second-stage reranking for LongMemEval Step-5 episodes."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any


EXPANSION_SYSTEM = """Expand a conversational-memory retrieval query into semantic retrieval cues.
Do not answer it and do not invent user facts. Identify the broad target categories and list up
to 15 common concrete hyponyms/subtypes for each category, plus paraphrases of target actions and
generic completed/planned/cancelled state cues. Go beyond merely repeating query words. Return
JSON only with target_categories, concrete_subtypes, action_paraphrases, completed_cues,
planned_cues, cancelled_cues, and time_constraints."""

RELEVANCE_SYSTEM = """Rerank conversational-memory episodes for evidence relevance.
Do not answer the question. Score only whether each episode contains source evidence needed to
answer it. For counting, listing, ordering, comparison, and temporal questions, retain every
distinct matching event or operand. Prefer explicit first-person user reports over assistant
speculation. Distinguish completed/current facts from plans, recommendations, hypotheticals,
cancellations, and stale updates. Respect the question date and time window. Match semantic
subtypes, paraphrases, and concrete instances rather than requiring exact query words. A completed
event remains evidence when embedded inside a request for unrelated advice. If the question asks
for N items or an exhaustive list, score every plausible distinct matching item highly. Return
JSON only as {"scores":{"E001":96,"E002":3}}. Score every supplied ID exactly once with integers
0..100. Reserve 85..100 for direct answer-bearing evidence or a necessary operand, 60..84 for
strong support, 30..59 for plausible incomplete evidence, 1..29 for weak context, and 0 for
irrelevant or contradictory evidence. Use the full range to break ties."""

STOPWORDS = frozenset(
    "what which when where who how many much did does do i me my the a an and or of to in on at "
    "for from with before after between first last earliest latest most recently ago past previous "
    "next time times day days week weeks month months year years event events thing things total "
    "order sequence chronological long far soon ever have has had been was were is are will would "
    "could should user activity history".split()
)


def _flatten(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [item for nested in value.values() for item in _flatten(nested)]
    if isinstance(value, list):
        return [item for nested in value for item in _flatten(nested)]
    return [str(value)]


def _stem(token: str) -> str:
    for suffix in ("ingly", "edly", "ation", "ment", "ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) > len(suffix) + 3:
            return token[: -len(suffix)]
    return token


def _tokens(value: Any) -> list[str]:
    return [
        _stem(token)
        for token in re.findall(r"[a-z][a-z'-]{2,}", str(value).lower())
        if token not in STOPWORDS
    ]


def _safe_plan(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "reasoning_type": plan.get("reasoning_type"),
        "retrieval_scope": plan.get("retrieval_scope"),
        "answer_target": plan.get("answer_target"),
        "hops": [
            {
                "purpose": hop.get("purpose"),
                "anchor": hop.get("anchor"),
                "bridge_request": hop.get("bridge_request"),
            }
            for hop in plan.get("hops") or []
            if isinstance(hop, dict)
        ],
    }


def _rrf_scores(retrieval: dict[str, Any]) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    weights = {
        "ranked_episodes": 2.0,
        "dense_fallback_episode_ids": 1.0,
        "lexical_fallback_episode_ids": 1.0,
        "temporal_query_overlap_episode_ids": 0.75,
        "bridge_supporting_episode_ids": 1.5,
    }
    for hop in retrieval.get("hop_results") or []:
        for key, weight in weights.items():
            seen: set[str] = set()
            for rank, raw in enumerate(hop.get(key) or [], 1):
                episode_id = str(raw.get("episode_id") if isinstance(raw, dict) else raw)
                if not episode_id or episode_id in seen:
                    continue
                seen.add(episode_id)
                scores[episode_id] += weight / (20.0 + rank)
    return scores


def _compact_episode(alias: str, episode: dict[str, Any]) -> str:
    lines = [
        f"[{alias}] time={episode.get('observed_at', '')}",
        f"theme={episode.get('theme', '')}",
    ]
    for turn in episode.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("source_role") or turn.get("speaker") or "unknown")
        text = " ".join(str(turn.get("text") or "").split())
        lines.append(f"{role}: {text[:1800]}")
    return "\n".join(lines)


def _expansion_ranks(
    episodes: list[dict[str, Any]], expansion: dict[str, Any]
) -> dict[str, int]:
    phrases = [
        item.lower()
        for item in _flatten(
            {
                key: expansion.get(key, [])
                for key in (
                    "target_categories",
                    "concrete_subtypes",
                    "action_paraphrases",
                    "completed_cues",
                )
            }
        )
    ]
    query_terms = Counter(token for phrase in phrases for token in _tokens(phrase))
    documents: dict[str, Counter[str]] = {}
    for episode in episodes:
        user_text = " ".join(
            str(turn.get("text") or "")
            for turn in episode.get("turns") or []
            if isinstance(turn, dict)
            and str(
                turn.get("source_role") or turn.get("speaker") or ""
            ).lower()
            in {"user", "human"}
        )
        documents[str(episode["episode_id"])] = Counter(
            _tokens(f"{user_text} {episode.get('theme', '')}")
        )
    document_frequency = Counter(
        token for document in documents.values() for token in document
    )
    count = max(1, len(documents))
    scores = {
        episode_id: sum(
            (math.log((count + 1) / (document_frequency.get(token, 0) + 1)) + 1)
            * min(document.get(token, 0), 3)
            * min(query_terms[token], 3)
            for token in query_terms
        )
        for episode_id, document in documents.items()
    }
    ordered = sorted(scores, key=lambda episode_id: -scores[episode_id])
    return {episode_id: rank for rank, episode_id in enumerate(ordered, 1)}


def _turn_cross_encoder_ranks(
    episodes: list[dict[str, Any]],
    *,
    question: str,
    question_date: str,
    plan: dict[str, Any],
    cross_encoder: Any,
    batch_size: int,
) -> dict[str, int]:
    anchors = []
    for hop in plan.get("hops") or []:
        anchor = hop.get("anchor") or {}
        anchors.append(
            " | ".join(
                f"{key}: {anchor.get(key)}"
                for key in (
                    "entity",
                    "property",
                    "value",
                    "condition_property",
                    "condition_value",
                )
                if anchor.get(key)
            )
        )
    query = f"Question date: {question_date}\n{question}"
    if anchors:
        query += "\nRequired evidence: " + " ; ".join(anchors)
    pairs: list[tuple[str, str]] = []
    owners: list[str] = []
    for episode in episodes:
        episode_id = str(episode["episode_id"])
        for turn in episode.get("turns") or []:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("source_role") or turn.get("speaker") or "unknown")
            document = (
                f"Time: {episode.get('observed_at', '')}\n"
                f"Theme: {episode.get('theme', '')}\n"
                f"Speaker: {role}\n{turn.get('text', '')}"
            )
            pairs.append((query, document))
            owners.append(episode_id)
    best: dict[str, float] = defaultdict(lambda: -math.inf)
    if pairs:
        raw_scores = cross_encoder.predict(
            pairs, batch_size=batch_size, show_progress_bar=False
        )
        for episode_id, score in zip(owners, raw_scores):
            best[episode_id] = max(best[episode_id], float(score))
    # Keep source episodes with no explicit turns at the bottom instead of
    # failing the whole query. Their theme/time may still carry weak evidence.
    ordered = sorted(
        (str(episode["episode_id"]) for episode in episodes),
        key=lambda episode_id: -best[episode_id],
    )
    return {episode_id: rank for rank, episode_id in enumerate(ordered, 1)}


def rerank_retrieved_episodes(
    *,
    client: Any,
    question: str,
    question_date: str,
    plan: dict[str, Any],
    retrieval: dict[str, Any],
    episodes: list[dict[str, Any]],
    cross_encoder: Any,
    top_k: int = 30,
    chunk_size: int = 10,
    cross_encoder_batch_size: int = 64,
    prefilter_size: int = 80,
    llm_workers: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rerank sanitized episodes without consulting benchmark labels."""
    if not episodes:
        return [], {"selected_episode_ids": [], "candidate_count": 0}
    safe = _safe_plan(plan)
    expansion = client.chat_json(
        EXPANSION_SYSTEM,
        json.dumps(
            {"question": question, "question_date": question_date, "plan": safe},
            ensure_ascii=False,
        ),
        max_tokens=1536,
        seed=31,
    )
    expansion_ranks = _expansion_ranks(episodes, expansion)
    cross_ranks = _turn_cross_encoder_ranks(
        episodes,
        question=question,
        question_date=question_date,
        plan=plan,
        cross_encoder=cross_encoder,
        batch_size=cross_encoder_batch_size,
    )
    rrf = _rrf_scores(retrieval)
    original_position = {
        str(episode["episode_id"]): index for index, episode in enumerate(episodes)
    }
    # Recover candidates from the full Step-2 pool before spending LLM calls.
    # Step-5 evidence receives a small prior through RRF, but is not mandatory.
    preliminary = {
        episode_id: (
            16.0 / (20.0 + cross_ranks[episode_id])
            + 16.0 / (20.0 + expansion_ranks[episode_id])
            + 0.5 * rrf.get(episode_id, 0.0)
        )
        for episode_id in original_position
    }
    prelim_ids = sorted(
        original_position,
        key=lambda episode_id: (-preliminary[episode_id], original_position[episode_id]),
    )[: min(max(top_k, prefilter_size), len(episodes))]
    by_id = {str(episode["episode_id"]): episode for episode in episodes}
    fine_pool = [by_id[episode_id] for episode_id in prelim_ids]

    aliases = {
        str(episode["episode_id"]): f"E{index:03d}"
        for index, episode in enumerate(fine_pool, 1)
    }
    alias_to_real = {alias: real for real, alias in aliases.items()}
    llm_scores = {str(episode["episode_id"]): 0 for episode in episodes}
    def score_chunk(start: int) -> tuple[int, dict[str, Any]]:
        chunk = fine_pool[start : start + chunk_size]
        response = client.chat_json(
            RELEVANCE_SYSTEM,
            json.dumps(
                {
                    "question": question,
                    "question_date": question_date,
                    "query_plan": safe,
                    "episodes": "\n\n".join(
                        _compact_episode(aliases[str(episode["episode_id"])], episode)
                        for episode in chunk
                    ),
                },
                ensure_ascii=False,
            ),
            max_tokens=1536,
            seed=37 + start,
        )
        return start, response

    starts = list(range(0, len(fine_pool), chunk_size))
    responses: list[tuple[int, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(llm_workers, len(starts)))) as pool:
        futures = {pool.submit(score_chunk, start): start for start in starts}
        for future in as_completed(futures):
            responses.append(future.result())

    for start, response in sorted(responses):
        raw_scores = response.get("scores") or {}
        if not isinstance(raw_scores, dict):
            continue
        for alias, value in raw_scores.items():
            episode_id = alias_to_real.get(str(alias))
            if not episode_id:
                continue
            try:
                llm_scores[episode_id] = max(0, min(100, int(value)))
            except (TypeError, ValueError):
                continue

    session_best: dict[str, int] = defaultdict(int)
    for episode in fine_pool:
        session_id = str(episode.get("session_id") or episode["episode_id"])
        session_best[session_id] = max(
            session_best[session_id], llm_scores[str(episode["episode_id"])]
        )
    final_scores = {
        episode_id: (
            0.02 * llm_scores[episode_id]
            + 16.0 / (20.0 + cross_ranks[episode_id])
            + 16.0 / (20.0 + expansion_ranks[episode_id])
            + 0.5 * rrf.get(episode_id, 0.0)
            + 0.004
            * session_best.get(
                str(by_id[episode_id].get("session_id") or episode_id), 0
            )
        )
        for episode_id in prelim_ids
    }
    ranked_ids = sorted(
        prelim_ids,
        key=lambda episode_id: (
            -final_scores[episode_id],
            original_position[episode_id],
        ),
    )
    selected_ids = ranked_ids[: min(max(1, top_k), len(ranked_ids))]
    diagnostics = {
        "schema_version": "longmemeval-gold-blind-reranker-v1",
        "candidate_count": len(episodes),
        "reranked_candidate_count": len(ranked_ids),
        "selected_count": len(selected_ids),
        "top_k": top_k,
        "chunk_size": chunk_size,
        "ranking_formula": (
            "0.02*fine_grained_llm_relevance + 16/(20+turn_cross_encoder_rank) + "
            "16/(20+semantic_expansion_rank) + 0.5*multi_source_rrf + "
            "0.004*session_best_relevance"
        ),
        "prefilter_size": len(prelim_ids),
        "llm_chunk_count": len(starts),
        "llm_workers": max(1, min(llm_workers, len(starts))),
        "selected_episode_ids": selected_ids,
        "ranked_episode_ids": ranked_ids,
        "llm_relevance_scores": llm_scores,
        "turn_cross_encoder_ranks": cross_ranks,
        "semantic_expansion_ranks": expansion_ranks,
        "rrf_scores": {key: round(value, 8) for key, value in rrf.items()},
        "semantic_expansion": expansion,
        "gold_or_answer_labels_available_to_reranker": False,
    }
    return [by_id[episode_id] for episode_id in selected_ids], diagnostics


def rerank_retrieved_episodes_fast(
    *,
    question: str,
    question_date: str,
    plan: dict[str, Any],
    retrieval: dict[str, Any],
    episodes: list[dict[str, Any]],
    cross_encoder: Any,
    top_k: int = 20,
    cross_encoder_batch_size: int = 128,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministic, API-free reranking over the existing Step-5 pool."""
    if not episodes:
        return [], {"selected_episode_ids": [], "candidate_count": 0}
    lexical_cues = {
        "target_categories": [question],
        "action_paraphrases": _flatten(_safe_plan(plan)),
        "concrete_subtypes": [],
        "completed_cues": ["completed", "bought", "visited", "attended", "finished"],
    }
    lexical_ranks = _expansion_ranks(episodes, lexical_cues)
    cross_ranks = _turn_cross_encoder_ranks(
        episodes,
        question=question,
        question_date=question_date,
        plan=plan,
        cross_encoder=cross_encoder,
        batch_size=cross_encoder_batch_size,
    )
    rrf = _rrf_scores(retrieval)
    original = {
        str(episode["episode_id"]): index for index, episode in enumerate(episodes)
    }
    scores = {
        episode_id: (
            24.0 / (20.0 + cross_ranks[episode_id])
            + 12.0 / (20.0 + lexical_ranks[episode_id])
            + 1.0 * rrf.get(episode_id, 0.0)
        )
        for episode_id in original
    }
    ranked_ids = sorted(
        original,
        key=lambda episode_id: (-scores[episode_id], original[episode_id]),
    )
    selected_ids = ranked_ids[: min(max(1, top_k), len(ranked_ids))]
    by_id = {str(episode["episode_id"]): episode for episode in episodes}
    diagnostics = {
        "schema_version": "longmemeval-gold-blind-fast-reranker-v1",
        "mode": "fast_no_llm",
        "candidate_count": len(episodes),
        "selected_count": len(selected_ids),
        "top_k": top_k,
        "ranking_formula": (
            "24/(20+turn_cross_encoder_rank) + "
            "12/(20+query_plan_lexical_rank) + multi_source_rrf"
        ),
        "selected_episode_ids": selected_ids,
        "ranked_episode_ids": ranked_ids,
        "turn_cross_encoder_ranks": cross_ranks,
        "query_plan_lexical_ranks": lexical_ranks,
        "rrf_scores": {key: round(value, 8) for key, value in rrf.items()},
        "final_scores": {key: round(value, 8) for key, value in scores.items()},
        "llm_api_call_count": 0,
        "gold_or_answer_labels_available_to_reranker": False,
    }
    return [by_id[episode_id] for episode_id in selected_ids], diagnostics
