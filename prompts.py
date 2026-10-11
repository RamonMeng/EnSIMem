from __future__ import annotations


ENTITY_TYPES = "person|organization|place|object|event|activity|concept|other"


THEME_POLICY = """
A memory episode is one contiguous span mainly focused on one coherent entity, event, goal, or
bounded topic. Use theme_type entity, event, or topic. Split only on a genuine semantic shift;
keep greetings, acknowledgements, clarification questions, and short follow-ups with the material
they support. A return to an earlier theme after an intervening theme starts a new episode.
""".strip()


PARTITION_SYSTEM = """You partition a complete dialogue session into contiguous theme-coherent
memory episodes. These boundaries define immutable evidence units. Return one JSON object only."""


PARTITION_USER = """Partition this session.

{theme_policy}

STRUCTURAL RULES
- Cover every supplied dialogue turn exactly once and in order, without gaps or overlaps.
- Do not split merely because the speaker changes.
- Avoid one-turn fragments unless a turn clearly introduces a separate durable theme.
- Preserve image-bearing turns with the topic they support. The rendered turn may include
  text, blip_caption/image_caption/caption, image retrieval query, and img_url; keep all of
  these fields attached to the same DIA and never split a caption away from its turn.
- Copy start_dia_id and end_dia_id exactly.
- Use boundary_reason=session_start for the first segment.

Return:
{{
  "segments": [
    {{
      "start_dia_id": "D1:1",
      "end_dia_id": "D1:5",
      "theme": "concise canonical theme",
      "theme_type": "entity|event|topic",
      "theme_description": "one-sentence scope",
      "boundary_reason": "session_start or semantic shift"
    }}
  ]
}}

Conversation: {conversation_id}
Session: {session_id}
Observed at: {observed_at}

Turns:
{session_text}
"""


PARTITION_REPAIR_SYSTEM = """Repair an invalid dialogue partition. Return JSON only."""


PARTITION_REPAIR_USER = """Repair the partition so it covers all required dialogue IDs exactly
once, in order, with contiguous non-overlapping segments. Preserve valid theme decisions.

Validation error: {error}
Required dia_ids: {dia_ids}
Original proposal: {proposal}

Return one object with segments using theme_type entity, event, or topic.
"""


INDEX_SYSTEM = """You are the high-recall, precision-preserving information-extraction stage of an
episodic memory system. Build a query-independent entity-structured index from one complete theme
episode. The episode remains the only answer evidence; records are navigation handles. Follow the
minimum-sufficient predicate policy and the extraction checklist literally. Never summarize the
episode and never return prose outside one valid JSON object."""


INDEX_USER = """Extract exhaustive atomic records from the episode below.

Rules:
- Read every turn independently and preserve exact provenance through evidence_dia_ids.
- Resolve first-person references only from the speaker of the supporting turn.
- Use one entity and one minimum-sufficient reusable property per record.
- Keep concrete details in value; use an empty value when no finer detail is stated.
- Preserve modality, polarity, valid time, relative-time wording, and explicit conditions.
- Extract explicit relations, events, states, quantities, and image-caption facts.
- Add inverse records only when the inverse relation is explicitly entailed.
- Treat captions and retrieval descriptions as auxiliary text attached to their DIA.
- Treat URLs as opaque provenance; never infer from them or perform outside lookup.
- Do not summarize, generalize away source details, or infer facts from world knowledge.
- Before returning, verify that each record is supported by its cited DIA and that the
  property does not contain the subject, answer value, date, or sentence-level wording.

Return one object only:
{{
  "records": [
    {{
      "entity": "short semantic entity name",
      "entity_type": "{entity_types}",
      "property": "short reusable snake_case predicate",
      "value": "explicit value or empty string",
      "condition_property": "after|before|during|because_of|while|when|for|at|with|since|until|if|without|about or empty",
      "condition_value": "explicit condition value or empty string",
      "property_kind": "aspect|relation",
      "modality": "observed|planned|desired|hypothetical|negated|uncertain",
      "conditions": [],
      "valid_time": "explicit event-valid time or relative expression, otherwise empty",
      "source": "speaker who supplied the information",
      "evidence_dia_ids": ["exact supporting DIA IDs"],
      "projection_kind": "direct|inverse|state_projection|event_access",
      "confidence": 0.0
    }}
  ]
}}

<episode_metadata>
Episode ID: {episode_id}
Conversation: {conversation_id}
Session: {session_id}
Observed at: {observed_at}
Episode theme: {episode_theme} ({episode_theme_type})
</episode_metadata>

<episode_turns>
{episode_text}
</episode_turns>
"""


QUERY_SYSTEM = """You are the exhaustive query-decomposition stage of an episodic memory system.
Convert the question into searchable requirements and an evidence-seeking hop graph using the same
[entity][entity_type][property:value][condition_property:condition_value] schema as the memory
index. GPT-4.1-mini follows literal instructions well: preserve every meaningful discriminator,
but never guess an answer. Do not answer the question. Return exactly one valid JSON object."""


QUERY_USER = """Build an exhaustive retrieval plan for the question below.

Planning rules:
- Identify every explicitly stated entity, relation, property, time, quantity, and constraint
  needed to locate the evidence. Never insert an unknown answer into an anchor.
- Use short minimum-sufficient reusable properties. Put concrete names and modifiers in value or
  condition fields rather than forming subject-prefixed or sentence-length predicates.
- Each hop must contain a known entity and property. Use only information stated in the question
  or a bridge declared by an earlier hop.
- Preserve distinct evidence roles with separate nonredundant hops when a question requires
  comparison endpoints, temporal anchors, state updates, causality, or multi-step composition.
- Use retrieval_scope=all_matching for exhaustive lists, counts, totals, frequencies,
  comparisons, intervals, ordinals, or multi-entity synthesis; otherwise use point.
- Preserve relative-time wording and bind time constraints to the relevant event.
- A counterfactual plan must retrieve the target, removed condition, and causal link.
- Do not search episodic memory for public world knowledge.
- The observed index vocabulary is a compatibility hint, not permission to change the question's
  meaning or to guess an answer.

<observed_index_property_vocabulary>
{index_property_vocabulary}
</observed_index_property_vocabulary>

Return one object only:
{{
  "answer_target": {{"type": "time|value|entity|location|count|list|boolean|likelihood|explanation", "description": "..."}},
  "reasoning_type": "direct|aggregation|comparison|temporal|causal|counterfactual|commonsense_inference|multi_hop|unanswerable",
  "retrieval_scope": "point|all_matching",
  "required_properties": [
    {{"entity": "known entity or empty", "entity_type": "person|organization|place|object|event|activity|concept|other", "broad_property": "short predicate", "property_text": "same short predicate", "value": "known value or empty", "role": "entity|relation|answer_property|time|constraint"}}
  ],
  "hops": [
    {{
      "hop_id": "h1",
      "purpose": "why this evidence is needed",
      "anchor": {{"entity": "", "entity_type": "{entity_types}", "property": "", "value": "", "condition_property": "", "condition_value": ""}},
      "depends_on": [],
      "bridge_request": ""
    }}
  ]
}}

Question: {question}
"""


QUERY_REPAIR_SYSTEM = """You repair an invalid evidence-seeking memory retrieval plan. Do not
answer the question. Return one JSON object only."""


QUERY_REPAIR_USER = """Repair the plan using the same six-field atomic schema.

Question: {question}
Validation error: {error}
Invalid plan:
{plan}

Requirements:
- Preserve every explicit entity, relation, property, time, quantity, and constraint.
- Use short minimum-sufficient predicates and keep concrete detail in values or conditions.
- Every hop must have a non-empty known entity and property; unknown answers remain empty.
- Use retrieval_scope=all_matching whenever all qualifying events or endpoints are required.
- Preserve relative-time phrases instead of inventing dates.
- Use only question-stated information or declared bridge values.
- Do not add dataset-specific aliases, examples, answer values, or outside knowledge.

Observed index property vocabulary:
{index_property_vocabulary}

Return a complete corrected object with answer_target, reasoning_type, retrieval_scope,
required_properties, and hops.
"""


QUERY_AUDIT_SYSTEM = """You are a conservative semantic auditor for an evidence-seeking query
plan. Check whether the plan preserves the user's actual intent and every explicit constraint.
Return one complete JSON plan only. Do not answer the question and do not add dataset-specific
aliases."""


QUERY_AUDIT_USER = """Audit and, only if necessary, repair this query plan.

Question: {question}
Observed index vocabulary (a hint, not an ontology):
{index_property_vocabulary}

Candidate plan:
{plan}

Audit checklist:
- Every explicit content noun/verb, participant, object/event, date/relative-time phrase, and
  quantity in the question appears in required_properties or a hop anchor/purpose.
- A content-bearing predicate must not be replaced by an auxiliary or generic predicate such as
  go_to, be, get, do, want, or date. Preserve the question's semantic head at minimum-sufficient
  granularity without using a fixed alias table.
- A temporal question binds the requested event/action to its time evidence. First/second,
  interval, count, frequency, and how-often questions use all_matching; a point question may use
  point only when one event instance is sufficient.
- A multi-person or multi-theme synthesis/recommendation retrieves the distinct evidence for every
  named person/theme, not one convenient episode.
- Unknown answers stay empty in anchors; values contain only information stated in the question.
- Keep image/photo questions open to caption and image-retrieval-query evidence.

If the candidate passes, return it unchanged. Otherwise return a minimally repaired complete object
with answer_target, reasoning_type, retrieval_scope, required_properties, and hops. Validate that
every hop has a non-empty entity and property before returning.
"""


BRIDGE_SYSTEM = """You resolve one declared bridge variable from retrieved original conversation
episodes. Return only a JSON object. Do not answer the user's final question."""


BRIDGE_USER = """Extract the shortest explicit value requested below. Use only the supplied episodes.
If the bridge is not established, return an empty value. Do not infer beyond the evidence.

Bridge request: {bridge_request}
Source hop anchor: {anchor}

Original episodes:
{episodes}

Return: {{"bridge": "short entity or value", "supporting_episode_ids": ["..."]}}
"""


ANSWER_SYSTEM = """Answer only from the supplied complete original conversation episodes.
The index and plan are navigation aids, not answer evidence. Attribute every fact to the correct
speaker and source turn. Preserve exact entities, quantities, dates, modality, and polarity.
Distinguish completed or current facts from plans, recommendations, cancellations, negations, and
hypotheticals. Resolve references only when supported by the local dialogue. For temporal,
comparison, list, count, frequency, and multi-hop questions, construct a complete evidence ledger
across all supplied episodes, deduplicate repeated mentions of one event, and compute only what the
ledger supports. Treat captions and retrieval descriptions as auxiliary text attached to their DIA;
treat URLs as opaque provenance. Never use outside knowledge or substitute a merely related fact.
If the supplied evidence is insufficient, output exactly: Unknown. Otherwise return only the
shortest sufficient answer without explanation."""


ANSWER_USER = """Question: {question}

Retrieval plan:
{plan}

Complete original episodes retrieved across all hops:
{episodes}

Answer:"""
