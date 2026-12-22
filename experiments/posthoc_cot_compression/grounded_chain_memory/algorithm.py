from __future__ import annotations

import re

from experiments.posthoc_cot_compression.musique_visual_memory.selection import (
    _content_words, _redundancy, split_steps, step_score,
)


VERSION = "broad_salience_with_grounded_links_v1"
FILLER = {
    "got it let s see", "got it let s tackle this question",
    "got it let s tackle this question step by step",
    "let s break this down", "let s see", "okay", "wait", "wait no",
    "wait let me check", "let me check again", "not relevant",
    "not helpful", "not helpful here", "yes that seems right",
    "this is tricky", "first let s parse the question",
}
DISMISSAL_PHRASE = re.compile(r"\b(?:not relevant|not helpful|irrelevant)\b", re.I)
DISCOURSE = re.compile(r"^(?:so|thus|therefore|hence)[,;:\s]+", re.I)
PRONOUN_START = re.compile(
    r"^(?:he|she|it|they|his|her|its|their|this|that|these|those)\b", re.I,
)
DESCRIPTIVE_START = re.compile(
    r"^the\s+(?:state|country|city|person|company|organization|area|region|"
    r"place|religion|word|group)\b", re.I,
)


def normalized(step: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", step.lower()).strip()


def is_filler(step: str) -> bool:
    return normalized(step) in FILLER


def explicitly_dismissed(steps: list[str], index: int) -> bool:
    if DISMISSAL_PHRASE.search(steps[index]):
        return True
    # Only a numbered paragraph summary can inherit the next sentence's
    # dismissal. A normal fact preceding a dismissed paragraph must survive.
    return (bool(re.search(r"\bparagraph\s*\[?\d+\]?", steps[index], re.I)) and
            index + 1 < len(steps) and
            bool(DISMISSAL_PHRASE.search(steps[index + 1])))


def compact(step: str) -> str:
    """Only remove a leading discourse marker; never invent or paraphrase facts."""
    return DISCOURSE.sub("", step.strip()).strip()


def needs_antecedent(step: str) -> bool:
    text = compact(step)
    if PRONOUN_START.match(text):
        return True
    if DESCRIPTIVE_START.match(text):
        # "The country that released Ankahi" names its referent, while
        # "the state is South Carolina" only names the resulting state.
        subject = re.split(r"\b(?:is|are|was|were|became)\b", text, maxsplit=1,
                           flags=re.I)[0]
        return not bool(re.search(r"\b[A-Z][a-z]{2,}\b", subject[4:]))
    return False


def antecedent_index(steps: list[str], index: int) -> int | None:
    if not needs_antecedent(steps[index]):
        return None
    for earlier in range(index - 1, max(-1, index - 4), -1):
        text = compact(steps[earlier])
        dismissed = explicitly_dismissed(steps, earlier)
        if (len(text) >= 20 and not is_filler(text) and not dismissed and
                "?" not in text and
                re.search(r"\b[A-Z][a-z]{2,}\b", text[1:])):
            return earlier
    return None


def render(steps: list[str], indices: set[int]) -> str:
    seen, lines = set(), []
    for index in sorted(indices):
        text = compact(steps[index])
        key = normalized(text)
        if text and key and key not in seen:
            seen.add(key)
            lines.append(text)
    return "\n".join(lines)


def select_memory(processor, old_question: str, reasoning: str, old_answer: str,
                  incremental_tokens, budget: int = 247) -> dict:
    """Use the frozen broad score; include verbatim antecedents when needed.

    The future questions and their answers are not inputs. The emitted words all
    come from the completed source trace, apart from removed discourse markers.
    """
    steps = split_steps(reasoning)
    if not steps:
        raise ValueError("Empty source reasoning")
    eligible = [i for i, step in enumerate(steps)
                if not is_filler(step) and not explicitly_dismissed(steps, i)]
    scores = [step_score(step, " ".join(steps[i + 1:])) for i, step in enumerate(steps)]
    words = [_content_words(step) for step in steps]
    remaining = set(eligible)
    selected_source: set[int] = set()
    selected_focus: list[int] = []
    links: dict[int, int] = {}

    while remaining:
        ranked = sorted(
            remaining,
            key=lambda i: (-(scores[i] - 4.0 * max(
                (_redundancy(words[i], words[j]) for j in selected_focus),
                default=0.0)), i),
        )
        added = False
        for index in ranked:
            remaining.remove(index)
            parent = antecedent_index(steps, index)
            required = {index} | ({parent} if parent is not None else set())
            proposal = selected_source | required
            if proposal == selected_source:
                continue
            text = render(steps, proposal)
            if incremental_tokens(processor, old_question, text, old_answer) > budget:
                continue
            selected_source = proposal
            selected_focus.append(index)
            if parent is not None:
                links[index] = parent
            added = True
            break
        if not added:
            break

    memory = render(steps, selected_source)
    return {
        "method_version": VERSION,
        "memory_text": memory,
        "source_sentence_count": len(steps),
        "candidate_step_count": len(eligible),
        "selected_source_indices": sorted(selected_source),
        "selected_focus_indices": sorted(selected_focus),
        "antecedent_links": [{"step": i, "antecedent": links[i]} for i in sorted(links)],
        "selected_units": [compact(steps[i]) for i in sorted(selected_source)],
        "incremental_memory_tokens": incremental_tokens(
            processor, old_question, memory, old_answer,
        ),
    }
