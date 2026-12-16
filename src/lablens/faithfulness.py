"""The gate every model-written sentence crosses before a reader sees it.

The rule: each number and each drug name in generated text must literally appear in that
text's **allowed source**. One failure rejects the whole text -- no partial credit -- and the
caller falls back to abstaining. Pre-registered before the first evaluation run, in the same
spirit as docs/decisions/README.md's "V2 selection rule".

**The allowed source is narrower than "the document or the passage".** It is a pure function
of what went into that generation's prompt:

| Generation | Allowed source |
|---|---|
| A medication's general description | the cited reference passage, and that drug's own names |
| The summary intro | the deterministic facts handed to the model |

A general description may **not** ground against the patient's document. If it could, "the
usual dose is 25 mg" would pass whenever the reader's own paperwork happened to say 25 mg --
a patient-specific value smuggled into a general claim, which architecture.md section 8
forbids in exactly that direction.

**What this gate does not do: it checks tokens, not meaning.** A sentence can clear every
check here with all its numbers and drug names grounded and still state the wrong indication,
or invert the source ("do not take with alcohol" -> "take with alcohol"), because nothing
here verifies that the claim follows from the passage. That is this gate's central
limitation. It is why the manual audit asks "does this sentence say only what the cited
passage says?" and why an automated entailment check is recorded as future work needing its
own pre-registered test, not quietly assumed.

Privacy: counts and claim *kinds* only are logged, never a drug name or a claim value -- a
drug name is patient information (architecture.md section 9).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from lablens import extract_rules
from lablens.grounding import is_drug_grounded, is_number_grounded, normalize

logger = logging.getLogger(__name__)

# Reused directly from extract_rules rather than re-derived, the same cross-module private
# reuse extract_cascade.py already does with the four context regexes. _NUMBER_RANGE keeps a
# range ("40-60") as one claim instead of letting the hyphen split off a second number;
# _FREQUENCY_RE is why no word-numeral detector is needed (see _frequency_claims).
_NUMBER_RANGE_RE = re.compile(extract_rules._NUMBER_RANGE)
_FREQUENCY_RE = extract_rules._FREQUENCY_RE

# Units that bind to a preceding number. A claim is "25 mg", never a bare "25": a bare-number
# claim is satisfied by any occurrence of that digit, so a mg -> mcg swap (a 1000x error)
# would pass unnoticed.
_UNIT_RE = re.compile(
    r"\s*(mg/dl|mmol/l|ng/ml|miu/ml|mcg|mg|g|units?|ml|tablets?|capsules?|puffs?|drops?|"
    r"days?|weeks?|months?|hours?|times?|%)\b",
    re.IGNORECASE,
)

# Spans where a digit is part of a name, not a quantity. Masked before numeric scanning so
# the "12" in "B12" is never treated as a claim. Lowercase, matched after normalization.
_NUMERIC_EXEMPTIONS = (
    "b12",
    "b6",
    "d3",
    "o2",
    "covid 19",
    "covid-19",
    "type 1",
    "type 2",
    "omega 3",
    "coenzyme q10",
)

# Source-side only. A reference passage or a fact line may write "BID" where the generated
# sentence says "twice a day"; the source entails the expansion, so adding it can only
# legitimize a quantity the source already means. Never applied to generated text, which
# would let the model's own abbreviation invent a claim.
_SOURCE_EXPANSIONS = {
    "bid": "twice a day 2 times a day",
    "tid": "three times a day 3 times a day",
    "qid": "four times a day 4 times a day",
    "qhs": "once a day at bedtime",
    "qd": "once a day 1 time a day",
    "daily": "once a day 1 time a day",
    "twice daily": "twice a day 2 times a day",
}
_EVERY_N_HOURS_RE = re.compile(r"\bq(\d+)h\b", re.IGNORECASE)


@dataclass
class FaithfulnessStats:
    """Counts of generated texts checked, rejected, and why.

    Named to sit alongside `GroundingStats` in a run record, and following its convention:
    `None` means "not applicable", never zero. A deterministic template passes `None`, since
    it is grounded by construction rather than checked and found clean.
    """

    generations_checked: int = 0
    generations_rejected: int = 0
    ungrounded_numbers: int = 0
    ungrounded_drugs: int = 0
    off_subject_drugs: int = 0
    missing_citations: int = 0
    empty_generations: int = 0
    no_passage_abstentions: int = 0
    generator_unavailable: int = 0


@dataclass(frozen=True)
class AllowedSource:
    """What one generation is permitted to say.

    `drug_names` are allowed regardless of `text`: a description of metoprolol may name
    metoprolol even if the passage spells it only in its title. `subject_names`, when set,
    additionally restricts *which* drugs may be named at all -- see `check`.
    """

    text: str
    drug_names: frozenset[str] = frozenset()
    subject_names: frozenset[str] = frozenset()
    passage_ids: frozenset[str] = frozenset()
    require_citation: bool = True


@dataclass
class CheckResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.passed


def _expand_source(text: str) -> str:
    """Append the plain-English reading of any dose abbreviation the source uses."""
    normalized = normalize(text)
    extras = [
        plain for short, plain in _SOURCE_EXPANSIONS.items() if f" {short} " in f" {normalized} "
    ]
    extras += [f"every {m.group(1)} hours" for m in _EVERY_N_HOURS_RE.finditer(normalized)]
    return f"{normalized} {' '.join(extras)}" if extras else normalized


def _mask_exemptions(text: str) -> str:
    masked = text
    for exemption in _NUMERIC_EXEMPTIONS:
        masked = masked.replace(exemption, "#" * len(exemption))
    return masked


def numeric_claims(text: str) -> list[str]:
    """Quantities asserted by `text`, each carrying its unit when one follows.

    Two families, and only two. Digit quantities are matched by extract_rules' own number
    pattern; everything else that counts as a quantity in this register -- "twice a day",
    "every 8 hours" -- is matched by extract_rules._FREQUENCY_RE. That pairing is why no
    general word-numeral detector is needed, and why ordinary prose words ("first", "one of
    your medicines") are never claims and so can never cause a spurious rejection.
    """
    normalized = _mask_exemptions(normalize(text))
    claims: list[str] = []

    for match in _NUMBER_RANGE_RE.finditer(normalized):
        number = match.group(0)
        unit = _UNIT_RE.match(normalized, match.end())
        claims.append(f"{number} {unit.group(1)}" if unit else number)

    claims.extend(match.group(0) for match in _FREQUENCY_RE.finditer(normalized))
    return claims


def drug_claims(text: str) -> list[str]:
    """Drug names asserted by `text`, found with the project's own lexicon.

    Uses the ungated `with_brands` mode rather than the context-gated default: the gate
    suppresses ambiguous names (iron, oxygen, sodium) unless a dose or route sits nearby, and
    a general description has neither. Gating here would silently skip checking exactly the
    names most likely to be wrong. An unnecessary match costs an abstention; a skipped match
    ships a hallucination.
    """
    index = extract_rules._get_index(extract_rules.WITH_BRANDS, True)
    return [name for _entry, name, _start, _end in extract_rules._find_drugs(text, index)]


def _number_is_grounded(claim: str, source: str) -> bool:
    if is_number_grounded(claim, source):
        return True
    # "25 mg" may be written "25mg" in the source; the claim is normalized with a space, so
    # retry against a space-stripped reading before calling it ungrounded.
    return is_number_grounded(claim.replace(" ", ""), source.replace(" ", ""))


def _drug_is_grounded(claim: str, source: str, allowed_names: frozenset[str]) -> bool:
    if normalize(claim) in {normalize(n) for n in allowed_names}:
        return True
    if is_drug_grounded(claim, source):
        return True
    # Detection splits hyphens into separate tokens ("hydrochloro-thiazide" -> two tokens),
    # so the space-joined surface can miss a source that spells it solid. Compare without
    # separators before rejecting.
    compact = re.sub(r"[^a-z0-9]", "", normalize(claim))
    return bool(compact) and compact in re.sub(r"[^a-z0-9]", "", normalize(source))


def check(
    text: str,
    allowed: AllowedSource,
    *,
    citation_id: str | None = None,
    stats: FaithfulnessStats | None = None,
) -> CheckResult:
    """Decide whether `text` may be shown. Every claim is checked, not short-circuited, so
    the recorded counts reflect all the reasons it failed rather than only the first."""
    if stats is not None:
        stats.generations_checked += 1
    reasons: list[str] = []

    if not text or not text.strip():
        if stats is not None:
            stats.empty_generations += 1
            stats.generations_rejected += 1
        return CheckResult(False, ["empty"])

    # A text with no numbers and no drug names would otherwise pass vacuously ("This medicine
    # helps your heart."), so a shown description must name the passage it came from.
    if allowed.require_citation and (citation_id is None or citation_id not in allowed.passage_ids):
        reasons.append("missing_or_unknown_citation")
        if stats is not None:
            stats.missing_citations += 1

    source = _expand_source(allowed.text)

    ungrounded_numbers = [c for c in numeric_claims(text) if not _number_is_grounded(c, source)]
    if ungrounded_numbers:
        reasons.append("ungrounded_number")
        if stats is not None:
            stats.ungrounded_numbers += len(ungrounded_numbers)

    ungrounded_drugs = []
    off_subject = []
    for claim in drug_claims(text):
        if allowed.subject_names and normalize(claim) not in {
            normalize(n) for n in allowed.subject_names
        }:
            off_subject.append(claim)
        elif not _drug_is_grounded(claim, source, allowed.drug_names):
            ungrounded_drugs.append(claim)
    if ungrounded_drugs:
        reasons.append("ungrounded_drug")
        if stats is not None:
            stats.ungrounded_drugs += len(ungrounded_drugs)
    if off_subject:
        reasons.append("off_subject_drug")
        if stats is not None:
            stats.off_subject_drugs += len(off_subject)

    passed = not reasons
    if not passed:
        # Counts and reason codes only -- never the claim text or the drug name.
        logger.debug("generation rejected: %s", ",".join(sorted(set(reasons))))
        if stats is not None:
            stats.generations_rejected += 1
    return CheckResult(passed, reasons)


# --- readability --------------------------------------------------------------------------

_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")
_SENTENCE_BREAK_RE = extract_rules._SENTENCE_BREAK_RE
_WORD_RE = re.compile(r"[A-Za-z']+")

DRUG_NAME_PLACEHOLDER = "drug"


def syllables(word: str) -> int:
    """Approximate English syllable count: vowel groups, less a silent trailing "e", never
    below 1. A heuristic, which is all Flesch-Kincaid needs and all a dependency-free
    implementation can offer."""
    lowered = word.lower().strip("'")
    if not lowered:
        return 0
    count = len(_VOWEL_GROUP_RE.findall(lowered))
    if lowered.endswith("e") and not lowered.endswith(("le", "ee")) and count > 1:
        count -= 1
    return max(count, 1)


def flesch_kincaid_grade(text: str) -> float | None:
    """US grade level. None for text with no sentence or no word to measure."""
    sentences = [s for s in _SENTENCE_BREAK_RE.split(text.strip()) if s.strip()]
    words = _WORD_RE.findall(text)
    if not sentences or not words:
        return None
    total_syllables = sum(syllables(word) for word in words)
    return 0.39 * (len(words) / len(sentences)) + 11.8 * (total_syllables / len(words)) - 15.59


def mask_drug_names(text: str) -> str:
    """Replace lexicon drug names with a short placeholder.

    Drug names are long, polysyllabic and cannot be reworded without breaking grounding, so
    they inflate Flesch-Kincaid for reasons unrelated to how readable the prose is. The
    grade-8 target is applied to the masked score for exactly that reason.
    """
    index = extract_rules._get_index(extract_rules.WITH_BRANDS, True)
    spans = [(start, end) for _entry, _name, start, end in extract_rules._find_drugs(text, index)]
    out = text
    for start, end in sorted(spans, reverse=True):
        out = out[:start] + DRUG_NAME_PLACEHOLDER + out[end:]
    return out


def readability(text: str) -> tuple[float | None, float | None]:
    """(raw grade, drug-name-masked grade). Reported, never enforced."""
    return flesch_kincaid_grade(text), flesch_kincaid_grade(mask_drug_names(text))
