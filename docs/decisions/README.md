# Decision log

One page, options/choice/reason. Decisions with a full write-up are linked; the rest are
summarized here only.

## Evaluation integrity

**Frozen test sets.** *Options:* tune extractors/models against ADE test and glaucoma to
maximize headline numbers, or keep them untouched. *Choice:* ADE test and glaucoma are
report-only; all rules/model development and error analysis happens on ADE dev or synthetic
data. *Reason:* a test score that shaped the system under test isn't a test score.

**V2 selection rule (pre-registered).** *Options:* pick whichever of V2/V3 scores highest on a
single headline number after the fact, or commit to a rule before looking at test-split results.
*Choice:* promote V3 over V2 only if F1 is not clearly worse **and** abbreviation recall improves,
both measured on ADE dev. V3 didn't clear this bar (identical abbreviation recall to V2 at seed
42, worse precision at seed 1337) → **V2 selected**. *Reason:* choosing criteria after seeing
results overfits the selection itself to the dev set.

**V3 synthetic-abbreviation audit.** *Options:* accept V3's 1.000 synthetic-abbreviation score as
supporting evidence, or audit it for leakage/shortcut learning first. *Choice:* audited before
freezing Phase 3 — no document/near-duplicate leakage, but near-total surface/dose/negative
overlap between the training and held-out abbreviation documents; the 1.000 is within-generator
diagnostic, not a generalization claim. *Reason:* a perfect held-out score needs to rule out
contamination and shortcut learning before it's trusted. Full write-up:
[`0002-v3-synthetic-abbreviation-audit.md`](0002-v3-synthetic-abbreviation-audit.md).

## Extraction design

**RxNorm lexicon: flag ambiguous names, don't delete them.** *Options:* drop ambiguous
common-English-word names (iron, oxygen, sodium) from the lexicon, or keep them gated behind a
context check. *Choice:* keep every name; ambiguous ones are matched only with a nearby dose,
route, or medication-verb context (`*_context` lexicon modes). *Reason:* dropping loses real
recall; an ungated match on a common word is a worse failure than a missed one. Full write-up:
[`0001-rxnorm-lexicon-ambiguity.md`](0001-rxnorm-lexicon-ambiguity.md).

**Conservative, adjacency-based dose attribution.** *Options:* attribute any strength/dosage/route
in a sentence to the nearest drug mention, or only to one immediately adjacent with nothing (no
other drug, "and", comma-separated item) in between. *Choice:* adjacency-only. *Reason:* a sentence
listing several drugs can place a dose far from the drug it actually belongs to; nearest-match
attribution invents wrong drug-dose pairs. Adjacency-only trades some recall for not fabricating
pairings. (`src/lablens/extract_rules.py`, around the dose-attribution regexes.)

**No Med7 (or other off-the-shelf pretrained medication-NER model).** *Options:* add Med7 as a
fourth extractor baseline, or keep three (rules, fine-tuned Flan-T5, local LLM). *Choice:* keep
three; Med7 and similar models were not evaluated. *Reason:* scope decision, not an evaluation —
three extractors already cover the comparisons this project needs. Adding an off-the-shelf
baseline is possible future work.

## Explanations and the discharge summary (Phase 4)

**The model never writes a patient-specific fact.** *Options:* let the LLM write the whole
explanation including dose and schedule, or render patient facts deterministically and let it
write only the general description. *Choice:* deterministic template for every extracted field;
the model only rephrases a reference passage. *Reason:* a hallucinated dose is the one failure
this project cannot accept, and the literature it is built on
([background.md](../background.md)) finds exactly that failure in LLM-written discharge text.
A fact that comes from a template cannot be invented.

**An RxClass-only fact is rendered by template, not by the model.** *Options:* send every
retrieved passage through the LLM for a consistent voice, or short-circuit the ones that need
no rephrasing. *Choice:* a class fact ("X belongs to the Y drug class") is assembled at
corpus-build time and shown as-is; only MedQuAD/MeSH passages reach the model. *Reason:* a
class name needs no rewriting, so routing it through an LLM buys nothing and adds a
hallucination surface. The evaluation reports how many descriptions came from each path.

**Retrieval relevance is a grounding rule, not a score threshold.** *Options:* pick a BM25
score cutoff, or require the passage to name the drug. *Choice:* a passage is eligible only if
it literally names the drug (checked at build time); BM25 only ranks among eligible passages.
*Reason:* a raw score cutoff cannot be pre-registered honestly — it is uninterpretable until
you have looked at the distribution, which is the thing this project forbids. A grounding
criterion has nothing to tune.

**Readability is measured on the drug-name-masked text, and reported rather than enforced.**
*Options:* gate on a reading-grade target, or report it; score the text as shown, or with drug
names masked. *Choice:* report only, against grade 8, on the masked score. *Reason:* readable
and accurate are different axes and a hard gate would reject correct text for naming a
polysyllabic drug; and an unmasked grade largely measures the drug's name, which cannot be
reworded without breaking grounding.

**The brand→generic map does not touch `drugs_match`.** *Options:* fix §7's brand/generic gap
everywhere now that a map exists, or scope the map to the new feature. *Choice:* retrieval and
display only. *Reason:* `ade_eval.drugs_match` feeds frozen-set scores, and changing it would
move published numbers — the same reason [bias.md](../bias.md) left the gap open. The map is
also built from RxNav alone, never from `synthetic_data.py`'s own `generic` field, which would
be circular against the evaluation.

**Allergies are read separately, never through an extractor.** *Options:* let the summary reuse
the medication records, or read allergy sections directly. *Choice:* `summary.collect_allergies`
returns verbatim `AllergyMention` spans from `Section.ALLERGIES` chunks, a different type from
`Medication`. *Reason:* `extract_cascade` skips allergy chunks before any extractor runs so an
allergy can never become a medication; that invariant has to survive the summary, and a
separate type is what enforces it.

**Description cache, reversing the earlier "do not cache explanations" call.** *Options:* keep
explanations uncached as originally decided, or cache the general description once its latency
was measured. *Choice:* cache the generated text and gate verdict, keyed by drug + citation +
passage content + model + prompt version -- never anything patient-specific; a rejection is
cached, a `generator_unavailable` failure is not. *Reason:* the first `explain_eval` run measured
generation as the dominant, over-budget cost (10.585s avg per explanation), which the original
"cheap to regenerate" reasoning no longer holds against; a drug's description does not depend on
the patient, so reuse carries none of the staleness risk that reasoning was guarding against.
Full write-up: [docs/architecture.md](../architecture.md), section 10b, "Description cache".

**Generation model: qwen2.5:7b-instruct-q4_K_M, not qwen3:4b.** *Options:* keep qwen3:4b and
work around its reasoning, or switch to a model that does not reason. *Choice:* switched, before
any `explain_eval` run — recorded as an availability decision, not a result of measured quality.
*Reason:* `think: False` measurably does not suppress qwen3:4b's reasoning under the installed
Ollama version (a request hung past 400 s with the JSON schema both generation call sites use);
qwen2.5:7b-instruct-q4_K_M has no reasoning behaviour to suppress and measures 31 tokens/4.8 s
per call against qwen3's ~430 tokens/~50 s. Full write-up, measurements and the three guards
added alongside it (passage word cap, `num_predict` cap, generation timeout):
[docs/architecture.md](../architecture.md), section 10b, "Generation model decision".

## Q&A with RAG (Phase 4)

**A curated shorthand glossary is a third source class, alongside the document and the
reference corpus.** *Options:* answer "what does BID mean?" by routing it into the reference
corpus like any other general question, or give prescription notation its own small, committed
table. *Choice:* a separate module (`glossary.py`), deterministic, cited to its own table
(`source="glossary"`), checked by tests that no entry names a drug or gives an instruction.
*Reason:* notation has no reference-corpus passage behind it to cite, and MedQuAD/MeSH do not
reliably define "BID" as shorthand; a glossary entry is also the one place a third citation
kind was needed to keep §8's citation rule ("every generated claim is cited, or it abstains")
true without exception, the same reasoning that gave RxClass facts their own template path.

**The advice decline is pure: no citation, no document fact, no number.** *Options:* decline,
then also show what the document says about the named drug (still template-only, still
grounded, still phrased as a report), or decline with nothing else. *Choice:* nothing else — one
fixed, exactly-matchable message ending in a pointer to a question this module can answer.
*Reason:* a document fact placed directly under a declined advice question reads as the answer
to it regardless of how it is phrased — "your document lists this as stopped" under "should I
stop this?" is agreement by placement, not a report. A fixed message is also the only version
scoreable by exact string equality, which is what keeps decline rate from becoming a judgment
call. If a richer decline is wanted later, it needs its own reader-comprehension check before it
ships, not a convenience added here.

**Allergy matching is literal name and brand/generic equivalence only — never drug class or
cross-reactivity.** *Options:* infer that a question drug shares a class with a listed allergy
(penicillin listed, amoxicillin asked about → treat as the same allergy class), or match only
what the document and the question literally name, with brand↔generic equivalence
(`rxnorm_brands.generics_for`) allowed. *Choice:* literal and brand/generic only. A drug sharing
a class with a listed allergy but not itself listed gets the ordinary "not in your document"
answer plus a fixed pointer to a pharmacist (`qa_fields.ALLERGY_CLASS_POINTER`), appended
whenever the document carries any allergy section at all. *Reason:* this module has no clinical
notion of drug class and must not invent one at query time — a class-based match would be the
system making an inference it has no basis for, the same line the advice decline draws. The
pointer is added conservatively (whenever an allergy section exists, not only when a relation is
suspected) for the same reason: it costs nothing to say and the module cannot rule a relation
out.

## Data pipeline

**Deduplication normalizes but never strips punctuation.** *Options:* dedupe the note pool by
exact text, or normalize first (casefold + collapse whitespace), or also strip punctuation.
*Choice:* casefold + collapse whitespace only; punctuation preserved. *Reason:* punctuation can be
clinically meaningful ("2.5 mg" vs. "25 mg" differ by a period alone) — stripping it would merge
notes that aren't actually duplicates.

**Held-out exclusion fix.** *Found:* `HELD_OUT_NOTE_INDEXES` is 25 integer row positions, but
every consumer tested `row["idx"] in HELD_OUT_NOTE_INDEXES` against `idx`, a **string** from a
different id space — the test was always `False`. *Choice:* `lablens.splits.resolve_held_out_ids`
resolves the 25 row positions to actual ids before exclusion. *Reason:* the latent bug had let 1 of
25 reserved notes into `train.jsonl`; no reported evaluation had read those notes yet, but the
fix closes the gap before one could. Full detail: `docs/bias.md`, "Defect fixed: the held-out
exclusion never excluded anything."

**Synthetic data training-use policy (changed 2026-12-07).** *Options:* keep the original rule
("no extractor is ever retrained on synthetic data"), or allow training on it with a narrower
restriction on how scores from it can be used. *Choice:* synthetic documents may train a model, but
only in the V3 ablation; a model trained on this generator's output is still scored on the
synthetic sets, but those scores are reported only, never used to select a model. *Reason:*
training on synthetic data without that restriction would let a model's own training distribution
validate itself. Full detail: `docs/data_card.md`, "Synthetic Discharge Documents."

**Deferred: `ade_data` performance optimization.** *Options:* optimize `ade_data`'s rebuild/leakage
check now, or defer it. *Choice:* deferred to Phase 4, along with hyperparameter search and new
frameworks. *Reason:* Phase 3's scope was the data rebuild, V2/V3 ablation, and final evaluation;
none of the deferred items block that.
