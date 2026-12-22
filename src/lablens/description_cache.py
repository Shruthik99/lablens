"""Cache key for a generated general description.

Reuses `fetching.JsonCache` for storage unchanged -- this module only shapes the key. A
general description depends on the drug's own name, the cited reference passage, the model,
and the prompt -- never on anything patient-specific (dose, route, frequency, duration, or
document text). `cache_key` takes no patient field as an argument at all, which is what makes
"patient facts are never cached" a structural guarantee rather than a runtime check.

Unlike `fetching.py`, this is not a build-time-only tool: it sits alongside `explanations.py`,
a future serving path, so it must stay free of the same pyyaml-on-the-serving-path concern
`lablens.retrieval`'s own module docstring already states.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from lablens.grounding import normalize

DEFAULT_CACHE_DIR = Path("data/description_cache")


def cache_key(
    *,
    drug: str,
    citation_id: str,
    passage_text: str,
    model: str,
    prompt_version: str,
    num_predict: int,
) -> str:
    """A key that changes whenever anything that could change the generated text does.

    Every generation-affecting knob is folded directly into the key -- the same convention
    docs/architecture.md section 9's proposed chunk cache uses
    (`sha256(chunk_text + model_version)`) -- rather than a separate version field, so a model,
    prompt, or corpus change invalidates stale entries by construction instead of relying on a
    human to bump a stored schema version.
    """
    passage_hash = hashlib.sha256(passage_text.encode("utf-8")).hexdigest()
    return "|".join(
        (
            prompt_version,
            model,
            str(num_predict),
            normalize(drug),
            citation_id,
            passage_hash,
        )
    )
