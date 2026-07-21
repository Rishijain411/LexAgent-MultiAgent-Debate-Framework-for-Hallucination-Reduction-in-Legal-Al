# LexAgent v2.0 | Phase 4 | baselines/citation_utils.py
"""
Shared utility for citation extraction across all baseline methods.

Defined here (not in __init__.py) to avoid circular imports when
baseline modules are imported by the package initialiser.
"""

import re
from typing import List


def _extract_citations_regex(text: str) -> List[dict]:
    """Extract case citations from raw text using regex.

    Matches patterns like "Case Name v. Case Name, [citation]".
    Single canonical version shared across ALL baselines for consistency —
    zero_shot, naive_rag, self_consistency_rag, and cot_rag all call this.

    Args:
        text: Raw LLM-generated answer text.

    Returns:
        List of dicts with 'case_name' and 'raw_cite' keys, capped at 5.
    """
    if not text:
        return []
    pattern = r'([A-Z][a-zA-Z\s]+v\.?\s+[A-Z][a-zA-Z\s,\.]+)'
    matches = re.findall(pattern, text)
    return [{"case_name": m.strip(), "raw_cite": m.strip()} for m in matches[:5]]
