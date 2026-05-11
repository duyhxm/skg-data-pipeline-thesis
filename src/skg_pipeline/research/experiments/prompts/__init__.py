"""Thin prompt wrappers for benchmark tasks.

Each wrapper provides a consistent ``render_extraction()`` interface
so the benchmark thin loop can call production prompts uniformly
regardless of whether the production module uses classes, module-level
strings, or module-level functions.

Exports
-------
_AffiliationPromptWrapper
    Wraps ``affiliation_extraction.prompts.AffiliationExtractionPrompts`` class.
_CitationPromptWrapper
    Wraps ``citation_extraction.prompts`` module-level string constants.
_OntologyPromptWrapper
    Wraps ``ontology_extraction.prompts`` module-level functions.
"""

from __future__ import annotations

from ._affiliation import _AffiliationPromptWrapper
from ._citation import _CitationPromptWrapper
from ._ontology import _OntologyPromptWrapper

__all__ = [
    "_AffiliationPromptWrapper",
    "_CitationPromptWrapper",
    "_OntologyPromptWrapper",
]
