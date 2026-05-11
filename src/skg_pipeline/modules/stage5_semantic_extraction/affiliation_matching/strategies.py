"""Deterministic author matching strategies for affiliation matching."""

from __future__ import annotations

from dataclasses import dataclass

from rapidfuzz import fuzz


@dataclass(frozen=True, slots=True)
class MatchResult:
    """A single extracted-to-core author match."""

    extracted_author_index: int
    core_author_index: int
    confidence: float
    strategy: str


class ExactMatchStrategy:
    """Match normalized author names using exact equality."""

    def match(
        self,
        normalized_extracted: list[str],
        normalized_core: list[str],
        *,
        excluded_extracted: set[int],
        excluded_core: set[int],
    ) -> list[MatchResult]:
        matched_extracted = set(excluded_extracted)
        matched_core = set(excluded_core)
        matches: list[MatchResult] = []

        for extracted_index, extracted_name in enumerate(normalized_extracted):
            if extracted_index in matched_extracted:
                continue

            for core_index, core_name in enumerate(normalized_core):
                if core_index in matched_core:
                    continue
                if extracted_name != core_name:
                    continue

                matches.append(
                    MatchResult(
                        extracted_author_index=extracted_index,
                        core_author_index=core_index,
                        confidence=1.0,
                        strategy="exact_match",
                    )
                )
                matched_extracted.add(extracted_index)
                matched_core.add(core_index)
                break

        return matches


class FuzzyMatchStrategy:
    """Greedy 1:1 fuzzy matching using token_sort_ratio."""

    def __init__(self, threshold: float = 0.85) -> None:
        self._threshold = threshold

    def match(
        self,
        normalized_extracted: list[str],
        normalized_core: list[str],
        *,
        excluded_extracted: set[int],
        excluded_core: set[int],
    ) -> list[MatchResult]:
        candidate_pairs: list[tuple[float, int, int]] = []

        for extracted_index, extracted_name in enumerate(normalized_extracted):
            if extracted_index in excluded_extracted:
                continue

            for core_index, core_name in enumerate(normalized_core):
                if core_index in excluded_core:
                    continue

                score = float(fuzz.token_sort_ratio(extracted_name, core_name))
                if score >= self._threshold * 100:
                    candidate_pairs.append((score, extracted_index, core_index))

        candidate_pairs.sort(key=lambda item: (-item[0], item[1], item[2]))

        matched_extracted = set(excluded_extracted)
        matched_core = set(excluded_core)
        matches: list[MatchResult] = []

        for score, extracted_index, core_index in candidate_pairs:
            if extracted_index in matched_extracted or core_index in matched_core:
                continue

            matches.append(
                MatchResult(
                    extracted_author_index=extracted_index,
                    core_author_index=core_index,
                    confidence=score / 100.0,
                    strategy="fuzzy_match",
                )
            )
            matched_extracted.add(extracted_index)
            matched_core.add(core_index)

        return matches


class PositionalHeuristicStrategy:
    """Match unmatched authors positionally when guards allow it."""

    def __init__(self, confidence: float = 0.6, min_similarity: float = 0.5) -> None:
        self._confidence = confidence
        self._min_similarity = min_similarity

    def match(
        self,
        normalized_extracted: list[str],
        normalized_core: list[str],
        *,
        excluded_extracted: set[int],
        excluded_core: set[int],
    ) -> list[MatchResult]:
        unmatched_extracted = [
            index
            for index in range(len(normalized_extracted))
            if index not in excluded_extracted
        ]
        unmatched_core = [
            index for index in range(len(normalized_core)) if index not in excluded_core
        ]

        if len(unmatched_extracted) != len(unmatched_core):
            return []

        matches: list[MatchResult] = []
        for extracted_index, core_index in zip(unmatched_extracted, unmatched_core):
            score = float(
                fuzz.token_sort_ratio(
                    normalized_extracted[extracted_index],
                    normalized_core[core_index],
                )
            )
            if score < self._min_similarity * 100:
                return []

            matches.append(
                MatchResult(
                    extracted_author_index=extracted_index,
                    core_author_index=core_index,
                    confidence=self._confidence,
                    strategy="positional_heuristic",
                )
            )

        return matches
