"""ArXiv candidate matcher for stage2 enrichment."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional

from skg_pipeline.modules.shared.matching_utils import (
    author_lastnames,
    author_overlap_score,
    lastname,
    title_similarity,
)


class ArXivMatcher:
    """Score and select the best ArXiv candidate for a projected source record."""

    # ------------------------------------------------------------------ #
    # Backward-compat wrappers — delegate to shared matching_utils
    # Kept so existing callers (tests, legacy code) don't break.
    # New code should import matching_utils functions directly.
    # ------------------------------------------------------------------ #

    @staticmethod
    def _lastname(author: Any) -> str:
        """Extract last name (delegates to shared matching_utils)."""
        return lastname(author)

    @staticmethod
    def _author_similarity(source_authors: Any, candidate_authors: Any) -> float:
        """Compute author overlap score (delegates to shared matching_utils)."""
        return author_overlap_score(source_authors, candidate_authors)

    # ------------------------------------------------------------------ #

    def __init__(
        self,
        client: Any,
        *,
        title_weight: float = 0.7,
        author_weight: float = 0.3,
        title_min_threshold: float = 0.6,
        author_min_threshold: float = 0.5,
        final_score_threshold: float = 0.6,
        early_stop_threshold: float = 0.85,
        ambiguous_margin: float = 0.03,
    ) -> None:
        self._client = client
        self._title_weight = title_weight
        self._author_weight = author_weight
        self._title_min_threshold = title_min_threshold
        self._author_min_threshold = author_min_threshold
        self._final_score_threshold = final_score_threshold
        self._early_stop_threshold = early_stop_threshold
        self._ambiguous_margin = ambiguous_margin

    def _resolve_config(self, config: Optional[Mapping[str, float]]) -> Dict[str, float]:
        cfg = config or {}
        return {
            "title_weight": float(cfg.get("title_weight", self._title_weight)),
            "author_weight": float(cfg.get("author_weight", self._author_weight)),
            "title_min_threshold": float(cfg.get("title_min_threshold", self._title_min_threshold)),
            "author_min_threshold": float(cfg.get("author_min_threshold", self._author_min_threshold)),
            "final_score_threshold": float(cfg.get("final_score_threshold", self._final_score_threshold)),
            "early_stop_threshold": float(cfg.get("early_stop_threshold", self._early_stop_threshold)),
            "ambiguous_margin": float(cfg.get("ambiguous_margin", self._ambiguous_margin)),
        }

    @staticmethod
    def _source_fields(source_record: Mapping[str, Any]) -> tuple[str, List[Any]]:
        source_title = source_record.get("core_title") or source_record.get("title") or ""
        source_authors = source_record.get("core_authors")
        if source_authors is None:
            source_authors = source_record.get("authors")
        if not isinstance(source_authors, list):
            source_authors = []
        return str(source_title), source_authors

    def _score_candidate(
        self,
        source_title: str,
        source_authors: List[Any],
        candidate: Mapping[str, Any],
        cfg: Mapping[str, float],
    ) -> Dict[str, float]:
        candidate_title = str(candidate.get("title") or "")
        candidate_authors = candidate.get("authors") if isinstance(candidate.get("authors"), list) else []

        title_score = title_similarity(source_title, candidate_title)
        author_score = author_overlap_score(source_authors, candidate_authors)
        final_score = (title_score * cfg["title_weight"]) + (author_score * cfg["author_weight"])

        return {
            "title_similarity": title_score,
            "author_similarity": author_score,
            "final_score": final_score,
        }

    def _is_viable(
        self,
        scores: Mapping[str, float],
        cfg: Mapping[str, float],
        has_source_authors: bool,
    ) -> bool:
        if scores["title_similarity"] < cfg["title_min_threshold"]:
            return False
        if has_source_authors and scores["author_similarity"] < cfg["author_min_threshold"]:
            return False
        return scores["final_score"] >= cfg["final_score_threshold"]

    def match(
        self,
        source_record: Mapping[str, Any],
        config: Optional[Mapping[str, float]] = None,
    ) -> Dict[str, Any]:
        """Match one source paper record with ArXiv candidates."""
        try:
            source_title, source_authors = self._source_fields(source_record)
            cfg = self._resolve_config(config)
            has_source_authors = bool(author_lastnames(source_authors))

            scored: List[tuple[Mapping[str, Any], Dict[str, float], bool, int]] = []
            candidates_seen = 0

            candidates: Iterable[Dict[str, Any]] = self._client.search_strategies(
                title=source_title,
                authors=source_authors,
            )

            for candidate in candidates:
                candidates_seen += 1
                scores = self._score_candidate(source_title, source_authors, candidate, cfg)
                is_viable = self._is_viable(scores, cfg, has_source_authors)
                scored.append((candidate, scores, is_viable, candidates_seen))

                if scores["final_score"] >= cfg["early_stop_threshold"]:
                    break

            if candidates_seen == 0:
                return {
                    "match_status": "NOT_FOUND",
                    "candidate": None,
                    "scores": None,
                    "strategy_used": None,
                }

            viable = [entry for entry in scored if entry[2]]
            if not viable:
                return {
                    "match_status": "NOT_FOUND",
                    "candidate": None,
                    "scores": None,
                    "strategy_used": None,
                }

            viable.sort(key=lambda entry: (entry[1]["final_score"], entry[3]), reverse=True)
            top_candidate, top_scores, _, _ = viable[0]

            if len(viable) >= 2:
                second_scores = viable[1][1]
                score_diff = top_scores["final_score"] - second_scores["final_score"]
                if score_diff <= cfg["ambiguous_margin"]:
                    return {
                        "match_status": "AMBIGUOUS",
                        "candidate": top_candidate,
                        "scores": top_scores,
                        "strategy_used": top_candidate.get("search_strategy"),
                    }

            return {
                "match_status": "MATCHED",
                "candidate": top_candidate,
                "scores": top_scores,
                "strategy_used": top_candidate.get("search_strategy"),
            }
        except Exception as exc:
            return {
                "match_status": "ERROR",
                "candidate": None,
                "scores": {"error": str(exc), "_exception": exc},
                "strategy_used": None,
            }
