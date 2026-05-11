import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .base_repository import BaseMongoRepository


class PaperRepository(BaseMongoRepository[dict[str, Any]]):
    _DEBUG_LOG_PATH = Path(
        "/home/duyhxm/01-projects/graduation-thesis/skg-data-pipeline/.cursor/debug-60e711.log"
    )

    @classmethod
    def _write_debug_log(
        cls,
        *,
        run_id: str,
        hypothesis_id: str,
        location: str,
        message: str,
        data: dict[str, Any],
    ) -> None:
        payload = {
            "sessionId": "60e711",
            "runId": run_id,
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data,
            "timestamp": __import__("time").time_ns() // 1_000_000,
        }
        try:
            cls._DEBUG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with cls._DEBUG_LOG_PATH.open("a", encoding="utf-8") as log_file:
                log_file.write(json.dumps(payload, ensure_ascii=True) + "\n")
        except Exception:
            return

    def count_documents(self, query_filter: dict[str, Any] | None = None) -> int:
        """Count paper documents with optional MongoDB filter."""
        return int(self.collection.count_documents(query_filter or {}))

    @classmethod
    def _build_set_payload(
        cls,
        blocks: dict[str, BaseModel | Mapping[str, Any] | Any],
    ) -> dict[str, Any]:
        set_payload: dict[str, Any] = {}
        for block_name, block_model in blocks.items():
            if isinstance(block_model, (BaseModel, Mapping)):
                dump = cls._flatten_block_payload(block_model)
                for k, v in dump.items():
                    set_payload[f"{block_name}.{k}"] = v
            else:
                # Support top-level scalar ownership entries (e.g., dedup_key).
                set_payload[block_name] = block_model
        return set_payload

    @staticmethod
    def _flatten_block_payload(block_payload: Any) -> dict[str, Any]:
        """Normalize block payloads from Pydantic models or plain mappings."""
        if isinstance(block_payload, BaseModel):
            return block_payload.model_dump(exclude_unset=True)
        if isinstance(block_payload, Mapping):
            return dict(block_payload)
        raise TypeError(
            "Block payload must be a Pydantic BaseModel or mapping-compatible dict."
        )

    def setup_indexes(self) -> None:
        self.collection.create_index("paper_id", unique=True)

    def get_paper(self, paper_id: str) -> dict[str, Any] | None:
        """Fetch a complete paper document by ID.

        Returns the raw MongoDB document as a dict. For application code that needs
        structured access, use get_projection() instead.

        Args:
            paper_id: The unique paper identifier

        Returns:
            Raw document dict, or None if not found

        """
        return self.find_by_id(paper_id, "paper_id")

    def get_projection(
        self, paper_id: str, fields: list[str],
    ) -> dict[str, Any] | None:
        return self.collection.find_one({"paper_id": paper_id}, projection=fields)

    def find_projections(
        self, query_filter: dict[str, Any], fields: list[str], batch_size: int = 100,
    ) -> Iterator[dict[str, Any]]:
        # region agent log
        self._write_debug_log(
            run_id="pre-execute",
            hypothesis_id="H4",
            location="paper_repository.py:find_projections",
            message="building mongo cursor for projections",
            data={
                "batch_size": int(batch_size),
                "fields_count": len(fields),
                "query_keys": sorted(query_filter.keys()),
            },
        )
        # endregion
        return self.find_many_cursor(query_filter, projection=fields).batch_size(
            batch_size,
        )

    def find_projection_page(
        self,
        query_filter: dict[str, Any],
        fields: list[str],
        page_size: int,
        last_seen_id: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch a short-lived, deterministically sorted projection page."""
        effective_filter = dict(query_filter)
        if last_seen_id is not None:
            effective_filter["_id"] = {"$gt": last_seen_id}
        return list(
            self.collection.find(effective_filter, projection=fields)
            .sort("_id", 1)
            .limit(max(1, int(page_size))),
        )

    def patch_blocks(
        self,
        paper_id: str,
        blocks: dict[str, BaseModel | Mapping[str, Any] | Any],
        upsert_core: bool = False,
    ) -> None:
        set_payload = self._build_set_payload(blocks)

        self.update_with_set({"paper_id": paper_id}, set_payload, upsert=upsert_core)

    def bulk_patch_blocks(
        self, patches: list[dict[str, Any]], upsert_core: bool = False,
    ) -> None:
        operations = []
        # Need to import UpdateOne from pymongo
        from pymongo import UpdateOne

        for patch in patches:
            paper_id = patch["paper_id"]
            blocks = patch["blocks"]
            set_payload = self._build_set_payload(blocks)
            operations.append(
                UpdateOne(
                    {"paper_id": paper_id}, {"$set": set_payload}, upsert=upsert_core,
                ),
            )
        self.bulk_write(operations, ordered=False)

    def set_job_blocks(self, job_id: str, payload: dict[str, Any]) -> int:
        """Set fields on all papers with the given job_id.

        Uses ``$set`` with ``update_many``, matching papers by ``audit.job_id``.
        Follows the same bulk-operational pattern as ``remove_blocks``.

        Args:
            job_id: The job ID to match papers against (via ``audit.job_id``).
            payload: Flat dict of fields to set on matching papers.

        Returns:
            int: Number of documents modified.
        """
        query = {"audit.job_id": job_id}
        res = self.collection.update_many(query, {"$set": payload})
        return res.modified_count

    def remove_blocks(
        self, job_id: str, block_names: list[str], stage_name: str,
    ) -> int:
        del stage_name
        query = {"audit.job_id": job_id}
        unset_payload = dict.fromkeys(block_names, "")
        res = self.collection.update_many(query, {"$unset": unset_payload})
        return res.modified_count

    def remove_blocks_atomic(
        self, job_id: str, block_names: list[str], stage_name: str,
    ) -> int:
        """Atomically remove blocks using MongoDB transaction.

        Wraps the ``$unset`` in a MongoDB transaction so that either ALL blocks
        are removed or NONE are removed. Falls back to a non-transactional
        ``update_many`` when the MongoDB deployment does not support transactions
        (standalone mode).

        PESSM-03 §5.1 (I14): Rollback must be atomic or compensating.

        Args:
            job_id: The job ID to match papers against (via ``audit.job_id``).
            block_names: List of dot-path block field names to unset.
            stage_name: Human-readable stage name used in fallback logging.

        Returns:
            int: Number of documents modified.
        """
        query = {"audit.job_id": job_id}
        unset_payload = dict.fromkeys(block_names, "")

        try:
            client = self.collection.database.client
            with client.start_session() as session:
                with session.start_transaction():
                    res = self.collection.update_many(
                        query, {"$unset": unset_payload}, session=session,
                    )
                    return res.modified_count
        except Exception:
            # Fallback to non-transactional remove_blocks
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(
                "MongoDB transactions unavailable for %s — "
                "using non-atomic rollback (standalone mode)",
                stage_name,
            )
            res = self.collection.update_many(query, {"$unset": unset_payload})
            return res.modified_count
