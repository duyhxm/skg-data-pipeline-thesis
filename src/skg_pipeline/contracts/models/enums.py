from enum import Enum


class ModuleEnum(str, Enum):
    """
    Canonical module identifiers.
    Names follow the {domain}_{operation_noun} convention — never verb-based.
    """

    # Stage 1 — Primary Collection
    OPENREVIEW_COLLECTION = "openreview_collection"
    # Stage 2 — Secondary Collection
    ARXIV_ENRICHMENT = "arxiv_enrichment"
    CSO_ENRICHMENT = "cso_enrichment"
    # Stage 3 — Quality Gate
    QUALITY_GATE = "quality_gate"
    # Stage 4 — Artifact Processing
    PDF_DOWNLOAD = "pdf_download"
    PDF_PARSING = "pdf_parsing"
    # Stage 5 — Semantics Extraction
    AFFILIATION_EXTRACTION = "affiliation_extraction"
    AFFILIATION_MATCHING = "affiliation_matching"
    CITATION_EXTRACTION = "citation_extraction"
    CITATION_MATCHING = "citation_matching"
    ONTOLOGY_EXTRACTION = "ontology_extraction"
    # Stage 6 — Graph Export
    RDF_CONVERTER = "rdf_converter"
    GRAPHDB_LOADER = "graphdb_loader"


class RunStatusEnum(str, Enum):
    """Reused for both Run-level (orchestration lifecycle) and Module-in-Run (execution outcome audit). PESSM-02 §3."""
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    INTERRUPTED = "INTERRUPTED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"  # PESSM-02: Module has no papers to process (idempotent hit or predicate miss)


class AffiliationConfidenceLevel(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class EntityType(str, Enum):
    TASK = "Task"
    LEARNING_PARADIGM = "LearningParadigm"
    DATASET = "Dataset"
    ARCHITECTURE = "Architecture"
    MODEL = "Model"
    MODEL_DESIGN_AND_TRAINING_METHOD = "ModelDesignAndTrainingMethod"
    DATA_PROCESSING_METHOD = "DataProcessingMethod"
    EVALUATION_METHOD = "EvaluationMethod"


class MethodSubtype(str, Enum):
    OPTIMIZATION = "optimization"
    LOSS_FUNCTION = "loss_function"
    ARCHITECTURAL_MECHANISM = "architectural_mechanism"
    REGULARIZATION = "regularization"
    INFERENCE_STRATEGY = "inference_strategy"
    SAMPLING = "sampling"
    OTHER = "other"


class PaperRelation(str, Enum):
    """How an extracted entity relates to the current paper.

    Semantic boundaries:
        PROPOSES:  Paper introduces this entity as its novel contribution.
        USES:      Paper actively employs this entity in its methodology,
                   experiments, or implementation pipeline.
        ADDRESSES: Paper's core research question directly targets the
                   problem defined by this entity. Reserve ONLY for the
                   paper's primary objective. Never for baselines or
                   related work.
        MENTIONS:  Paper references this entity in passing — related work,
                   comparison context, background discussion, or refuted
                   baselines. The entity is acknowledged but not actively
                   used or addressed.
        NULL:      No relationship discernible (default).
    """
    PROPOSES = "proposes"
    USES = "uses"
    ADDRESSES = "addresses"
    MENTIONS = "mentions"
    NULL = "null"


class ConfidenceLevel(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class EntryType(str, Enum):
    INPROCEEDINGS = "inproceedings"
    ARTICLE = "article"
    MISC = "misc"
    BOOK = "book"


class PaperStateEnum(str, Enum):
    METADATA_COLLECTED = "METADATA_COLLECTED"
    ENRICHED = "ENRICHED"
    QUALITY_CHECKED = "QUALITY_CHECKED"
    ARTIFACTS_READY = "ARTIFACTS_READY"
    SEMANTICS_EXTRACTED = "SEMANTICS_EXTRACTED"
    GRAPH_LOADED = "GRAPH_LOADED"


class QCIssueSeverityEnum(str, Enum):
    WARNING = "WARNING"
    ERROR = "ERROR"


class HitlDecisionEnum(str, Enum):
    """Human review decision for a quarantined paper."""
    FIXED = "FIXED"
    KEEP = "KEEP"
    DROP = "DROP"
