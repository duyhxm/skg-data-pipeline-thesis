"""pyoxigraph Store helpers: lifecycle management, triple emission, RDF 1.2 reifier annotations."""

from __future__ import annotations

import contextlib
import io
import shutil
import tempfile
from pathlib import Path
from typing import Iterator

from pyoxigraph import (
    BlankNode,
    DefaultGraph,
    NamedNode,
    Literal,
    Quad,
    Store,
    Triple,
    serialize as oxi_serialize,
    RdfFormat,
)


# RDF namespace for reifier pattern (RDF 1.2)
RDF_REIFIES = NamedNode("http://www.w3.org/1999/02/22-rdf-syntax-ns#reifies")


@contextlib.contextmanager
def open_store(
    backend: str = "disk",
    path: str | Path | None = None,
    job_id: str | None = None,
) -> Iterator[Store]:
    """Open a pyoxigraph Store with the specified backend.

    Args:
        backend: ``"disk"`` for RocksDB-backed store, ``"memory"`` for in-memory.
        path: Path for disk-backed store. If None and backend is ``"disk"``,
            uses ``data/pipeline/{job_id}/rdf_store/`` if job_id is provided,
            otherwise uses a temporary directory.
        job_id: Job identifier for default path construction.

    Yields:
        A pyoxigraph Store instance.

    Raises:
        ValueError: If backend is not ``"disk"`` or ``"memory"``.
        OSError: If the disk path is unwritable.

    On success: the store directory is cleaned up.
    On exception: the store directory is left for debugging.
    """
    if backend == "memory":
        store = Store()
        try:
            yield store
        finally:
            store = None  # Allow GC
    elif backend == "disk":
        resolved_path: Path
        if path is not None:
            resolved_path = Path(path)
        elif job_id:
            resolved_path = Path("data/pipeline") / str(job_id) / "rdf_store"
        else:
            resolved_path = Path(tempfile.mkdtemp(prefix="rdf_store_"))

        resolved_path.mkdir(parents=True, exist_ok=True)
        store = Store(str(resolved_path))
        success = False
        try:
            yield store
            success = True
        except BaseException:
            # Leave directory for debugging on failure
            raise
        finally:
            # Release RocksDB lock before directory removal or debug leave
            store = None  # Allow GC / release RocksDB lock
            if success:
                shutil.rmtree(resolved_path, ignore_errors=True)
    else:
        raise ValueError(f"Unsupported store backend: '{backend}'. Use 'disk' or 'memory'.")


def add_triple(
    store: Store,
    subject: NamedNode,
    predicate: NamedNode,
    object_: NamedNode | Literal,
) -> None:
    """Add a regular triple (quad) to the store in the default graph.

    Args:
        store: pyoxigraph Store.
        subject: Subject NamedNode.
        predicate: Predicate NamedNode.
        object_: Object NamedNode or Literal.
    """
    store.add(Quad(subject, predicate, object_, DefaultGraph()))


def add_annotation(
    store: Store,
    quoted_subject: NamedNode,
    quoted_predicate: NamedNode,
    quoted_object: NamedNode | Literal,
    annotation_predicate: NamedNode,
    annotation_object: NamedNode | Literal,
) -> None:
    """Add an RDF 1.2 reified-relation annotation to the store.

    Uses the RDF 1.2 ``rdf:reifies`` pattern (compatible with pyoxigraph >= 0.5)::

        _:reifier annotationPredicate annotationObject ;
            rdf:reifies <<( quotedSubject quotedPredicate quotedObject )>> .

    Args:
        store: pyoxigraph Store.
        quoted_subject: Subject of the inner triple.
        quoted_predicate: Predicate of the inner triple.
        quoted_object: Object of the inner triple.
        annotation_predicate: Predicate of the annotation.
        annotation_object: Object of the annotation.
    """
    reifier = BlankNode()
    inner = Triple(quoted_subject, quoted_predicate, quoted_object)
    store.add(Quad(reifier, RDF_REIFIES, inner, DefaultGraph()))
    store.add(Quad(reifier, annotation_predicate, annotation_object, DefaultGraph()))


def add_annotations(
    store: Store,
    quoted_subject: NamedNode,
    quoted_predicate: NamedNode,
    quoted_object: NamedNode | Literal,
    annotations: list[tuple[NamedNode, NamedNode | Literal]],
) -> None:
    """Add an RDF 1.2 reified-relation with multiple annotations.

    Creates a single reifier blank node and attaches multiple annotations to it::

        _:reifier rdf:reifies <<( s p o )>> ;
            pred1 obj1 ;
            pred2 obj2 .

    Args:
        store: pyoxigraph Store.
        quoted_subject: Subject of the inner triple.
        quoted_predicate: Predicate of the inner triple.
        quoted_object: Object of the inner triple.
        annotations: List of (predicate, object) annotation pairs.
    """
    reifier = BlankNode()
    inner = Triple(quoted_subject, quoted_predicate, quoted_object)
    store.add(Quad(reifier, RDF_REIFIES, inner, DefaultGraph()))
    for ap, ao in annotations:
        store.add(Quad(reifier, ap, ao, DefaultGraph()))


def count_quads(store: Store) -> int:
    """Count total quads in the store.

    Args:
        store: pyoxigraph Store.

    Returns:
        Total number of quads.
    """
    return len(list(store.quads_for_pattern(None, None, None, None)))


def count_quoted_triples(store: Store) -> int:
    """Count the number of reified (RDF 1.2) triples in the store.

    Counts quads whose object is a Triple (reified via rdf:reifies).

    Args:
        store: pyoxigraph Store.

    Returns:
        Number of reified triples.
    """
    count = 0
    for quad in store.quads_for_pattern(None, None, None, None):
        if isinstance(quad.object, Triple):
            count += 1
    return count


def count_named_nodes(store: Store) -> int:
    """Count unique named nodes (IRIs) used in any position.

    Args:
        store: pyoxigraph Store.

    Returns:
        Number of unique NamedNode IRIs.
    """
    nodes: set[str] = set()
    for quad in store.quads_for_pattern(None, None, None, None):
        if isinstance(quad.subject, NamedNode):
            nodes.add(quad.subject.value)
        if isinstance(quad.predicate, NamedNode):
            nodes.add(quad.predicate.value)
        if isinstance(quad.object, NamedNode):
            nodes.add(quad.object.value)
        # Also check inside reified triples
        if isinstance(quad.object, Triple):
            inner = quad.object
            if isinstance(inner.subject, NamedNode):
                nodes.add(inner.subject.value)
            if isinstance(inner.predicate, NamedNode):
                nodes.add(inner.predicate.value)
            if isinstance(inner.object, NamedNode):
                nodes.add(inner.object.value)
    return len(nodes)


def serialize_store(store: Store) -> bytes:
    """Serialize the store to Turtle bytes.

    pyoxigraph >= 0.5 emits RDF 1.2 syntax for reified triples
    (``<<( ... )>>``).  GraphDB 10.x requires Turtle-star syntax
    (``<< ... >>``), so we post-process the output to replace
    RDF 1.2 quoted-triple delimiters with the Turtle-star equivalents.

    The replacement patterns ``<<(`` and ``)>>`` are unambiguous in
    Turtle output — they only occur in reified-triple contexts.

    Args:
        store: pyoxigraph Store.

    Returns:
        Serialized Turtle bytes with Turtle-star syntax.
    """
    buffer = io.BytesIO()
    oxi_serialize(store, buffer, RdfFormat.TURTLE)
    data = buffer.getvalue()
    # Convert RDF 1.2 quoted-triple syntax to Turtle-star syntax
    data = data.replace(b"<<(", b"<<")
    data = data.replace(b")>>", b">>")
    return data
