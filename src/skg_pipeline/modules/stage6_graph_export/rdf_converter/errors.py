"""Error hierarchy for the rdf_converter module.

All per-paper errors are TERMINAL (no TRANSIENT) because the module has
no network calls and no retryable external dependencies.
"""

from __future__ import annotations


class RdfConvertError(Exception):
    """Base exception for all rdf_converter errors."""
    pass


class RdfConvertDataCorruptError(RdfConvertError):
    """Paper data has unexpected structure (KeyError, TypeError, AttributeError).

    Error code: ``RCONV_DATA_CORRUPT``
    """
    pass


class RdfConvertOomError(RdfConvertError):
    """Process ran out of memory during mapping.

    Error code: ``RCONV_OOM``
    """
    pass


class RdfConvertInternalError(RdfConvertError):
    """Unanticipated code path or unexpected exception.

    Error code: ``RCONV_INTERNAL``
    """
    pass


class RdfConvertDiskIOError(RdfConvertError):
    """Disk I/O failure during serialization.

    Error code: ``RCONV_DISK_IO``
    """
    pass
