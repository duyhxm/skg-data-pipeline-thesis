"""Tests for rdf_converter error hierarchy."""

import pytest

from skg_pipeline.modules.stage6_graph_export.rdf_converter.errors import (
    RdfConvertDataCorruptError,
    RdfConvertDiskIOError,
    RdfConvertError,
    RdfConvertInternalError,
    RdfConvertOomError,
)


class TestErrorHierarchy:
    """Verify the RdfConvertError exception hierarchy."""

    def test_data_corrupt_is_rdf_convert_error(self) -> None:
        assert issubclass(RdfConvertDataCorruptError, RdfConvertError)

    def test_oom_is_rdf_convert_error(self) -> None:
        assert issubclass(RdfConvertOomError, RdfConvertError)

    def test_internal_is_rdf_convert_error(self) -> None:
        assert issubclass(RdfConvertInternalError, RdfConvertError)

    def test_disk_io_is_rdf_convert_error(self) -> None:
        assert issubclass(RdfConvertDiskIOError, RdfConvertError)

    def test_all_subclasses_distinct(self) -> None:
        subclasses = {
            RdfConvertDataCorruptError,
            RdfConvertOomError,
            RdfConvertInternalError,
            RdfConvertDiskIOError,
        }
        assert len(subclasses) == 4

    def test_data_corrupt_preserves_message(self) -> None:
        msg = "Missing required field 'core.title'"
        try:
            raise RdfConvertDataCorruptError(msg)
        except RdfConvertError as e:
            assert str(e) == msg

    def test_disk_io_preserves_message(self) -> None:
        msg = "Disk full: cannot write .ttls"
        try:
            raise RdfConvertDiskIOError(msg)
        except RdfConvertError as e:
            assert str(e) == msg

    def test_oom_preserves_message(self) -> None:
        msg = "Memory exhausted during entity mapping"
        try:
            raise RdfConvertOomError(msg)
        except RdfConvertError as e:
            assert str(e) == msg

    def test_internal_preserves_message(self) -> None:
        msg = "Unexpected code path in version resolver"
        try:
            raise RdfConvertInternalError(msg)
        except RdfConvertError as e:
            assert str(e) == msg

    def test_catch_base_class_catches_all(self) -> None:
        """A single except RdfConvertError must catch all subclasses."""
        errors = [
            RdfConvertDataCorruptError("a"),
            RdfConvertOomError("b"),
            RdfConvertInternalError("c"),
            RdfConvertDiskIOError("d"),
        ]
        for err in errors:
            caught = False
            try:
                raise err
            except RdfConvertError:
                caught = True
            assert caught, f"Failed to catch {type(err).__name__}"

    def test_not_catching_unrelated_exceptions(self) -> None:
        """RdfConvertError must NOT catch unrelated exceptions."""
        with pytest.raises(ValueError):
            try:
                raise ValueError("unrelated")
            except RdfConvertError:
                pytest.fail("Should not have caught ValueError")  # pragma: no cover
