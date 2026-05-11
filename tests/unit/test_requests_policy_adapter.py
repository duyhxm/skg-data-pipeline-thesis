# ruff: noqa: S101

from __future__ import annotations

from unittest.mock import Mock

import pytest
import requests
from requests.adapters import HTTPAdapter

from skg_pipeline.config.models import APIResolvedPolicyConfig
from skg_pipeline.infrastructure.connectors.requests_policy_adapter import (
    build_requests_policy_adapter,
    build_requests_policy_adapter_for_runtime,
)


def _build_resolved_policy(
    *,
    transport: str = "requests",
    max_retries: int = 2,
    connect_seconds: float = 2.0,
    read_seconds: float = 12.0,
    mode: str = "none",
    delay_seconds: float = 0.0,
) -> APIResolvedPolicyConfig:
    return APIResolvedPolicyConfig.model_validate(
        {
            "enabled": True,
            "transport": transport,
            "timeouts": {
                "connect_seconds": connect_seconds,
                "read_seconds": read_seconds,
                "total_seconds": 20.0,
            },
            "retry": {
                "max_retries": max_retries,
                "initial_delay_seconds": 0.25,
                "backoff_factor": 1.5,
                "max_delay_seconds": 6.0,
                "retry_on_status_codes": [429, 503],
            },
            "rate_limit": {
                "mode": mode,
                "requests_per_minute": 60,
                "delay_seconds": delay_seconds,
                "burst": 5,
            },
            "concurrency": {"max_inflight": 2},
        }
    )


def test_build_requests_policy_adapter_maps_timeout_and_retry_policy() -> None:
    policy = _build_resolved_policy(
        max_retries=4, connect_seconds=3.5, read_seconds=18.0
    )

    adapter = build_requests_policy_adapter(policy=policy)

    assert adapter.timeout[0] == pytest.approx(3.5)
    assert adapter.timeout[1] == pytest.approx(18.0)

    https_adapter = adapter.session.get_adapter("https://example.org")
    assert isinstance(https_adapter, HTTPAdapter)

    retry_policy = https_adapter.max_retries
    assert retry_policy.total == 4
    assert retry_policy.connect == 4
    assert retry_policy.read == 4
    assert set(retry_policy.status_forcelist) == {429, 503}
    assert retry_policy.backoff_factor == pytest.approx(1.5)
    assert retry_policy.backoff_max == pytest.approx(6.0)


def test_build_requests_policy_adapter_applies_fixed_delay_rate_limit() -> None:
    policy = _build_resolved_policy(mode="fixed_delay", delay_seconds=1.75)
    sleep_spy = Mock()
    before_hook = Mock()

    adapter = build_requests_policy_adapter(
        policy=policy,
        sleep_func=sleep_spy,
        before_request_hook=before_hook,
    )

    adapter.before_request()

    before_hook.assert_called_once_with(policy)
    sleep_spy.assert_called_once_with(1.75)


def test_build_requests_policy_adapter_exposes_token_bucket_hook_points() -> None:
    policy = _build_resolved_policy(mode="token_bucket", delay_seconds=2.0)
    sleep_spy = Mock()
    before_hook = Mock()
    after_hook = Mock()

    adapter = build_requests_policy_adapter(
        policy=policy,
        sleep_func=sleep_spy,
        before_request_hook=before_hook,
        after_response_hook=after_hook,
    )

    adapter.before_request()
    sleep_spy.assert_not_called()
    before_hook.assert_called_once_with(policy)

    response = requests.Response()
    response.status_code = 200
    adapter.after_response(response)

    after_hook.assert_called_once_with(policy, response)


def test_build_requests_policy_adapter_for_runtime_resolves_policy() -> None:
    runtime_config = Mock()
    policy = _build_resolved_policy()
    runtime_config.resolve_api_policy.return_value = policy

    adapter = build_requests_policy_adapter_for_runtime(
        runtime_config=runtime_config,
        service_name="graphdb",
        operation_name="upload_trig",
    )

    runtime_config.resolve_api_policy.assert_called_once_with(
        service_name="graphdb",
        operation_name="upload_trig",
    )
    assert adapter.policy == policy


def test_build_requests_policy_adapter_coerces_mapping_payload() -> None:
    policy = _build_resolved_policy(connect_seconds=4.0, read_seconds=22.0)

    adapter = build_requests_policy_adapter(policy=policy.model_dump())

    assert adapter.timeout == pytest.approx((4.0, 22.0))
    assert adapter.policy.retry.max_retries == 2


def test_requests_policy_adapter_request_timeout_fallback_is_deterministic() -> None:
    policy = _build_resolved_policy(connect_seconds=2.25, read_seconds=9.5)
    captured_calls: list[dict[str, object]] = []

    class _FakeSession:
        def request(self, method: str, url: str, **kwargs: object) -> requests.Response:
            captured_calls.append(
                {
                    "method": method,
                    "url": url,
                    "timeout": kwargs.get("timeout"),
                }
            )
            response = requests.Response()
            response.status_code = 200
            return response

        def mount(self, prefix: str, adapter: HTTPAdapter) -> None:
            del prefix, adapter

    adapter = build_requests_policy_adapter(policy=policy, session=_FakeSession())

    adapter.request("GET", "https://example.org/no-timeout")
    adapter.request("GET", "https://example.org/explicit-timeout", timeout=1.0)

    assert captured_calls[0]["timeout"] == pytest.approx((2.25, 9.5))
    assert captured_calls[1]["timeout"] == pytest.approx(1.0)
