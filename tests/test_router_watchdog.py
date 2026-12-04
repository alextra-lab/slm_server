"""Tests for watchdog detection inside the router (FRE-241).

These cover the seam the design depends on: the router deciding, from real
traffic, whether a backend is serving — and publishing a restart request when
it decides not.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient

from slm_server import router as router_module  # type: ignore[import-untyped]
from slm_server import watchdog as wd  # type: ignore[import-untyped]
from slm_server.config import ModelConfig, ModelDefinition  # type: ignore[import-untyped]

app = router_module.app


def _model_def() -> ModelDefinition:
    return ModelDefinition(
        id="unsloth/qwen3.6-35-A3B",
        backend="llamacpp",
        port=8502,
        context_length=32768,
        quantization="Q6_K_XL",
        max_concurrency=1,
        default_timeout=120,
        model_type="multimodal",
        model_path="hf/stub",
    )


@pytest.fixture
def watchdog_settings(tmp_path: Path) -> wd.WatchdogSettings:
    # A long sweep interval: these tests drive detection directly rather than
    # waiting on the background sweeper, which must not spin during the test.
    return wd.WatchdogSettings(
        failure_threshold=2,
        stall_seconds=300.0,
        sweep_interval_seconds=3600.0,
        request_dir=tmp_path / "requests",
        log_path=tmp_path / "watchdog.jsonl",
    )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, watchdog_settings: wd.WatchdogSettings):
    cfg = ModelConfig(models={"reasoning": _model_def()})
    monkeypatch.setattr(
        router_module, "load_model_config", lambda config_path=None, validate=True: cfg
    )
    monkeypatch.setattr(router_module, "load_watchdog_settings", lambda: watchdog_settings)
    with TestClient(app) as test_client:
        yield test_client


def _chat(client: TestClient) -> httpx.Response:
    return client.post(
        "/v1/chat/completions",
        json={"model": "unsloth/qwen3.6-35-A3B", "messages": [{"role": "user", "content": "hi"}]},
    )


def test_unreachable_backend_trips_a_restart_after_the_threshold(
    client: TestClient, watchdog_settings: wd.WatchdogSettings
) -> None:
    async def refuse(url: str, **_kwargs: object) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    app.state.http_client.post = refuse  # type: ignore[method-assign]

    assert _chat(client).status_code == 503
    assert wd.read_restart_requests(watchdog_settings.request_dir) == []

    assert _chat(client).status_code == 503
    pending = wd.read_restart_requests(watchdog_settings.request_dir)
    assert len(pending) == 1
    assert pending[0].port == 8502
    assert pending[0].reason == "unreachable"


def test_timeouts_trip_a_restart(
    client: TestClient, watchdog_settings: wd.WatchdogSettings
) -> None:
    async def time_out(url: str, **_kwargs: object) -> httpx.Response:
        raise httpx.ReadTimeout("too slow")

    app.state.http_client.post = time_out  # type: ignore[method-assign]

    assert _chat(client).status_code == 504
    assert _chat(client).status_code == 504

    pending = wd.read_restart_requests(watchdog_settings.request_dir)
    assert len(pending) == 1
    assert pending[0].reason == "timeout"


def test_a_served_request_between_failures_prevents_a_restart(
    client: TestClient, watchdog_settings: wd.WatchdogSettings
) -> None:
    """One transient error either side of a good turn is not a wedge."""
    outcomes = iter(["fail", "ok", "fail"])

    async def flaky(url: str, **_kwargs: object) -> httpx.Response:
        if next(outcomes) == "fail":
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, json={"id": "ok", "choices": []})

    app.state.http_client.post = flaky  # type: ignore[method-assign]

    _chat(client)
    _chat(client)
    _chat(client)

    assert wd.read_restart_requests(watchdog_settings.request_dir) == []


def test_client_errors_are_never_blamed_on_the_backend(
    client: TestClient, watchdog_settings: wd.WatchdogSettings
) -> None:
    """A 400 says the caller sent nonsense, not that the model is unhealthy."""

    async def bad_request(url: str, **_kwargs: object) -> httpx.Response:
        return httpx.Response(400, json={"error": "bad request"})

    app.state.http_client.post = bad_request  # type: ignore[method-assign]

    for _ in range(5):
        assert _chat(client).status_code == 400

    assert wd.read_restart_requests(watchdog_settings.request_dir) == []


def test_a_backend_degrading_into_429s_trips_a_restart(
    client: TestClient, watchdog_settings: wd.WatchdogSettings
) -> None:
    """429 describes the backend's condition, not the caller's request.

    Under the previous `status < 500` split this was scored as health, which
    also reset the failure streak — so this backend could have answered 429
    indefinitely and never tripped.
    """

    async def saturated(url: str, **_kwargs: object) -> httpx.Response:
        return httpx.Response(429, json={"error": "too many requests"})

    app.state.http_client.post = saturated  # type: ignore[method-assign]

    _chat(client)
    _chat(client)

    pending = wd.read_restart_requests(watchdog_settings.request_dir)
    assert len(pending) == 1
    assert pending[0].reason == "saturated"


def test_a_malformed_request_never_blames_the_backend(
    client: TestClient, watchdog_settings: wd.WatchdogSettings
) -> None:
    """422 is the caller's fault and must stay health, even in a long run."""

    async def unprocessable(url: str, **_kwargs: object) -> httpx.Response:
        return httpx.Response(422, json={"error": "unprocessable"})

    app.state.http_client.post = unprocessable  # type: ignore[method-assign]

    for _ in range(6):
        _chat(client)

    assert wd.read_restart_requests(watchdog_settings.request_dir) == []


def test_backend_5xx_counts_as_a_failure(
    client: TestClient, watchdog_settings: wd.WatchdogSettings
) -> None:
    async def broken(url: str, **_kwargs: object) -> httpx.Response:
        return httpx.Response(500, json={"error": "internal"})

    app.state.http_client.post = broken  # type: ignore[method-assign]

    _chat(client)
    _chat(client)

    pending = wd.read_restart_requests(watchdog_settings.request_dir)
    assert len(pending) == 1
    assert pending[0].reason == "server_error"


def test_requests_that_never_reached_a_backend_are_not_counted(
    client: TestClient, watchdog_settings: wd.WatchdogSettings
) -> None:
    """An unknown model never resolves a port, so no backend can be blamed."""
    for _ in range(5):
        client.post("/v1/chat/completions", json={"model": "nope", "messages": []})

    assert wd.read_restart_requests(watchdog_settings.request_dir) == []


def test_an_unclassified_status_is_recorded_rather_than_vanishing(
    client: TestClient, watchdog_settings: wd.WatchdogSettings
) -> None:
    """Only `failure` used to leave a trace, which made the log directional.

    It could expose a restart that should not have happened but never a failure
    that should have been counted and was not — absence of evidence reading as
    evidence of absence. That is how the 429 mis-classification survived.
    """

    async def teapot(url: str, **_kwargs: object) -> httpx.Response:
        return httpx.Response(418, json={"error": "unexpected"})

    app.state.http_client.post = teapot  # type: ignore[method-assign]
    _chat(client)

    events = [
        json.loads(line)
        for line in watchdog_settings.log_path.read_text().splitlines()
        if line.strip()
    ]
    unclassified = [e for e in events if e["event"] == "unclassified_status"]
    assert len(unclassified) == 1
    assert unclassified[0]["status"] == 418
    assert unclassified[0]["port"] == 8502
    # and it must still neither trip nor reset
    assert wd.read_restart_requests(watchdog_settings.request_dir) == []


def test_a_stream_that_breaks_after_its_first_byte_is_counted_as_a_failure(
    client: TestClient, watchdog_settings: wd.WatchdogSettings
) -> None:
    """A backend that emits one chunk then dies was previously scored a success.

    The middleware records the 200 that opened the stream before the body is
    consumed, and the first byte disables stall detection for that request, so
    nothing else would ever notice.
    """
    watchdog = app.state.watchdog
    handle = router_module._InFlightHandle(watchdog, 8502, watchdog.tracker.begin_request(8502))

    handle.failed("stream aborted after 12 bytes: peer closed")
    handle.failed("stream aborted after 4 bytes: peer closed")

    pending = wd.read_restart_requests(watchdog_settings.request_dir)
    assert len(pending) == 1
    assert pending[0].reason == "server_error"


def test_non_streaming_requests_are_not_stall_tracked(client: TestClient) -> None:
    """A buffered generation has no first byte until it finishes — observed
    total_ms reaches 890.9s — so stall tracking there would restart a healthy
    backend mid-turn."""
    tracked: list[int] = []

    async def slow_but_fine(url: str, **_kwargs: object) -> httpx.Response:
        tracked.append(len(app.state.watchdog.tracker._in_flight))
        return httpx.Response(200, json={"id": "ok", "choices": []})

    app.state.http_client.post = slow_but_fine  # type: ignore[method-assign]

    assert _chat(client).status_code == 200
    assert tracked == [0], "the non-streaming path must not register an in-flight request"


@pytest.mark.parametrize(
    "message",
    [
        "Failed to parse tool call arguments as JSON: [json.exception.parse_error.101] "
        "parse error at line 1, column 12225",
        "Context size has been exceeded.",
        # 2026-10-12: a tool without "type" restarted production 16 times.
        'Failed to parse tools: Missing tool type: {"function":{"name":"t1"}}; tools = []',
    ],
)
def test_a_request_level_500_never_trips_a_restart(
    client: TestClient, watchdog_settings: wd.WatchdogSettings, message: str
) -> None:
    """A 500 that describes the request must not restart a healthy backend.

    2026-09-13: a conversation re-sent with a tool call truncated at max_tokens got
    HTTP 500 on every retry, and the watchdog restarted the backend three times
    overnight, killing every other in-flight stream each time.
    """

    async def reject(url: str, **_kwargs: object) -> httpx.Response:
        return httpx.Response(
            500, json={"error": {"code": 500, "message": message, "type": "server_error"}}
        )

    app.state.http_client.post = reject  # type: ignore[method-assign]
    for _ in range(4):
        assert _chat(client).status_code == 400

    assert wd.read_restart_requests(watchdog_settings.request_dir) == []
    events = [
        json.loads(line)
        for line in watchdog_settings.log_path.read_text().splitlines()
        if line.strip()
    ]
    assert [e["event"] for e in events].count("request_error") == 4
    assert [e for e in events if e["event"] == "backend_failure"] == []


def _stream_chat(client: TestClient) -> httpx.Response:
    return client.post(
        "/v1/chat/completions",
        json={
            "model": "unsloth/qwen3.6-35-A3B",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )


@pytest.mark.parametrize(
    "message",
    [
        "Failed to parse tool call arguments as JSON: parse error at line 1",
        'Failed to parse tools: Missing tool type: {"function":{"name":"t1"}}; tools = []',
    ],
)
def test_a_request_level_500_on_the_streaming_path_never_trips_a_restart(
    client: TestClient, watchdog_settings: wd.WatchdogSettings, message: str
) -> None:
    """stream=True requests take _stream_backend_response, a separate error path."""
    body = {"error": {"code": 500, "message": message, "type": "server_error"}}

    async def reject(_request: object, **_kwargs: object) -> httpx.Response:
        return httpx.Response(500, json=body)

    app.state.http_client.send = reject  # type: ignore[method-assign]
    for _ in range(3):
        assert _stream_chat(client).status_code == 400

    assert wd.read_restart_requests(watchdog_settings.request_dir) == []


def test_a_request_level_500_reaches_the_caller_as_a_400(
    client: TestClient, watchdog_settings: wd.WatchdogSettings
) -> None:
    """Issue #15: the caller must see its own fault as a 4xx, not a retryable 500.

    llama-server answers a history whose tool-call arguments are not valid JSON with
    HTTP 500. Clients retry 5xx, so each malformed request was sent four times. The
    watchdog log keeps the status the backend actually returned.
    """
    message = (
        "Failed to parse tool call arguments as JSON: [json.exception.parse_error.101] "
        "parse error at line 1, column 12225"
    )

    async def reject(url: str, **_kwargs: object) -> httpx.Response:
        return httpx.Response(
            500, json={"error": {"code": 500, "message": message, "type": "server_error"}}
        )

    app.state.http_client.post = reject  # type: ignore[method-assign]
    response = _chat(client)

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["message"] == message
    events = [
        json.loads(line)
        for line in watchdog_settings.log_path.read_text().splitlines()
        if line.strip()
    ]
    assert [e["status"] for e in events if e["event"] == "request_error"] == [500]


def test_a_generic_500_still_reaches_the_caller_as_a_500(client: TestClient) -> None:
    async def fail(url: str, **_kwargs: object) -> httpx.Response:
        return httpx.Response(500, json={"error": {"code": 500, "message": "decode failed"}})

    app.state.http_client.post = fail  # type: ignore[method-assign]
    assert _chat(client).status_code == 500


def test_a_generic_500_on_the_streaming_path_still_trips_a_restart(
    client: TestClient, watchdog_settings: wd.WatchdogSettings
) -> None:
    async def fail(_request: object, **_kwargs: object) -> httpx.Response:
        return httpx.Response(500, json={"error": {"code": 500, "message": "decode failed"}})

    app.state.http_client.send = fail  # type: ignore[method-assign]
    for _ in range(3):
        assert _stream_chat(client).status_code == 500

    assert len(wd.read_restart_requests(watchdog_settings.request_dir)) == 1


def _disabled_model_def() -> ModelDefinition:
    return ModelDefinition(
        id="mtplx-idle",
        backend="llamacpp",
        port=8600,
        context_length=32768,
        quantization="4bit",
        max_concurrency=1,
        default_timeout=120,
        model_path="hf/stub",
        enabled=False,
    )


@pytest.mark.parametrize(("model_id", "status"), [("mtplx-idle", 404), ("no-such-model", 404)])
def test_router_raised_lookup_errors_are_not_scored(
    monkeypatch: pytest.MonkeyPatch,
    watchdog_settings: wd.WatchdogSettings,
    model_id: str,
    status: int,
) -> None:
    """A request for the engine that is not loaded is normal during swaps.

    It must return a 4xx (clients do not retry it) and never reach the watchdog, which
    only scores responses after an endpoint sets request.state.backend_port.
    """
    cfg = ModelConfig(models={"reasoning": _model_def(), "idle": _disabled_model_def()})
    monkeypatch.setattr(
        router_module, "load_model_config", lambda config_path=None, validate=True: cfg
    )
    monkeypatch.setattr(router_module, "load_watchdog_settings", lambda: watchdog_settings)
    with TestClient(app) as test_client:
        recorded: list[str] = []
        watchdog = app.state.watchdog
        for name in (
            "record_success",
            "record_failure",
            "record_unclassified",
            "record_request_error",
        ):
            monkeypatch.setattr(watchdog, name, lambda *a, _n=name, **k: recorded.append(_n))
        response = test_client.post(
            "/v1/chat/completions",
            json={"model": model_id, "messages": [{"role": "user", "content": "hi"}]},
        )
    assert response.status_code == status
    assert recorded == []
