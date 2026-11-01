import re
import socket
import ssl
import threading
import traceback
import warnings
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

import pytest
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
)
from opentelemetry.proto.logs.v1.logs_pb2 import LogRecord
from opentelemetry.sdk.trace import TracerProvider

from coralogix_opentelemetry import logs
from coralogix_opentelemetry.logs import CxLogger

EXCEPTION_KEYS = {"exception.type", "exception.message", "exception.stacktrace"}
CONTEXT_LINES = "cx.exception.context_lines"
FRAME = re.compile(r'^\s*File "([^"]+)", line \d+, in (.+)$', re.MULTILINE)


class DeadlockError(Exception):
    pass


class UnprintableError(Exception):
    def __str__(self) -> str:
        raise RuntimeError("no str")


class Unprintable:
    def __str__(self) -> str:
        raise RuntimeError("no str")


class Receiver:
    """An OTLP http/protobuf logs receiver on a local port."""

    def __init__(self, port: int = 0) -> None:
        self.requests: List[Tuple[str, ExportLogsServiceRequest]] = []
        requests = self.requests

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                request = ExportLogsServiceRequest()
                request.ParseFromString(body)
                requests.append((self.path, request))
                self.send_response(200)
                self.send_header("Content-Type", "application/x-protobuf")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:
                return None

        self._server = HTTPServer(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1/errors"
        threading.Thread(
            target=self._server.serve_forever, args=(0.01,), daemon=True
        ).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class Exported(NamedTuple):
    path: str
    service_name: str
    scope: str
    record: LogRecord
    attributes: Dict[str, str]


def only_record(receiver: Receiver) -> Exported:
    records = [
        (path, resource_logs, scope_logs, record)
        for path, request in receiver.requests
        for resource_logs in request.resource_logs
        for scope_logs in resource_logs.scope_logs
        for record in scope_logs.log_records
    ]
    assert len(records) == 1
    ((path, resource_logs, scope_logs, record),) = records
    resource = {
        kv.key: kv.value.string_value for kv in resource_logs.resource.attributes
    }
    return Exported(
        path=path,
        service_name=resource["service.name"],
        scope=scope_logs.scope.name,
        record=record,
        attributes={kv.key: kv.value.string_value for kv in record.attributes},
    )


def record_count(receiver: Receiver) -> int:
    return sum(
        len(scope_logs.log_records)
        for _, request in receiver.requests
        for resource_logs in request.resource_logs
        for scope_logs in resource_logs.scope_logs
    )


def frames_of(stacktrace: str) -> List[Tuple[str, str]]:
    return FRAME.findall(stacktrace)


def formatted(exc: BaseException) -> str:
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


def raise_deadlock() -> None:
    raise DeadlockError("row lock conflict")


def caught(raiser: Any) -> BaseException:
    try:
        raiser()
    except BaseException as exc:
        return exc
    raise AssertionError("did not raise")


def raise_(exc: BaseException) -> None:
    raise exc


def raise_value_error() -> None:
    raise ValueError("bad order")


def raise_ssl_error() -> None:
    raise ssl.SSLError("TLS handshake failed")


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CX_LOGGER_ENDPOINT", "CX_LOGGER_CAPTURE_SOURCE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("OTEL_RESOURCE_ATTRIBUTES", raising=False)
    monkeypatch.setenv("OTEL_SERVICE_NAME", "checkout")


@pytest.fixture
def receiver() -> Iterator[Receiver]:
    server = Receiver()
    yield server
    server.close()


@pytest.fixture
def other_receiver() -> Iterator[Receiver]:
    server = Receiver()
    yield server
    server.close()


@pytest.fixture
def logger() -> Iterator[CxLogger]:
    instance = CxLogger()
    yield instance
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        instance.shutdown()


def capture(
    logger: CxLogger,
    receiver: Receiver,
    value: object,
    attributes: Optional[Dict[str, Any]] = None,
) -> Exported:
    logger.init(endpoint=receiver.url)
    logger.capture_exception(value, attributes)
    logger.flush()
    return only_record(receiver)


def test_exports_an_error_record_to_the_errors_endpoint(
    logger: CxLogger, receiver: Receiver
) -> None:
    exc = caught(raise_deadlock)
    tracer = TracerProvider().get_tracer("test")
    logger.init(endpoint=receiver.url)

    with tracer.start_as_current_span("charge") as span:
        logger.capture_exception(exc)
    logger.flush()

    exported = only_record(receiver)
    span_context = span.get_span_context()
    assert exported.path == "/v1/errors"
    assert exported.record.severity_number == 17
    assert exported.scope == "cx-logger"
    assert exported.service_name == "checkout"
    assert exported.record.trace_id == span_context.trace_id.to_bytes(16, "big")
    assert exported.record.span_id == span_context.span_id.to_bytes(8, "big")
    assert exported.record.body.string_value == "row lock conflict"
    assert exported.attributes["exception.type"] == (
        "tests.logs.test_cx_logger.DeadlockError"
    )
    assert exported.attributes["exception.message"] == "row lock conflict"
    assert exported.attributes["exception.stacktrace"] == formatted(exc)
    assert CONTEXT_LINES in exported.attributes


def test_raised_exception_keeps_its_own_traceback(
    logger: CxLogger, receiver: Receiver
) -> None:
    exc = caught(raise_deadlock)

    exported = capture(logger, receiver, exc)

    frames = frames_of(exported.attributes["exception.stacktrace"])
    assert frames[-1] == (__file__, "raise_deadlock")
    assert exc.__traceback__ is not None


@pytest.mark.parametrize(
    "raiser, exception_type, message",
    [
        (
            raise_deadlock,
            "tests.logs.test_cx_logger.DeadlockError",
            "row lock conflict",
        ),
        (raise_value_error, "ValueError", "bad order"),
        (raise_ssl_error, "ssl.SSLError", "('TLS handshake failed',)"),
    ],
)
def test_maps_exception_type_and_message(
    logger: CxLogger,
    receiver: Receiver,
    raiser: Any,
    exception_type: str,
    message: str,
) -> None:
    exc = caught(raiser)

    exported = capture(logger, receiver, exc)

    assert exported.attributes["exception.type"] == exception_type
    assert exported.attributes["exception.message"] == message
    assert exported.attributes["exception.stacktrace"] == formatted(exc)


def test_never_raised_exception_gets_the_caller_frames(
    logger: CxLogger, receiver: Receiver
) -> None:
    exc = ValueError("bad order")
    logger.init(endpoint=receiver.url)

    logger.capture_exception(exc)
    logger.flush()

    exported = only_record(receiver)
    assert exported.attributes["exception.type"] == "ValueError"
    assert exported.attributes["exception.message"] == "bad order"
    frames = frames_of(exported.attributes["exception.stacktrace"])
    assert frames[-1] == (
        __file__,
        "test_never_raised_exception_gets_the_caller_frames",
    )
    assert CONTEXT_LINES in exported.attributes
    assert exc.__traceback__ is None


@pytest.mark.parametrize(
    "value",
    ["payment declined", {"reason": "declined"}, None],
    ids=["str", "dict", "none"],
)
def test_non_exception_value_becomes_an_exception_with_caller_frames(
    logger: CxLogger, receiver: Receiver, value: object
) -> None:
    logger.init(endpoint=receiver.url)

    logger.capture_exception(value)
    logger.flush()

    exported = only_record(receiver)
    assert exported.attributes["exception.type"] == "Exception"
    assert exported.attributes["exception.message"] == str(value)
    assert exported.record.body.string_value == str(value)
    frames = frames_of(exported.attributes["exception.stacktrace"])
    assert frames[-1] == (
        __file__,
        "test_non_exception_value_becomes_an_exception_with_caller_frames",
    )
    assert set(exported.attributes) == EXCEPTION_KEYS | {CONTEXT_LINES}


def test_value_whose_str_raises_is_captured_as_an_exception(
    logger: CxLogger, receiver: Receiver
) -> None:
    value = Unprintable()

    exported = capture(logger, receiver, value)

    assert exported.attributes["exception.type"] == "Exception"
    assert exported.attributes["exception.message"] == object.__repr__(value)


def test_capture_that_fails_does_not_raise_and_warns_once(
    logger: CxLogger, receiver: Receiver
) -> None:
    logger.init(endpoint=receiver.url)

    with pytest.warns(
        UserWarning, match="cx_logger failed to capture an exception"
    ) as caught_warnings:
        logger.capture_exception(caught(lambda: raise_(UnprintableError())))
        logger.capture_exception(UnprintableError())
    logger.flush()

    assert len(caught_warnings) == 1
    assert record_count(receiver) == 0


def test_capture_failure_warns_even_after_a_before_init_warning(
    logger: CxLogger, receiver: Receiver
) -> None:
    with pytest.warns(UserWarning, match="before init"):
        logger.capture_exception(UnprintableError())
    logger.init(endpoint=receiver.url)

    with pytest.warns(UserWarning, match="failed to capture"):
        logger.capture_exception(UnprintableError())


def test_user_attributes_override_the_exception_mapping(
    logger: CxLogger, receiver: Receiver
) -> None:
    exported = capture(
        logger,
        receiver,
        caught(raise_deadlock),
        {"exception.type": "PaymentDeclined", "order.id": "o-17"},
    )

    assert exported.attributes["exception.type"] == "PaymentDeclined"
    assert exported.attributes["exception.message"] == "row lock conflict"
    assert exported.attributes["order.id"] == "o-17"


@pytest.mark.parametrize(
    "code, env, expected",
    [
        (False, "true", False),
        (True, "false", True),
        (None, "false", False),
        (None, "true", True),
        (None, None, True),
    ],
)
def test_capture_source_prefers_code_then_env_then_default(
    monkeypatch: pytest.MonkeyPatch,
    logger: CxLogger,
    receiver: Receiver,
    code: Optional[bool],
    env: Optional[str],
    expected: bool,
) -> None:
    if env is not None:
        monkeypatch.setenv("CX_LOGGER_CAPTURE_SOURCE", env)
    logger.init(endpoint=receiver.url, capture_source=code)

    logger.capture_exception(caught(raise_deadlock))
    logger.flush()

    assert (CONTEXT_LINES in only_record(receiver).attributes) is expected


def test_endpoint_in_code_beats_env(
    monkeypatch: pytest.MonkeyPatch,
    logger: CxLogger,
    receiver: Receiver,
    other_receiver: Receiver,
) -> None:
    monkeypatch.setenv("CX_LOGGER_ENDPOINT", other_receiver.url)
    logger.init(endpoint=receiver.url)

    logger.capture_exception(caught(raise_deadlock))
    logger.flush()

    assert only_record(receiver).path == "/v1/errors"
    assert record_count(other_receiver) == 0


def test_endpoint_from_env_applies_when_code_omits_it(
    monkeypatch: pytest.MonkeyPatch, logger: CxLogger, receiver: Receiver
) -> None:
    monkeypatch.setenv("CX_LOGGER_ENDPOINT", receiver.url)
    logger.init()

    logger.capture_exception(caught(raise_deadlock))
    logger.flush()

    assert only_record(receiver).path == "/v1/errors"


def localhost_accepts_connections(port: int) -> bool:
    try:
        socket.create_connection(("localhost", port), timeout=1).close()
    except OSError:
        return False
    return True


def test_endpoint_defaults_to_local_collector(logger: CxLogger) -> None:
    if localhost_accepts_connections(4320):
        pytest.skip("another process listens on localhost:4320")
    local_collector = Receiver(port=4320)
    try:
        logger.init()
        logger.capture_exception(caught(raise_deadlock))
        logger.flush()

        assert only_record(local_collector).path == "/v1/errors"
    finally:
        local_collector.close()


def test_calls_before_init_are_no_ops_that_warn_once(
    logger: CxLogger, receiver: Receiver
) -> None:
    with pytest.warns(UserWarning, match="before init") as caught_warnings:
        logger.capture_exception(caught(raise_deadlock))
        logger.flush()
        logger.shutdown()

    assert len(caught_warnings) == 1
    assert record_count(receiver) == 0


def test_second_init_warns_and_is_ignored(
    logger: CxLogger, receiver: Receiver, other_receiver: Receiver
) -> None:
    logger.init(endpoint=receiver.url)

    with pytest.warns(UserWarning, match="already initialized"):
        logger.init(endpoint=other_receiver.url, capture_source=False)
    logger.capture_exception(caught(raise_deadlock))
    logger.flush()

    assert CONTEXT_LINES in only_record(receiver).attributes
    assert record_count(other_receiver) == 0


def test_warns_when_service_name_is_unknown(
    monkeypatch: pytest.MonkeyPatch, logger: CxLogger, receiver: Receiver
) -> None:
    monkeypatch.delenv("OTEL_SERVICE_NAME")

    with pytest.warns(UserWarning, match="unknown_service"):
        logger.init(endpoint=receiver.url)


def test_init_with_a_service_name_does_not_warn(
    logger: CxLogger, receiver: Receiver
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        logger.init(endpoint=receiver.url)


def test_exports_only_the_singleton_and_its_class() -> None:
    assert logs.__all__ == ["CxLogger", "cx_logger"]
    assert isinstance(logs.cx_logger, CxLogger)
