import inspect
import os
import sys
import time
import traceback
import types
import warnings
from typing import Any, Callable, Dict, Mapping, Optional

from opentelemetry._logs import SeverityNumber
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.trace import get_current_span

from coralogix_opentelemetry.logs.context_lines_processor import ContextLinesProcessor

DEFAULT_ENDPOINT = "http://localhost:4320/v1/errors"
ENV_ENDPOINT = "CX_LOGGER_ENDPOINT"
ENV_CAPTURE_SOURCE = "CX_LOGGER_CAPTURE_SOURCE"
SCOPE_NAME = "cx-logger"

_Emit = Callable[[BaseException, Dict[str, Any]], None]


def resolve_endpoint(value: Optional[str] = None) -> str:
    if value is not None:
        return value
    return os.environ.get(ENV_ENDPOINT) or DEFAULT_ENDPOINT


def resolve_capture_source(value: Optional[bool] = None) -> bool:
    if value is not None:
        return value
    return os.environ.get(ENV_CAPTURE_SOURCE, "").strip().lower() != "false"


class CxLogger:
    """Sends caught exceptions to Coralogix Error Tracking as OTLP error log records.

    Use the module-level `cx_logger` instance: call `init` once at startup, then
    `capture_exception` wherever an exception is caught.
    """

    def __init__(self) -> None:
        self._provider: Optional[LoggerProvider] = None
        self._emit: Optional[_Emit] = None
        self._warned_before_init = False
        self._warned_capture_failed = False

    def init(
        self, endpoint: Optional[str] = None, capture_source: Optional[bool] = None
    ) -> None:
        if self._provider is not None:
            warnings.warn(
                "cx_logger is already initialized; this init call is ignored",
                stacklevel=2,
            )
            return
        resource = Resource.create()
        _warn_if_service_unnamed(resource)
        provider = LoggerProvider(resource=resource)
        if resolve_capture_source(capture_source):
            provider.add_log_record_processor(ContextLinesProcessor())
        exporter = OTLPLogExporter(endpoint=resolve_endpoint(endpoint))
        provider.add_log_record_processor(BatchLogRecordProcessor(exporter))
        self._provider = provider
        self._emit = _emitter_for(provider.get_logger(SCOPE_NAME))

    def capture_exception(
        self, exc: object, attributes: Optional[Mapping[str, Any]] = None
    ) -> None:
        if self._emit is None:
            self._warn_before_init()
            return
        try:
            _capture(self._emit, exc, dict(attributes or {}))
        except Exception as error:
            self._warn_capture_failed(error)

    def flush(self) -> None:
        if self._provider is None:
            self._warn_before_init()
            return
        self._provider.force_flush()

    def shutdown(self) -> None:
        if self._provider is None:
            self._warn_before_init()
            return
        self._provider.shutdown()  # type: ignore[no-untyped-call]

    def _warn_capture_failed(self, error: Exception) -> None:
        if self._warned_capture_failed:
            return
        self._warned_capture_failed = True
        warnings.warn(
            "cx_logger failed to capture an exception: "
            f"{type(error).__qualname__}: {_safe_str(error)}",
            stacklevel=3,
        )

    def _warn_before_init(self) -> None:
        if self._warned_before_init:
            return
        self._warned_before_init = True
        warnings.warn(
            "cx_logger was called before init; the call is ignored", stacklevel=3
        )


def _warn_if_service_unnamed(resource: Resource) -> None:
    service_name = str(resource.attributes.get(SERVICE_NAME, ""))
    if service_name.startswith("unknown_service"):
        warnings.warn(
            f"cx_logger resolved service.name to {service_name!r}; "
            "set OTEL_SERVICE_NAME so errors group under your service",
            stacklevel=3,
        )


def _capture(emit: _Emit, value: object, attributes: Dict[str, Any]) -> None:
    exc = value if isinstance(value, BaseException) else Exception(_safe_str(value))
    if exc.__traceback__ is not None:
        emit(exc, attributes)
        return
    exc.__traceback__ = _caller_traceback()
    try:
        emit(exc, attributes)
    finally:
        # A later raise would append its frames to ours; emit has already copied the stacktrace
        exc.__traceback__ = None


def _safe_str(value: object) -> str:
    try:
        return str(value)
    except Exception:
        pass
    try:
        return object.__repr__(value)
    except Exception:
        return "<unprintable object>"


def _caller_traceback() -> Optional[types.TracebackType]:
    frame: Optional[types.FrameType] = sys._getframe()
    while frame is not None and frame.f_globals.get("__name__") == __name__:
        frame = frame.f_back
    tb = None
    while frame is not None:
        tb = types.TracebackType(tb, frame, frame.f_lasti, frame.f_lineno)
        frame = frame.f_back
    return tb


def _emitter_for(logger: Any) -> _Emit:
    parameters = inspect.signature(logger.emit).parameters

    def emit(exc: BaseException, attributes: Dict[str, Any]) -> None:
        now = time.time_ns()
        fields: Dict[str, Any] = {
            "timestamp": now,
            "observed_timestamp": now,
            "severity_number": SeverityNumber.ERROR,
            "body": str(exc),
        }
        if "exception" in parameters:
            logger.emit(**fields, attributes=attributes, exception=exc)
            return
        attributes = {**_exception_attributes(exc), **attributes}
        if "body" in parameters:
            logger.emit(**fields, attributes=attributes)
        else:
            logger.emit(
                _log_record_before_sdk_1_38(logger, attributes=attributes, **fields)
            )

    return emit


def _exception_attributes(exc: BaseException) -> Dict[str, Any]:
    # Must equal opentelemetry-sdk 1.42+'s emit(exception=) mapping, or an SDK upgrade regroups errors
    module = type(exc).__module__
    qualname = type(exc).__qualname__
    return {
        "exception.type": (
            f"{module}.{qualname}" if module and module != "builtins" else qualname
        ),
        "exception.message": str(exc),
        "exception.stacktrace": "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        ),
    }


def _log_record_before_sdk_1_38(logger: Any, **fields: Any) -> Any:
    from opentelemetry.sdk._logs import LogRecord

    log_record_reads_active_context = (
        "context" in inspect.signature(LogRecord.__init__).parameters
    )
    if not log_record_reads_active_context:
        span_context = get_current_span().get_span_context()
        fields.update(
            trace_id=span_context.trace_id,
            span_id=span_context.span_id,
            trace_flags=span_context.trace_flags,
        )
    return LogRecord(resource=logger.resource, **fields)


cx_logger = CxLogger()
