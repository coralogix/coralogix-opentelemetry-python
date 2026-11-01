# coralogix-opentelemetry-python

Coralogix extensions for OpenTelemetry Python.

## Transaction processor

Use `TransactionSpanProcessor` for transaction tagging, exclusive self-duration,
and the self-duration metric. The legacy `CoralogixTransactionSampler` remains
available for backward compatibility only.

### Defaults

The processor **exports every completed local trace in full**. Transactions of
at most **256** spans receive transaction tags, self-duration attributes, and
metrics. On the next ended span, larger transactions flush the buffered spans
raw and proxy later spans without processor-added tags or self-duration metrics.
By default, concurrently buffered traces are unlimited; set
`CORALOGIX_MAX_TRANSACTION_TRACES` to a positive value to bound them.
Constructor keyword arguments override environment variables. When a keyword is
omitted, the matching env var is read; invalid values fall back to the default.

```python
from coralogix_opentelemetry.trace.processors import TransactionSpanProcessor
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter

provider = TracerProvider()
provider.add_span_processor(TransactionSpanProcessor(ConsoleSpanExporter()))
trace.set_tracer_provider(provider)
```

### Options

| Option | Type | Default | Env var | Meaning |
|---|---|---|---|---|
| `completion_holdback_millis` | int | `100` | `OTEL_CX_TRANSACTION_COMPLETION_HOLDBACK_MILLIS` | After the last live span on a TraceID ends, wait so fire-and-forget children can join. `0` = finalize immediately. Negative → default |
| `max_transaction_spans` | int | `256` | `CORALOGIX_MAX_SPANS_PER_TRACE` | Maximum spans to buffer and enrich per trace. On the next span, export the whole trace raw. `0` = unlimited |
| `max_traces` | int | `0` | `CORALOGIX_MAX_TRANSACTION_TRACES` | Maximum transactions retained in memory while their spans are still live or awaiting completion. Once full, newly seen transactions pass through raw until buffered transactions finish. `0` = unlimited |
| `meter_provider` | MeterProvider | global | — | MeterProvider for the self-duration histogram |

Requires OpenTelemetry API/SDK **1.21+** (metrics API and `ReadableSpan.instrumentation_scope`).

### Attributes

| Key | Meaning |
|---|---|
| `cgx.transaction` | Local transaction name (stamped at export from the root’s final name, or an explicit override) |
| `cgx.transaction.root` | `true` on transaction starters (set at start) |
| `cgx.transaction.self_duration` | Exclusive wall duration (seconds) |

### Metric

Histogram `cgx.transaction.self_duration` (unit `s`) is recorded for every span
in completed local transactions of at most 256 spans.

### Transaction boundaries

A span starts a new local transaction when there is no parent local transaction,
the parent is remote, or the span kind is `SERVER` / `CONSUMER`. Each process
owns its own local transaction; `cgx.transaction.distributed` is not used.

`cgx.transaction` is **not** frozen on start. Frameworks may rename the root
(for example `GET` → `GET /myroute`); the final name is stamped onto the batch
at export. `start_new_transaction(span, name)` sets an explicit override that
wins over the root’s final span name.

### Exclusive self-duration

Self-duration is the span’s wall duration minus time covered by direct children.
Child intervals are clamped to the parent and merged so overlapping children are
not double-subtracted.

## Capturing exceptions with cx_logger

`cx_logger` sends caught exceptions to Coralogix Error Tracking. Each capture is exported as one OpenTelemetry log record with:

- severity `ERROR`;
- the semantic-convention attributes `exception.type`, `exception.message` and `exception.stacktrace`, and the exception message as the body;
- the source lines around each in-app frame (`cx.exception.context_lines`);
- your service's resource and the active trace and span ids.

It owns its own `LoggerProvider` and exports over OTLP http/protobuf to the collector's errors endpoint. It does not register anything on the global logger provider and does not install crash handlers.

```python
from coralogix_opentelemetry.logs import cx_logger

cx_logger.init()  # once, at startup, next to your tracing setup

try:
    charge(order)
except PaymentError as err:
    cx_logger.capture_exception(err, {"order.id": order.id})
```

### Options

| Option | Env var | Default | Meaning |
|---|---|---|---|
| `endpoint` | `CX_LOGGER_ENDPOINT` | `http://localhost:4320/v1/errors` | Full URL of the collector's errors endpoint, used as-is |
| `capture_source` | `CX_LOGGER_CAPTURE_SOURCE` (`true` / `false`) | `true` | Attach the source lines around each in-app frame |

A value passed to `init` wins over the env var. The env var applies only when the option is omitted.

In Kubernetes, point each pod at the collector agent on its node:

```yaml
env:
  - name: NODE_IP
    valueFrom:
      fieldRef:
        fieldPath: status.hostIP
  - name: CX_LOGGER_ENDPOINT
    value: http://$(NODE_IP):4320/v1/errors
  - name: OTEL_SERVICE_NAME
    value: checkout
```

The resource is detected the standard OpenTelemetry way (`OTEL_SERVICE_NAME`, `OTEL_RESOURCE_ATTRIBUTES`). Errors are grouped per `service.name`, so `init` warns when it resolves to `unknown_service`.

### What gets captured

- A raised exception is reported with its own traceback.
- An exception that was never raised (`cx_logger.capture_exception(ValueError("bad order"))`) gets the caller's stack.
- Any other value becomes `Exception(str(value))` with the caller's stack. Note that `str()` of a dict includes its values.
- `exception.type` is the module-qualified class name, for example `billing.PaymentError`; builtins keep the bare name, for example `ValueError`. It is the same on every supported SDK version (opentelemetry-sdk 1.21+).
- Attributes passed to `capture_exception` override the `exception.*` attributes, for example to set `exception.type` for one call.

### Lifecycle

- `init` must be called once. A second call warns and is ignored.
- Calls made before `init` do nothing and warn once.
- Pending records are exported when the interpreter exits. Call `cx_logger.flush()` to export them now, for example before a fatal exit, and `cx_logger.shutdown()` to stop the logger.

### Source context

With `capture_source` on, cx_logger reads the source files of the in-app frames and sends up to 7 lines before and after each frame **out of the process**, with every error. Set `capture_source=False` or `CX_LOGGER_CAPTURE_SOURCE=false` if your source code must not leave the host.

`cx.exception.context_lines` is a JSON array with one element per frame:

```json
{
  "index": 0,
  "filename": "/app/handler.py",
  "function": "handle",
  "lineno": 42,
  "in_app": true,
  "pre_context": ["..."],
  "context_line": "    raise ValueError(reason)",
  "post_context": ["..."]
}
```

`index` is the frame's 0-based position among all `File "...", line N` lines of the stacktrace, including third-party frames and chained exceptions. Only absolute paths outside `site-packages` / `dist-packages` are kept, files over 1 MiB are skipped, and lines over 150 characters end in `{snip}`. At most 50 frames and 32 KiB are sent; when the limit is hit the outermost frames are dropped first.
