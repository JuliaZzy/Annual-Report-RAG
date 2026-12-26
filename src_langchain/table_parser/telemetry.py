"""Run-scoped local telemetry with optional Langfuse Cloud export.

Local JSONL is always available. Langfuse is opt-in and failures in monitoring
must not change document processing. Token counts come from provider usage;
costs are estimates only when an explicit pricing configuration is available.
"""
import contextvars
import functools
import inspect
import json
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

_current = contextvars.ContextVar('document_monitor', default=None)
_parent = contextvars.ContextVar('document_monitor_parent', default=None)
_metadata = contextvars.ContextVar('document_monitor_metadata', default={})


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def normalize_usage(raw):
    """Keep totals inclusive; cached/reasoning tokens are subsets, not additions."""
    raw = raw if isinstance(raw, dict) else {}
    def count(value):
        return value if type(value) is int and value >= 0 else None
    result = dict(input_tokens=count(raw.get('prompt_tokens', raw.get('input_tokens'))),
                  output_tokens=count(raw.get('completion_tokens', raw.get('output_tokens'))),
                  total_tokens=count(raw.get('total_tokens')))
    if result['total_tokens'] is None and all(result[k] is not None for k in ('input_tokens', 'output_tokens')):
        result['total_tokens'] = result['input_tokens'] + result['output_tokens']
    prompt = raw.get('prompt_tokens_details') or raw.get('input_tokens_details') or {}
    completion = raw.get('completion_tokens_details') or raw.get('output_tokens_details') or {}
    prompt = prompt if isinstance(prompt, dict) else {}
    completion = completion if isinstance(completion, dict) else {}
    result.update(cached_input_tokens=count(prompt.get('cached_tokens')),
                  reasoning_tokens=count(completion.get('reasoning_tokens')))
    return result


def estimated_cost(model, usage, prices):
    price = prices.get('models', {}).get(model)
    unknown = dict(status='unknown', amount=None, currency=None)
    if not isinstance(price, dict):
        return unknown
    inputs, outputs = usage.get('input_tokens'), usage.get('output_tokens')
    cached = usage.get('cached_input_tokens') or 0
    if inputs is None or outputs is None or cached > inputs:
        return unknown
    try:
        rates = [price['input_per_million'], price['output_per_million']]
        if any(v is None or isinstance(v, bool) or Decimal(str(v)) < 0 for v in rates):
            return unknown
        if cached and price.get('cached_input_per_million') is None:
            return unknown
        cache_rate = Decimal(str(price.get('cached_input_per_million') or 0))
        input_cost = (Decimal(inputs-cached)*Decimal(str(rates[0])) + Decimal(cached)*cache_rate) / 1000000
        output_cost = Decimal(outputs)*Decimal(str(rates[1])) / 1000000
        if not (input_cost.is_finite() and output_cost.is_finite()) or cache_rate < 0:
            return unknown
        currency = price.get('currency')
        if currency not in ('USD', 'CNY'):
            return unknown
        return dict(status='estimated', amount=float(input_cost+output_cost), currency=currency,
                    input=float(input_cost), output=float(output_cost),
                    price_version=prices.get('version'))
    except (KeyError, ValueError, TypeError, ArithmeticError):
        return unknown


def sanitize(value):
    """Never upload inline images or credentials, even with content capture on."""
    if isinstance(value, dict):
        return {k: ('[redacted]' if any(s in str(k).lower() for s in ('authorization', 'api_key', 'secret_key', 'password', 'access_token'))
                    else sanitize(v)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(v) for v in value]
    if isinstance(value, str) and value.startswith('data:'):
        return '[inline media omitted]'
    if isinstance(value, str):
        value = re.sub(r'\b(?:sk|pk)-[A-Za-z0-9_-]{12,}\b', '[credential omitted]', value)
        value = re.sub(r'\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b', '[email omitted]', value, flags=re.I)
        return value
    if isinstance(value, Path):
        return value.name
    return value


def content_summary(value):
    text = json.dumps(value, ensure_ascii=False, default=str)
    return dict(characters=len(text), content_captured=False)


def mask_export_spans(*, params):
    """Defense-in-depth masking at the documented SDK export boundary."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch
    patches = {}
    for identifier, item in params.spans.items():
        updates, deletes = {}, []
        for key, value in item.attributes.items():
            if any(term in key.lower() for term in ('authorization', 'api_key', 'secret_key', 'password')):
                deletes.append(key)
                continue
            if not isinstance(value, str):
                continue
            try:
                decoded = json.loads(value)
                cleaned = sanitize(decoded)
                if cleaned != decoded:
                    updates[key] = json.dumps(cleaned, ensure_ascii=False)
            except (ValueError, TypeError):
                cleaned = sanitize(value)
                if cleaned != value:
                    updates[key] = cleaned
        if updates or deletes:
            patches[identifier] = OtelSpanPatch(set_attributes=updates, delete_attributes=tuple(deletes))
    return MaskOtelSpansResult(span_patches=patches)


class Observation:
    def __init__(self):
        self.result = {}

    def update(self, **fields):
        self.result.update(fields)


class Monitor:
    def __init__(self, out, release=None, environment=None, run_id=None, lock=None):
        self.run_id = run_id or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
        self.directory = Path(out)/'monitoring'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.events = self.directory/(self.run_id+'.jsonl')
        self.lock = lock if lock is not None else threading.Lock()
        self.capture_content = os.getenv('MONITOR_CAPTURE_CONTENT', 'false').lower() == 'true'
        self.prices = {}
        self.remote = None
        self.warnings = []
        self.traces = []
        self.environment = environment or os.getenv('LANGFUSE_TRACING_ENVIRONMENT') or 'development'
        self.release = os.getenv('LANGFUSE_RELEASE') or release or 'document-parser'
        price_file = Path(os.getenv('MONITOR_PRICES_FILE') or Path(__file__).resolve().parents[2]/'config/model_prices.json')
        if price_file.exists():
            try:
                self.prices = json.loads(price_file.read_text('utf8'))
                if not isinstance(self.prices, dict) or not isinstance(self.prices.get('models', {}), dict):
                    raise ValueError('pricing configuration must contain a models object')
            except (OSError, ValueError) as exc:
                self.prices = {}
                self.warnings.append('pricing_config_unavailable: '+str(exc))
        if os.getenv('LANGFUSE_ENABLED', 'false').lower() == 'true':
            if not os.getenv('LANGFUSE_PUBLIC_KEY') or not os.getenv('LANGFUSE_SECRET_KEY'):
                self.warnings.append('langfuse_credentials_missing')
            else:
                try:
                    from langfuse import Langfuse
                    self.remote = Langfuse(public_key=os.environ['LANGFUSE_PUBLIC_KEY'],
                                           secret_key=os.environ['LANGFUSE_SECRET_KEY'],
                                           base_url=os.getenv('LANGFUSE_BASE_URL') or 'https://cloud.langfuse.com',
                                           environment=self.environment, release=self.release,
                                           mask_otel_spans=mask_export_spans)
                except Exception as exc:
                    self.warnings.append('langfuse_unavailable: '+str(exc))
        self.started = time.perf_counter()

    def write(self, record):
        try:
            with self.lock, self.events.open('a', encoding='utf8') as handle:
                handle.write(json.dumps(sanitize(record), ensure_ascii=False, default=str)+'\n')
        except (OSError, TypeError, ValueError) as exc:
            message = 'local_monitor_write_failed: '+str(exc)
            if message not in self.warnings:
                self.warnings.append(message)

    @contextmanager
    def scope(self, name, metadata=None, model=None, parameters=None, input_data=None,
              trace_root=False, export=True):
        span_id = uuid.uuid4().hex[:16]
        meta = sanitize({**_metadata.get(), **(metadata or {}), 'run_id': self.run_id})
        base = dict(run_id=self.run_id, span_id=span_id, parent_id=_parent.get(), name=name,
                    kind='generation' if model else 'span', model=model, metadata=meta)
        self.write({**base, 'event': 'start', 'timestamp': utc_now(), 'model_parameters': parameters})
        parent_token, meta_token = _parent.set(span_id), _metadata.set(meta)
        observation = Observation()
        remote_context = remote_observation = attributes_context = None
        if self.remote is not None and export:
            try:
                from langfuse import propagate_attributes
                attributes_context = propagate_attributes(session_id=self.run_id,
                    tags=['document-parsing'] + (['diagnostic'] if meta.get('diagnostic') else []),
                    version=self.release, environment=self.environment,
                    trace_name=name if trace_root else None)
                attributes_context.__enter__()
                # No SDK span is opened for the batch, so a document starts a
                # natural root. Supplying trace_context here would manufacture
                # a non-exported external parent instead of a physical root.
                visible_input = input_data if input_data is not None else {
                    k: meta[k] for k in ('file', 'page', 'region', 'kind', 'crop', 'review') if k in meta}
                remote_context = self.remote.start_as_current_observation(
                    name=name, as_type='generation' if model else 'span', model=model,
                    model_parameters=parameters, metadata=meta,
                    input=(sanitize(visible_input) if not model or self.capture_content else content_summary(input_data)))
                remote_observation = remote_context.__enter__()
                if trace_root:
                    trace_id = self.remote.get_current_trace_id()
                    try:
                        url = self.remote.get_trace_url(trace_id=trace_id)
                    except Exception:
                        url = None
                    self.traces.append(dict(trace_id=trace_id, url=url, file=meta.get('file'), name=name))
            except Exception as exc:
                self.warnings.append('langfuse_start_failed: '+str(exc))
                remote_context = None
        started = time.perf_counter()
        status, error = 'ok', None
        try:
            yield observation
        except BaseException as exc:
            status = 'interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'error'
            error = dict(type=type(exc).__name__, message=str(exc)[:1000])
            raise
        finally:
            result = observation.result
            if result.pop('failed', False) and status == 'ok':
                status = 'error'
                error = result.pop('error', {'type': 'ModelRequestError', 'message': 'Request failed'})
            if result.get('needs_review') and status == 'ok':
                status = 'needs_review'
            if model and 'usage' not in result:
                result['usage'] = normalize_usage({})
            if model:
                result['cost'] = estimated_cost(model, result['usage'], self.prices)
            record = {**base, 'event': 'end', 'timestamp': utc_now(), 'status': status,
                      'duration_ms': round((time.perf_counter()-started)*1000, 2),
                      'error': error, **result}
            if model and 'output' in record and not self.capture_content:
                record['output'] = content_summary(record['output'])
            self.write(record)
            if remote_observation is not None:
                try:
                    kwargs = dict(metadata={**meta, 'local_span_id': span_id, 'cost_estimate': result.get('cost'),
                                            'usage_subsets': {k: v for k, v in result.get('usage', {}).items()
                                                              if k in ('cached_input_tokens', 'reasoning_tokens')},
                                            'request_details': {k: result[k] for k in ('http_status', 'provider_request_id',
                                                                                     'retry_delay_seconds', 'finish_reason') if k in result}},
                                  output=(sanitize(result.get('output')) if not model or self.capture_content
                                          else content_summary(result.get('output'))),
                                  level='ERROR' if error else ('WARNING' if result.get('needs_review') else 'DEFAULT'),
                                  status_message=error['message'] if error else None)
                    usage = result.get('usage', {})
                    if model:
                        # Send disjoint usage categories; reasoning is already inside output.
                        input_tokens, output_tokens = usage.get('input_tokens'), usage.get('output_tokens')
                        cached = usage.get('cached_input_tokens') or 0
                        counts = {}
                        if input_tokens is not None:
                            counts['input'] = max(0, input_tokens-cached)
                            if cached:
                                counts['input_cached'] = cached
                        if output_tokens is not None:
                            counts['output'] = output_tokens
                        kwargs['usage_details'] = counts
                        cost = result['cost']
                        # Langfuse cost_details is USD. Never mislabel CNY as USD.
                        if cost['status'] == 'estimated' and cost['currency'] == 'USD':
                            kwargs['cost_details'] = {k: cost[k] for k in ('input', 'output')}
                    remote_observation.update(**kwargs)
                except Exception as exc:
                    self.warnings.append('langfuse_update_failed: '+str(exc))
            if remote_context is not None:
                try:
                    remote_context.__exit__(None, None, None)
                except Exception as exc:
                    self.warnings.append('langfuse_end_failed: '+str(exc))
            if attributes_context is not None:
                try:
                    attributes_context.__exit__(None, None, None)
                except Exception as exc:
                    self.warnings.append('langfuse_attribute_reset_failed: '+str(exc))
            _metadata.reset(meta_token)
            _parent.reset(parent_token)

    @contextmanager
    def bind_worker(self, parent_id=None):
        """Spawned document workers share a session, never an OTel parent span."""
        token = _current.set(self)
        parent_token = _parent.set(parent_id)
        try:
            yield self
        finally:
            _parent.reset(parent_token)
            _current.reset(token)
            if self.remote is not None:
                try:
                    self.remote.flush()
                except Exception as exc:
                    self.warnings.append('langfuse_flush_failed: '+str(exc))

    @contextmanager
    def session(self):
        token = _current.set(self)
        status = 'complete'
        try:
            # The batch is a local envelope; each document is its own Cloud trace.
            with self.scope('document.run', {'run_id': self.run_id}, export=False) as observation:
                yield self
                result = getattr(self, 'run_result', {})
                observation.update(output=result)
                if result.get('errors'):
                    status = 'complete_with_errors'
        except BaseException as exc:
            status = 'interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed'
            raise
        finally:
            _current.reset(token)
            if self.remote is not None:
                try:
                    self.remote.flush()
                except Exception as exc:
                    self.warnings.append('langfuse_flush_failed: '+str(exc))
            report = dict(run_id=self.run_id, status=status, events_file=str(self.events),
                          duration_seconds=round(time.perf_counter()-self.started, 3),
                          langfuse_initialized=self.remote is not None,
                          environment=self.environment, release=self.release, traces=self.traces,
                          warnings=sorted(set(self.warnings)))
            try:
                (self.directory/(self.run_id+'.json')).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
            except OSError as exc:
                print('monitor summary write failed:', type(exc).__name__, flush=True)


@contextmanager
def span(name, metadata=None, model=None, parameters=None, input_data=None, trace_root=False):
    monitor = _current.get()
    if monitor is None:
        yield Observation()
    else:
        with monitor.scope(name, metadata, model, parameters, input_data, trace_root=trace_root) as observation:
            yield observation


def current_monitor():
    return _current.get()


def worker_context():
    monitor = _current.get()
    return dict(run_id=monitor.run_id, release=monitor.release, environment=monitor.environment,
                parent_id=_parent.get()) if monitor is not None else {}


def stage(name, fields=None):
    def decorate(func):
        signature = inspect.signature(func)
        @functools.wraps(func)
        def wrapped(*args, **kwargs):
            bound = signature.bind(*args, **kwargs).arguments
            metadata = {}
            for label, arg in (fields or {}).items():
                parts = arg.split('.')
                value = bound.get(parts[0])
                for part in parts[1:]:
                    value = value.get(part) if isinstance(value, dict) else None
                metadata[label] = value.name if isinstance(value, Path) else value
            with span(name, metadata, input_data=metadata) as observation:
                result = func(*args, **kwargs)
                if isinstance(result, dict):
                    output = {k: result[k] for k in ('status', 'unresolved_regions', 'filled') if k in result}
                    for key in ('tables', 'blocks', 'pages', 'regions', 'warnings'):
                        if isinstance(result.get(key), list):
                            output[key+'_count'] = len(result[key])
                    observation.update(output=output or {'completed': True})
                elif isinstance(result, (tuple, list)):
                    observation.update(output={'result_items': len(result), 'completed': True})
                else:
                    observation.update(output={'completed': True})
                return result
        return wrapped
    return decorate


def monitored_run(func):
    signature = inspect.signature(func)
    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        from .qwen_client import load_dotenv
        load_dotenv()
        bound = signature.bind(*args, **kwargs).arguments
        try:
            monitor = Monitor(bound['out'], release=func.__globals__.get('VERSION'))
        except Exception as exc:
            print('monitor initialization failed; proceeding locally:', type(exc).__name__, flush=True)
            return func(*args, **kwargs)
        print('monitor run:', monitor.run_id, '|', monitor.events, flush=True)
        with monitor.session():
            result = func(*args, **kwargs)
            monitor.run_result = {k: result[k] for k in ('questions', 'filled', 'errors') if k in result} if isinstance(result, dict) else {}
            return result
    return wrapped
