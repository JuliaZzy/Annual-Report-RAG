"""Bailian calls with per-attempt timing, usage, errors and optional cloud traces."""
import base64
import json
import math
import os
import random
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from contextlib import nullcontext
from datetime import datetime, timezone
from email.message import Message
from email.utils import parsedate_to_datetime

from .execution import DocumentBudget
from .telemetry import content_summary, normalize_usage, sanitize, span

ROOT = Path(__file__).resolve().parents[2]


class QwenError(RuntimeError):
    pass


class RetryRequest(QwenError):
    def __init__(self, message, retry_delay):
        super().__init__(message)
        self.retry_delay = retry_delay


def _retry_after(headers):
    value = headers.get('Retry-After') if headers else None
    if value is None:
        return 0
    try:
        seconds = float(value)
        return max(0, seconds) if math.isfinite(seconds) else 0
    except ValueError:
        try:
            return max(0, (parsedate_to_datetime(value)-datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return 0


def load_dotenv(path=ROOT/'.env'):
    if not path.is_file():
        return
    for raw in path.read_text(encoding='utf-8-sig').splitlines():
        line = raw.strip()
        if line and not line.startswith('#') and '=' in line:
            key, value = line.split('=', 1)
            if key.strip():
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class QwenClient:
    def __init__(self, cache_dir=None, gate=None, budget=None):
        load_dotenv()
        self.api_key = os.getenv('DASHSCOPE_API_KEY', '').strip()
        self.base_url = (os.getenv('DASHSCOPE_BASE_URL') or 'https://dashscope.aliyuncs.com/compatible-mode/v1').rstrip('/')
        self.text_model = os.getenv('QWEN_TEXT_MODEL') or 'qwen-plus'
        self.ocr_model = os.getenv('QWEN_OCR_MODEL') or 'qwen3.5-ocr'
        self.vision_model = os.getenv('QWEN_VISION_MODEL') or 'qwen3.5-plus'
        self.review_model = os.getenv('QWEN_REVIEW_MODEL') or self.vision_model
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.usage = []
        self.last_response_meta = {}
        self.gate = gate
        self.budget = budget or DocumentBudget({})
        self.checkpoints = None
        self._log_lock = threading.Lock()

    @property
    def available(self):
        return bool(self.api_key)

    def _request_json(self, url, payload, timeout, kind, decode):
        if not self.available:
            raise QwenError('DASHSCOPE_API_KEY is missing')
        model = payload['model']
        review = payload.get('enable_thinking') is True
        parameters = {k: payload[k] for k in ('temperature', 'max_tokens', 'enable_thinking') if k in payload}
        task = payload.get('parameters', {}).get('ocr_options', {}).get('task')
        if task:
            parameters['task'] = task
        for attempt in range(1, 4):
            admission = self.gate.admit(self.budget, review) if self.gate else nullcontext()
            with admission:
                limit = self.budget.begin(model, review, payload.get('max_tokens', 8192))
                if kind == 'chat':
                    payload['max_tokens'] = limit
                    parameters['max_tokens'] = limit
                remaining = max(.1, self.budget.seconds-(time.monotonic()-self.budget.started))
                try:
                    return self._attempt(url, payload, min(timeout, remaining), kind, decode, attempt, parameters)
                except RetryRequest as exc:
                    failure = exc
            if not failure.retry_delay:
                raise QwenError(str(failure)) from failure
            with span('model.retry_wait', dict(attempt=attempt, seconds=failure.retry_delay)):
                if self.gate:
                    self.gate.wait(failure.retry_delay, self.budget)
                else:
                    time.sleep(failure.retry_delay)
        raise QwenError('Provider retry limit exceeded')

    def _post_json(self, url, payload, timeout):
        """POST JSON and return (http_status, body). Windows curl avoids flaky OpenSSL EOFs."""
        raw = json.dumps(payload).encode('utf8')
        if os.name == 'nt':
            return self._post_json_curl(url, raw, timeout)
        request = urllib.request.Request(url, data=raw,
            headers={'Authorization': 'Bearer '+self.api_key, 'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode('utf8')), response.headers

    def _post_json_curl(self, url, raw, timeout):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            body_path, header_path, out_path, resp_header_path = (
                tmp/'body.json', tmp/'headers.txt', tmp/'out.json', tmp/'resp_headers.txt')
            body_path.write_bytes(raw)
            header_path.write_text(
                'Authorization: Bearer '+self.api_key+'\nContent-Type: application/json\n', encoding='utf8')
            cmd = ['curl.exe', '-sS', '-X', 'POST', url, '-H', '@'+str(header_path),
                   '--data-binary', '@'+str(body_path), '--max-time', str(max(1, int(timeout))),
                   '-D', str(resp_header_path), '-o', str(out_path), '-w', '%{http_code}']
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise urllib.error.URLError(proc.stderr.strip() or f'curl exit {proc.returncode}')
            try:
                http_status = int((proc.stdout or '0').strip() or 0)
            except ValueError as exc:
                raise urllib.error.URLError('curl returned no HTTP status') from exc
            text = out_path.read_text(encoding='utf8') if out_path.is_file() else ''
            try:
                body = json.loads(text) if text else {}
            except json.JSONDecodeError as exc:
                raise urllib.error.URLError('Provider response is not JSON') from exc
            headers = Message()
            if resp_header_path.is_file():
                for line in resp_header_path.read_text(encoding='utf8', errors='replace').splitlines():
                    if ':' in line:
                        key, value = line.split(':', 1)
                        headers[key.strip()] = value.strip()
            if http_status >= 400:
                raise urllib.error.HTTPError(url, http_status, text[:300], headers, None)
            return http_status, body, headers

    def _attempt(self, url, payload, timeout, kind, decode, attempt, parameters):
        model = payload['model']
        usage_recorded = False
        started = time.perf_counter()
        messages = payload.get('messages') or payload.get('input', {}).get('messages')
        with span('model.'+kind, dict(attempt=attempt, endpoint_kind=kind),
                  model=model, parameters=parameters, input_data=messages) as observation:
            try:
                http_status, body, _headers = self._post_json(url, payload, timeout)
                if not isinstance(body, dict):
                    raise QwenError('Provider response must be a JSON object')
                raw_usage = body.get('usage') or {}
                self.budget.record(model, raw_usage)
                usage_recorded = True
                usage = normalize_usage(raw_usage)
                observation.update(usage=usage, http_status=http_status,
                                   provider_request_id=body.get('request_id', body.get('id')))
                if body.get('code') and not body.get('output') and not body.get('choices'):
                    raise QwenError('Provider error: '+str(body.get('code'))+' '+str(body.get('message', '')))
                provider_output = body.get('output')
                choices = body.get('choices') or (provider_output.get('choices') if isinstance(provider_output, dict) else [])
                choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
                message = choice.get('message')
                message = message if isinstance(message, dict) else {}
                output = [message] if kind == 'chat' else [{'role': 'assistant', 'content': _ocr_text(message.get('content'))}]
                observation.update(output=output, finish_reason=choice.get('finish_reason'))
                decoded = decode(body)
                self._log(dict(model=model, attempt=attempt, endpoint_kind=kind, status='ok',
                               duration_ms=round((time.perf_counter()-started)*1000, 2),
                               usage=usage, provider_usage=raw_usage, output=content_summary(body)))
                self.usage.append(dict(model=model, **usage))
                return decoded
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
                status = getattr(exc, 'code', None)
                retryable = status in (429, 500, 502, 503, 504) if status is not None else True
                delay = min(30, 2**attempt+random.uniform(0, 1))
                retry_after = _retry_after(getattr(exc, 'headers', None))
                if isinstance(exc, urllib.error.HTTPError):
                    exc.close()
                delay = max(delay, retry_after)
                if self.gate and retryable:
                    self.gate.defer(delay)
                if not retryable or attempt >= 3:
                    delay = 0
                observation.update(http_status=status, retry_delay_seconds=delay)
                self._log(dict(model=model, attempt=attempt, endpoint_kind=kind, status='error',
                               http_status=status, duration_ms=round((time.perf_counter()-started)*1000, 2),
                               error_type=type(exc).__name__, retry_delay_seconds=delay))
                raise RetryRequest('Provider request failed: '+str(exc), delay) from exc
            except Exception as exc:
                self._log(dict(model=model, attempt=attempt, endpoint_kind=kind, status='error',
                               duration_ms=round((time.perf_counter()-started)*1000, 2), error_type=type(exc).__name__))
                raise
            finally:
                if not usage_recorded:
                    self.budget.record(model, {})

    def save_response(self, raw, task):
        """Keep exact model output locally, including malformed/truncated JSON."""
        if self.cache_dir is not None:
            import uuid
            from .checkpoints import atomic_save
            atomic_save(self.cache_dir.parent/'responses'/(uuid.uuid4().hex+'.json'),
                        dict(task=task, raw=raw, metadata=self.last_response_meta))

    def check_active(self):
        if self.gate:
            self.gate.check()
        self.budget.check()

    def chat(self, messages, model=None, timeout=120, temperature=None,
             response_format=None, max_tokens=None, enable_thinking=None):
        self.last_response_meta = {}
        model = model or self.text_model
        payload = dict(model=model, messages=messages)
        for key, value in dict(temperature=temperature, response_format=response_format,
                               max_tokens=max_tokens, enable_thinking=enable_thinking).items():
            if value is not None:
                payload[key] = value
        def decode(body):
            try:
                choice = body['choices'][0]
                text = choice['message']['content']
                if not isinstance(text, str):
                    raise TypeError('Expected string model content')
            except (KeyError, IndexError, TypeError) as exc:
                raise QwenError('Invalid chat response schema') from exc
            self.last_response_meta = dict(model=model, finish_reason=choice.get('finish_reason'), usage=body.get('usage', {}))
            return text
        return self._request_json(self.base_url+'/chat/completions', payload, timeout, 'chat', decode)

    def read_region(self, image, mime='image/jpeg', name='', instructions=None, task='table_parsing'):
        payload = dict(model=self.ocr_model, input={'messages': [{'role': 'user', 'content': [
            {'image': 'data:'+mime+';base64,'+base64.b64encode(image).decode('ascii'),
             'min_pixels': 32*32*3, 'max_pixels': 32*32*8192},
            {'text': instructions or '逐字读取表格，输出完整HTML。用caption、thead、tbody区分题注、表头和正文；保留空格、rowspan、colspan、数字、单位及符号，不补写原图没有的内容，无法辨认用?标记。'}]}]},
            parameters={'ocr_options': {'task': task}})
        root = self.base_url.split('/compatible-mode/')[0].rstrip('/')
        def decode(body):
            try:
                choice = body['output']['choices'][0]
                text = _ocr_text(choice['message'].get('content'))
            except (KeyError, IndexError, TypeError) as exc:
                raise QwenError('Invalid OCR response schema') from exc
            return text, dict(model=self.ocr_model, name=name, finish_reason=choice.get('finish_reason'), usage=body.get('usage', {}))
        return self._request_json(root+'/api/v1/services/aigc/multimodal-generation/generation', payload, 180, 'ocr', decode)

    def _log(self, record):
        if self.cache_dir is None:
            return
        try:
            with self._log_lock:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                with (self.cache_dir/'qwen_calls.jsonl').open('a', encoding='utf8') as handle:
                    handle.write(json.dumps(sanitize(record), ensure_ascii=False)+'\n')
        except OSError:
            # A secondary call log must not discard an already received response.
            pass


def _ocr_text(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ''
    parts = []
    for item in content:
        if not isinstance(item, dict):
            continue
        ocr = item.get('ocr_result') or {}
        if isinstance(ocr, dict) and isinstance(ocr.get('processed_text'), str):
            parts.append(ocr['processed_text'])
        elif isinstance(item.get('text'), str):
            parts.append(item['text'])
    return '\n'.join(parts)
