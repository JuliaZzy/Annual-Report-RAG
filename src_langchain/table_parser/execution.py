"""Shared request admission and per-document budgets; no document heuristics."""
import math
import os
import time
from contextlib import contextmanager

from .telemetry import estimated_cost, normalize_usage, span


def setting(name, default, minimum=0, integer=False):
    raw = os.getenv(name, str(default))
    try:
        value = int(raw) if integer else float(raw)
    except ValueError as exc:
        raise ValueError(f'{name} must be a number') from exc
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f'{name} must be >= {minimum}')
    return value


class RunStopped(BaseException):
    """Unwind all broad Exception handlers and flush completed checkpoints."""


class BudgetExceeded(RuntimeError):
    pass


class ReviewBudgetExceeded(BudgetExceeded):
    pass


class RequestGate:
    """Manager proxies make the same limits apply to every document process."""
    def __init__(self, manager):
        self.requests = manager.BoundedSemaphore(setting('MODEL_MAX_CONCURRENCY', 4, 1, True))
        self.reviews = manager.BoundedSemaphore(setting('REVIEW_MAX_CONCURRENCY', 1, 1, True))
        self.lock = manager.Lock()
        self.state = manager.Namespace()
        self.state.next_request = 0.0
        self.state.cooldown = 0.0
        self.stop = manager.Event()
        self.interval = 60 / setting('MODEL_REQUESTS_PER_MINUTE', 60, 0.01)

    def check(self):
        if self.stop.is_set():
            raise RunStopped('Run interrupted; completed checkpoints are retained')

    def wait(self, seconds, budget):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.check()
            budget.check()
            self.stop.wait(min(.2, max(0, end-time.monotonic())))

    def defer(self, seconds):
        with self.lock:
            self.state.cooldown = max(self.state.cooldown, time.monotonic()+seconds)

    @contextmanager
    def admit(self, budget, review=False):
        held = []
        try:
            with span('model.admission_wait', {'review': review}):
                for semaphore in ([self.reviews] if review else []) + [self.requests]:
                    while True:
                        self.check()
                        budget.check()
                        if semaphore.acquire(timeout=.2):
                            held.append(semaphore)
                            break
                while True:
                    self.check()
                    budget.check()
                    with self.lock:
                        now = time.monotonic()
                        delay = max(self.state.next_request, self.state.cooldown)-now
                        if delay <= 0:
                            self.state.next_request = now+self.interval
                            break
                    self.wait(min(delay, .2), budget)
            yield
        finally:
            for semaphore in reversed(held):
                semaphore.release()


class DocumentBudget:
    def __init__(self, prices):
        self.started = time.monotonic()
        self.max_requests = setting('DOCUMENT_MAX_REQUESTS', 200, 1, True)
        self.max_reviews = setting('DOCUMENT_MAX_REVIEW_REQUESTS', 20, 0, True)
        self.seconds = setting('DOCUMENT_MAX_SECONDS', 1800, 1)
        self.max_tokens = setting('DOCUMENT_MAX_TOKENS', 500000, 1, True)
        self.max_cost = setting('DOCUMENT_MAX_COST', 0, 0)
        self.currency = os.getenv('DOCUMENT_COST_CURRENCY', 'CNY')
        if self.currency not in ('CNY', 'USD'):
            raise ValueError('DOCUMENT_COST_CURRENCY must be CNY or USD')
        self.prices = prices
        self.requests = self.review_requests = self.tokens = 0
        self.cost = 0.0
        self.unknown_usage = self.unknown_cost = 0

    def check(self):
        if time.monotonic()-self.started >= self.seconds:
            raise BudgetExceeded('Document elapsed-time budget reached')
        if self.requests >= self.max_requests:
            raise BudgetExceeded('Document request budget reached')
        if self.tokens >= self.max_tokens:
            raise BudgetExceeded('Document reported-token budget reached')
        if self.max_cost and self.cost >= self.max_cost:
            raise BudgetExceeded('Document estimated-cost budget reached')

    def begin(self, model, review, output_limit):
        self.check()
        if review and self.review_requests >= self.max_reviews:
            raise ReviewBudgetExceeded('Document review-request budget reached')
        # Cost caps require explicit prices, including a cache price when used.
        # No text-length token guessing or pretending unknown usage is free.
        if self.max_cost:
            price = self.prices.get('models', {}).get(model, {})
            probe = estimated_cost(model, dict(input_tokens=1, output_tokens=1, cached_input_tokens=1), self.prices)
            if (probe['status'] != 'estimated' or not isinstance(price, dict) or price.get('currency') != self.currency
                    or self.unknown_cost):
                raise BudgetExceeded('Cost cap cannot be enforced: missing prices or unknown prior usage')
        self.requests += 1
        self.review_requests += int(review)
        return max(1, min(output_limit, self.max_tokens-self.tokens))

    def record(self, model, raw_usage):
        usage = normalize_usage(raw_usage)
        if usage['total_tokens'] is None:
            self.unknown_usage += 1
        else:
            self.tokens += usage['total_tokens']
        cost = estimated_cost(model, usage, self.prices)
        if cost['status'] == 'estimated' and cost['currency'] == self.currency:
            self.cost += cost['amount']
        else:
            self.unknown_cost += 1

    def snapshot(self):
        return dict(requests=self.requests, review_requests=self.review_requests,
                    reported_tokens=self.tokens, calls_without_usage=self.unknown_usage,
                    estimated_cost=None if self.unknown_cost else self.cost, known_cost_subtotal=self.cost,
                    cost_status='partial' if self.unknown_cost else 'estimated', currency=self.currency,
                    calls_without_cost=self.unknown_cost, cost_cap_enabled=bool(self.max_cost),
                    elapsed_seconds=round(time.monotonic()-self.started, 3))
