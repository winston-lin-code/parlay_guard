"""Share Polymarket US public request pacing across scanner threads."""

from threading import Lock
from time import monotonic, sleep

from requests import HTTPError

GATEWAY = "https://gateway.polymarket.us"
MIN_INTERVAL = .25
_lock = Lock()
_next_request = 0.
_retry_after = 0.


class USRateLimited(HTTPError):
    """The US market data gateway asked the scanner to wait."""


def paced(request):
    global _next_request, _retry_after
    with _lock:
        current = monotonic()
        if current < _retry_after:
            raise USRateLimited("Polymarket US rate limit cooldown is active")
        delay = _next_request - current
        if delay > 0:
            sleep(delay)
        _next_request = monotonic() + MIN_INTERVAL
    response = request()
    if response.status_code == 429:
        try:
            retry = max(1., int(response.headers.get("Retry-After", "10")))
        except (TypeError, ValueError):
            retry = 10.
        with _lock:
            _retry_after = max(_retry_after, monotonic() + retry)
        raise USRateLimited("Polymarket US rate limited market data", response=response)
    return response
