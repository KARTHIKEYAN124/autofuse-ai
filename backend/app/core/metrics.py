"""Minimal Prometheus-compatible metrics without additional dependencies."""

from __future__ import annotations

from collections import defaultdict
from threading import Lock

_lock = Lock()
_requests: dict[tuple[str, int], int] = defaultdict(int)
_seconds: dict[str, float] = defaultdict(float)


def record(method: str, status: int, seconds: float) -> None:
    with _lock:
        _requests[(method, status)] += 1
        _seconds[method] += seconds


def render() -> str:
    lines = ["# HELP autofuse_requests_total HTTP requests by method/status.", "# TYPE autofuse_requests_total counter"]
    with _lock:
        for (method, status), count in sorted(_requests.items()):
            lines.append(f'autofuse_requests_total{{method="{method}",status="{status}"}} {count}')
        lines.extend(["# HELP autofuse_request_seconds_total Time spent processing requests.", "# TYPE autofuse_request_seconds_total counter"])
        for method, total in sorted(_seconds.items()):
            lines.append(f'autofuse_request_seconds_total{{method="{method}"}} {total:.9f}')
    return "\n".join(lines) + "\n"
