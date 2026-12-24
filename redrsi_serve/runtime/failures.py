"""Distinguish attributable cold candidate errors from interrupted evaluations."""

import re

from redrsi_serve.runtime import weight_cache
from redrsi_serve.runtime.hardware import _http_json, _resolve_engine_hook


_TRANSPORT_ERRORS = {
    "ConnectionRefusedError", "ConnectionResetError", "BrokenPipeError",
    "TimeoutError", "IncompleteReadError", "ConnectionAbortedError",
}


def transport_interrupted(engine, errors):
    """A request timing out against a healthy candidate is a real SLO failure."""
    if not errors or not set(errors) <= _TRANSPORT_ERRORS:
        return False
    if set(errors) != {"TimeoutError"}:
        return True
    # Probe the same generation before rollback, without restarting a worker.
    try:
        stop = getattr(engine, "_stop_requested", None)
        if (stop is not None and stop.is_set()) or engine.proc.poll() is not None:
            return True
        if getattr(engine, "_weight_cache_ranks", None):
            weight_cache.verify_mapping(engine)
        targets = [(engine.port, "127.0.0.1")]
        if engine.decode_host:
            if engine.router_proc.poll() is not None:
                return True
            targets.extend([(engine.prefill_port, "127.0.0.1"), (engine.decode_port, engine.decode_host)])
        health = _resolve_engine_hook("_http_json", _http_json)
        for port, host in targets:
            response = health(port, "/health", timeout=3.0, host=host)
            if response is False or (isinstance(response, dict) and
                                     (response.get("ok") is False or response.get("success") is False)):
                return True
        return engine.proc.poll() is not None
    except Exception:
        return True


def startup_rejection(exc, launch_keys, sources, originals, diagnostics):
    """Give repair feedback only when the startup error identifies a proposal change."""
    text = str(exc)
    if isinstance(exc, (OSError, weight_cache.IPCStartupError)) or weight_cache.ipc_failure(text):
        return ""
    # A parser error must name a proposed option. Other launch failures
    # (missing dependencies, resource pressure, driver errors) remain retryable.
    match = re.search(
        r"(?:unrecognized arguments:|unknown option:)\s+--([\w-]+)"
        r"|argument\s+--([\w-]+):\s+(?:invalid (?:choice|[\w-]+ value)|expected .*argument)"
        r"|(?:ValueError|AssertionError):\s+(?:--)?([\w-]+)\s+must be\b", text, re.I,
    )
    if match:
        key = next(group for group in match.groups() if group).replace("-", "_")
        if key in launch_keys:
            return f"Startup rejected: correct the invalid launch option --{key.replace('_', '-')} or its value."
    error = re.search(r"\b(SyntaxError|IndentationError|TabError|NameError|TypeError|AttributeError|ImportError|ModuleNotFoundError):", text)
    if not error:
        return ""
    # Require the innermost reported engine frame to point at new code.
    frames = diagnostics.get("source_frames") or []
    if frames:
        path, line = frames[-1].get("path"), frames[-1].get("line")
        candidate = sources.get(path, "").splitlines()
        if isinstance(line, int) and 0 < line <= len(candidate) and path in originals:
            changed = candidate[line - 1].strip()
            if error[1] in {"ImportError", "ModuleNotFoundError"} and not changed.startswith(("import ", "from ")):
                return ""
            if changed and changed not in originals[path].decode(errors="replace"):
                return f"Startup rejected: fix {error[1]} in {path} at line {line}."
    return ""
