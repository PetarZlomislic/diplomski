"""The Kaggle kernel as a job the dashboard can show next to the HF ones.

A push replaces whatever KAGGLE_KERNEL is running, so there is at most one Kaggle job at a
time and it is tracked as a single pseudo-job keyed by the kernel slug.

`kaggle kernels logs` returns a JSON list of {stream_name, time, data}, and the `data` of each
stdout entry is the JSONL line the entrypoints emit. That means submit.py's own parser applies
unchanged -- parse_line -> apply_event -> JobState -- and a Kaggle row carries the same epoch,
throughput and F1 fields as an HF row.

Whether that log is readable *while* the kernel runs is not something we can rely on, so an
empty read is a supported outcome: the row then shows only the status word and gains its detail
once the log is available.
"""
import json
import os
import re
import subprocess

from .bridge import ROOT, submit

OUTPUTS = ROOT / "outputs"
# submit.py's own status vocabulary, mapped onto the stages the UI already colours.
STAGE = {"COMPLETE": "COMPLETED", "ERROR": "ERROR", "CANCEL_REQUESTED": "CANCELED",
         "CANCEL_ACKNOWLEDGED": "CANCELED", "RUNNING": "RUNNING", "QUEUED": "SCHEDULING"}
STATUS_RE = re.compile(r"KernelWorkerStatus\.(\w+)")


def _run(args: list[str], timeout: int) -> subprocess.CompletedProcess | None:
    """A kaggle CLI call that can never hang the refresh loop."""
    try:
        return subprocess.run(["kaggle", *args], capture_output=True, text=True,
                              timeout=timeout, env=os.environ | {"PYTHONUTF8": "1"})
    except (subprocess.TimeoutExpired, OSError):
        return None


def kernel_status(kernel: str) -> tuple[str, str]:
    """(stage, note). The raw word when it is one submit.py does not know about."""
    res = _run(["kernels", "status", kernel], timeout=60)
    if res is None:
        return "?", "status call timed out"
    if not (m := STATUS_RE.search(res.stdout)):
        return "?", (res.stderr or res.stdout).strip()[-80:]
    return STAGE.get(m[1], m[1]), ""


def _events(text: str) -> list[dict]:
    """The JSONL events inside a kernel log's stdout entries."""
    try:
        entries = json.loads(text[text.index("["):])
    except (ValueError, json.JSONDecodeError):
        return []
    if not isinstance(entries, list):
        return []
    out = []
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("stream_name") != "stdout":
            continue
        if (e := submit.parse_line(str(entry.get("data", "")))) is not None:
            out.append(e)
    return out


def _downloaded_log(kernel: str) -> list[dict]:
    """The kernel_log.json submit.py pulls down when a kernel finishes. Same data, no network,
    so prefer it once it exists."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", kernel)
    logs = sorted((OUTPUTS / "kaggle" / safe).glob("*/kernel_log.json"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    for path in logs[:1]:
        try:
            return _events(path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            pass
    return []


def kernel_events(kernel: str, *, finished: bool) -> list[dict]:
    """Every event of the kernel's current run; [] when the log is not readable yet."""
    if finished and (events := _downloaded_log(kernel)):
        return events
    res = _run(["-W", "kernels", "logs", kernel], timeout=300)  # as submit.py invokes it
    return _events(res.stdout) if res is not None else []


def refresh_kernel(state, kernel: str) -> None:
    """Fold the kernel's status and events into a submit.JobState, as submit.poll does for HF."""
    stage, note = kernel_status(kernel)
    if stage != "?":
        state.stage = stage
    elif note:
        state.note = note
    for e in kernel_events(kernel, finished=state.stage in submit.TERMINAL):
        # Same dedupe key submit.poll uses, so a repeated poll cannot apply an event twice.
        key = (e.get("ts"), e.get("event"), e.get("step"), e.get("split"))
        if key not in state.seen:
            state.seen.add(key)
            submit.apply_event(state, e)
    if state.stage in submit.TERMINAL and not state.seen:
        state.note = state.note or "no log events read"
