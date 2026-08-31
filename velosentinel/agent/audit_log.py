"""
Append-only audit trail for every scoring decision.
"""
import json
import os
from datetime import datetime
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl

LOG_PATH = Path(__file__).resolve().with_name("audit_log.jsonl")


def _lock_file(file_obj):
    if os.name == "nt":
        file_obj.seek(0)
        msvcrt.locking(file_obj.fileno(), msvcrt.LK_LOCK, 1)
    else:
        fcntl.flock(file_obj.fileno(), fcntl.LOCK_EX)


def _unlock_file(file_obj):
    if os.name == "nt":
        file_obj.seek(0)
        msvcrt.locking(file_obj.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(file_obj.fileno(), fcntl.LOCK_UN)


def log_decision(transaction_id, result):
    entry = {
        "transaction_id": transaction_id,
        "logged_at": datetime.now().isoformat(),
        **result,
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        _lock_file(f)
        try:
            f.write(json.dumps(entry) + "\n")
            f.flush()
        finally:
            _unlock_file(f)
    return entry


def read_log(include_errors=False):
    if not LOG_PATH.exists():
        return []

    entries = []
    with LOG_PATH.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as exc:
                if include_errors:
                    entries.append({
                        "transaction_id": "unknown",
                        "logged_at": None,
                        "decision": "LOG_READ_ERROR",
                        "score": None,
                        "reason": f"Malformed audit log line {line_number}: {exc.msg}",
                    })
    return entries


def clear_log():
    if LOG_PATH.exists():
        LOG_PATH.unlink()
