"""Run one foreground command and emit only its terminal result to an optional supervisor."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def finish(code, env):
    target = env.get("TASK_COMPLETION_FILE")
    if not target or env.get("TASK_COMPLETION_PARENT_PID") != str(os.getppid()):
        return
    status = "CANCELLED" if code in (130, 143) else "FAIL" if code else "PASS"
    with tempfile.NamedTemporaryFile("w", dir=Path(target).parent, delete=False) as stream:
        json.dump(dict(schema="task-completion/1", status=status, exit_code=code), stream)
    try:
        os.replace(stream.name, target)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def main(command):
    env = os.environ.copy()
    for key in ("TASK_COMPLETION_FILE", "TASK_COMPLETION_PARENT_PID"):
        env.pop(key, None)
    try:
        if not command:
            raise ValueError("expected a foreground command")
        code = subprocess.run(command, env=env).returncode
        if code < 0:
            code = 128 - code
    except KeyboardInterrupt:
        code = 130
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        code = 127
    try:
        finish(code, os.environ)
    except OSError as exc:
        print(f"completion write failed: {exc}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
