"""Start a long job fully detached from the app/terminal session (own process session, caffeinate).

The P6 run of 2026-11-07 was killed when the app session that launched it ended. This launcher
starts the job with start_new_session=True (setsid), so it survives the launching session.

Usage: .venv/bin/python scripts/launch_detached.py <log_file> -- <command ...>
Prints the PID; also writes <log_file>.pid.  Stop with:  kill $(cat <log_file>.pid)
"""
import subprocess
import sys
from datetime import datetime
from pathlib import Path

log = Path(sys.argv[1])
cmd = sys.argv[sys.argv.index("--") + 1:]
log.parent.mkdir(parents=True, exist_ok=True)
with log.open("a") as f:
    f.write(f"=== launched {datetime.now():%F %T}: {' '.join(cmd)}\n")
    f.flush()
    p = subprocess.Popen(["caffeinate", "-i", *cmd], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True, cwd=Path(__file__).resolve().parents[1])
Path(f"{log}.pid").write_text(str(p.pid))
print(p.pid)
