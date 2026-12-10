"""Job runner for Colab: picks up job files from a Google Drive folder and runs them.

Layout under RUNNER_DIR (default /content/drive/MyDrive/archexsim/runner):

    jobs/<id>.json      queued jobs (written by Claude on the laptop)
    running/<id>.json   job being run
    done/<id>.json      finished jobs (exit code 0)
    failed/<id>.json    finished jobs (non-zero exit code, timeout, error)
    results/<id>/       log.txt, status.json and whatever the job writes
    heartbeat.json      updated every poll, so the laptop can tell the runner is alive
    STOP                create this file to make the runner exit after the current job

A job file:

    {
      "id": "0001-gpu-smoke",          # optional, defaults to the file name
      "cmd": "python scripts/gpu_smoke.py",
      "ref": "main",                    # git branch/tag/commit to run (optional)
      "extras": "scorers",              # pip extras to install (optional)
      "pip": ["open_clip_torch"],       # extra pip packages (optional)
      "install": true,                  # false skips pip install (optional)
      "timeout_s": 3600,                # optional
      "env": {"FOO": "bar"}            # optional, never put secrets here
    }

The command runs in the repo checkout with ARCHEXSIM_RESULT_DIR pointing at
results/<id>/, so a job saves its outputs there. Secrets come from Colab
Secrets / environment only and are never written to these files.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(os.environ.get("ARCHEXSIM_REPO", "/content/ArchExSim"))
RUNNER_DIR = Path(os.environ.get("ARCHEXSIM_RUNNER_DIR", "/content/drive/MyDrive/archexsim/runner"))
POLL_S = int(os.environ.get("ARCHEXSIM_RUNNER_POLL_S", "20"))
IDLE_EXIT_S = int(os.environ.get("ARCHEXSIM_RUNNER_IDLE_EXIT_S", "0"))  # 0 = never exit when idle

DIRS = {k: RUNNER_DIR / k for k in ("jobs", "running", "done", "failed", "results")}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def gpu_name() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip()
    except Exception:
        return "none"


def heartbeat(state: str, job: str | None = None) -> None:
    write_json(RUNNER_DIR / "heartbeat.json", {"time": now(), "state": state, "job": job, "gpu": gpu_name()})


def sh(cmd: list[str], log, cwd: Path | None = None) -> int:
    log.write(f"$ {' '.join(cmd)}\n")
    log.flush()
    return subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT).returncode


def prepare(job: dict, log) -> None:
    ref = job.get("ref", "main")
    if sh(["git", "-C", str(REPO), "fetch", "-q", "origin"], log):
        raise RuntimeError("git fetch failed")
    # A branch name resolves as origin/<ref>; a tag or commit falls back to <ref>.
    if sh(["git", "-C", str(REPO), "checkout", "-q", "--detach", f"origin/{ref}"], log):
        if sh(["git", "-C", str(REPO), "checkout", "-q", "--detach", ref], log):
            raise RuntimeError(f"git checkout {ref} failed")
    if job.get("install") is False:  # skip pip (already installed, or no pip locally)
        return
    extras = job.get("extras")
    spec = f".[{extras}]" if extras else "."
    if sh([sys.executable, "-m", "pip", "install", "-q", "-e", spec], log, cwd=REPO):
        raise RuntimeError("pip install -e failed")
    if job.get("pip"):
        if sh([sys.executable, "-m", "pip", "install", "-q", *job["pip"]], log):
            raise RuntimeError("pip install of extra packages failed")


def run_job(path: Path) -> None:
    job = json.loads(path.read_text(encoding="utf-8"))
    jid = job.get("id") or path.stem
    running = DIRS["running"] / path.name
    shutil.move(str(path), running)
    out_dir = DIRS["results"] / jid
    out_dir.mkdir(parents=True, exist_ok=True)
    status = {"id": jid, "cmd": job.get("cmd"), "ref": job.get("ref", "main"), "gpu": gpu_name(), "started": now()}
    write_json(out_dir / "status.json", {**status, "state": "running"})
    heartbeat("running", jid)
    t0 = time.time()
    with open(out_dir / "log.txt", "w", encoding="utf-8") as log:
        try:
            prepare(job, log)
            commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                    capture_output=True, text=True).stdout.strip()
            status["commit"] = commit
            env = {**os.environ, **{k: str(v) for k, v in job.get("env", {}).items()},
                   "ARCHEXSIM_RESULT_DIR": str(out_dir), "PYTHONUNBUFFERED": "1"}
            log.write(f"\n=== {now()} run: {job['cmd']}\n")
            log.flush()
            argv = shlex.split(job["cmd"])
            if argv and argv[0] in ("python", "python3"):
                argv[0] = sys.executable  # same interpreter (and packages) as the runner
            proc = subprocess.run(argv, cwd=REPO, env=env, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=job.get("timeout_s"))
            status["exit_code"] = proc.returncode
            state = "done" if proc.returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            status["error"] = f"timeout after {job.get('timeout_s')} s"
            state = "failed"
        except Exception as e:  # report and keep the runner alive
            status["error"] = f"{type(e).__name__}: {e}"
            state = "failed"
    status |= {"state": state, "finished": now(), "duration_s": round(time.time() - t0, 1)}
    write_json(out_dir / "status.json", status)
    shutil.move(str(running), DIRS[state] / path.name)


def main() -> None:
    for d in DIRS.values():
        d.mkdir(parents=True, exist_ok=True)
    print(f"runner watching {DIRS['jobs']} (poll {POLL_S}s)", flush=True)
    idle_since = time.time()
    while True:
        if (RUNNER_DIR / "STOP").exists():
            heartbeat("stopped")
            print("STOP file found, exiting", flush=True)
            return
        jobs = sorted(DIRS["jobs"].glob("*.json"))
        if jobs:
            print(f"{now()} job {jobs[0].name}", flush=True)
            run_job(jobs[0])
            print(f"{now()} finished {jobs[0].name}", flush=True)
            idle_since = time.time()
            continue
        heartbeat("idle")
        if IDLE_EXIT_S and time.time() - idle_since > IDLE_EXIT_S:
            print("idle timeout, exiting", flush=True)
            return
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
