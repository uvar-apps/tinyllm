#!/usr/bin/env bash
# Runs one job at a time on this machine: tests, checks, builds, benchmarks, servers, anything that loads a model,
# GPU or CPU alike. On Strix Halo the CPU and the GPU share one memory pool and its bandwidth, so a "CPU-only" job
# slows a GPU job, competes for memory with a 60-90 GB model, and makes any timing meaningless.
#
#   tools/guard.sh LOG -- command args...
#   tools/guard.sh out/cpu.log -- uv run pytest
#   FLOOR_GIB=10 tools/guard.sh out/serve.log -- uv run ugollm serve Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
#
# - One guarded job at a time: each holds an exclusive lock for its whole run, and a second one waits for it (up to
#   LOCK_WAIT seconds, default 3000), then exits 3 without running. A guard inside a guarded job (a script run under
#   this one that calls it again) takes no lock of its own.
# - It refuses to start (exit 3) while a process of this user holds /dev/kfd or a podman or docker container runs:
#   someone's server or another engine is on the GPU. GUARD_IGNORE_CONTAINERS=1 skips the container check on a
#   machine whose containers never use the GPU.
# - A server under the guard holds the lock for its whole run: a client of it (a benchmark) runs outside the guard,
#   and nothing else runs meanwhile. The job's pid is printed at its start; `kill -TERM PID` stops it.
# - The job runs in its own session, as the kernel's first choice to kill when memory runs out (oom_score_adj
#   1000). A watchdog kills its whole process group when MemAvailable drops under FLOOR_GIB (default 8): GPU memory
#   does not count in a process's RSS here, so without it the kernel may kill the desktop session first.
# - Output goes to LOG; the start, the exit code and the lowest MemAvailable seen are printed and appended to it.
set -u
FLOOR_GIB=${FLOOR_GIB:-8}
LOCK=${UGOLLM_JOB_LOCK:-${XDG_RUNTIME_DIR:-/tmp}/ugollm-job.lock}
if [ $# -lt 2 ]; then
  echo "usage: $0 LOG -- command args..." >&2
  exit 2
fi
log=$1
shift
[ "$1" = "--" ] && shift
mkdir -p "$(dirname "$log")"
gib() { awk -v k="$1" '$1 == k":" {printf "%.1f", $2 / 1048576}' /proc/meminfo; }

if [ -z "${GUARD_LOCK_HELD:-}" ]; then
  exec 9>>"$LOCK"
  if ! flock -n 9; then
    echo "$(date +%T) another guarded job is running ($(cat "$LOCK.owner" 2>/dev/null)); waiting for it"
    if ! flock -w "${LOCK_WAIT:-3000}" 9; then
      echo "$(date +%T) still running after ${LOCK_WAIT:-3000} s: not started"
      exit 3
    fi
  fi
  echo "pid $$ since $(date +%T): $*" | cut -c1-300 > "$LOCK.owner"
fi
export GUARD_LOCK_HELD=1

for engine in podman docker; do
  [ -n "${GUARD_IGNORE_CONTAINERS:-}" ] && break
  if command -v "$engine" > /dev/null && [ -n "$("$engine" ps -q 2> /dev/null)" ]; then
    echo "a $engine container is running: not started"
    exit 3
  fi
done
for proc in /proc/[0-9]*; do
  if ls -l "$proc/fd" 2> /dev/null | grep -q /dev/kfd; then
    echo "the GPU is open in $(basename "$proc"): $(tr '\0' ' ' < "$proc/cmdline" | cut -c1-150); not started"
    exit 3
  fi
done

echo "$(date +%T) start: $*; available $(gib MemAvailable) GiB" | tee "$log"
if command -v choom > /dev/null; then
  setsid choom -n 1000 -- "$@" >> "$log" 2>&1 9>&- &
else
  setsid "$@" >> "$log" 2>&1 9>&- &
fi
pid=$!
echo "$(date +%T) job pid $pid (kill -TERM $pid stops it)" | tee -a "$log"
trap 'kill -9 -- -$pid 2> /dev/null' EXIT TERM INT
low=999
while kill -0 "$pid" 2> /dev/null; do
  avail=$(gib MemAvailable)
  if awk -v a="$avail" -v f="$FLOOR_GIB" 'BEGIN {exit !(a < f)}'; then
    kill -9 -- -"$pid"
    echo "$(date +%T) KILLED by the watchdog at $avail GiB available (floor $FLOOR_GIB)" | tee -a "$log"
    break
  fi
  awk -v a="$avail" -v l="$low" 'BEGIN {exit !(a < l)}' && low=$avail
  sleep 0.5
done
wait "$pid"
rc=$?
echo "$(date +%T) exit $rc; lowest available $low GiB" | tee -a "$log"
exit $rc
