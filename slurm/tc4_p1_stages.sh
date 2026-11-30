#!/bin/bash
# TC4 P1 stage block (report/tc4/plan.md section 7), run by slurm/tc4_p1.slurm from the repo root. PY = interpreter.
# Exit status 0 only if every stage succeeded. A partial pilot still allows selection of the learners whose pilots
# finished (selector rc 1); a failed selector (rc >= 2) or a missing list skips the main stage. Any previous main
# list is moved aside before selection, so a failed selector can never leave a stale list to be run.
set -u
PY="${PY:-python}"
LIST=configs/jobs/tc4/main.txt
status=0
"$PY" -m l2s.run_tc4 --jobs configs/jobs/tc4/pilot.txt --device cuda; rc=$?
echo "pilot rc=$rc $(date -u +%FT%TZ)"; [ "$rc" -ne 0 ] && status=1
[ -f "$LIST" ] && mv -f "$LIST" "$LIST.prev"
"$PY" scripts/tc4_jobs.py select; rc=$?
echo "select rc=$rc"
if [ "$rc" -le 1 ] && [ -f "$LIST" ]; then
    [ "$rc" -eq 1 ] && status=1
    "$PY" -m l2s.run_tc4 --jobs "$LIST" --device cuda; rc=$?
    echo "main rc=$rc $(date -u +%FT%TZ)"; [ "$rc" -ne 0 ] && status=1
else
    echo "main skipped: selection rc=$rc, list present: $([ -f "$LIST" ] && echo yes || echo no)"; status=1
fi
"$PY" scripts/tc4_analysis.py; rc=$?
echo "analysis rc=$rc end $(date -u +%FT%TZ)"; [ "$rc" -ne 0 ] && status=1
echo "TC4 P1 stages exit status=$status"
exit "$status"
