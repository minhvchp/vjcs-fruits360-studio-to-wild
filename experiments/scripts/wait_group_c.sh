#!/usr/bin/env bash
# Wait until the Group C queue finishes or a NEW error appears (the log already holds 1 Traceback from the first C3 attempt, which ran out of RAM).
L=../outputs/c_log.txt
n0=$(grep -c "Traceback" "$L")
until grep -q "GROUP C QUEUE FINISHED" "$L" || [ "$(grep -c Traceback "$L")" -gt "$n0" ]; do sleep 60; done
grep -v -i "symlink\|developer\|warn" "$L" | grep -A12 "Traceback" | tail -16
grep "QUEUE FINISHED\|COMPLETE" "$L"
