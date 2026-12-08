#!/usr/bin/env bash
# Group C GPU queue (run sequentially): C3 → C6 → C5/C2/C1 (c_run.py). C8 is run separately once FruitNet has been downloaded.
set -u
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
PY=../.venv/Scripts/python.exe
LOG=../outputs/c_log.txt
$PY c3_foundation_models.py >> $LOG 2>&1
$PY c6_sar_shot.py >> $LOG 2>&1
$PY c_run.py >> $LOG 2>&1
echo "GROUP C QUEUE FINISHED" >> $LOG
