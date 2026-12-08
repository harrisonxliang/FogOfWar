#!/bin/bash
# v16 test chain: replay (v14, v16, each twice) then 300 games v16 vs v14 at 180+2.
set -u
R=/home/mrpotato/classes/6.7980/FogOfWar
cd $R/reports/v15
echo "replay start $(date)"
ARMS=v14,v16,v14_2,v16_2 OUT=$R/reports/v16/sweep_v16.jsonl $R/.venv/bin/python sweep_v15.py 7 > $R/reports/v16/sweep_v16.log 2>&1
echo "replay done $(date) rc=$?"
$R/.venv/bin/python grade_v15.py $R/reports/v16/sweep_v16.jsonl > $R/reports/v16/replay_grade.txt 2>&1
cat $R/reports/v16/replay_grade.txt
cd $R
echo "match start $(date)"
mkdir -p $R/reports/v16/match
$R/.venv/bin/python bot/match_ab.py --games 300 --jobs 7 --a-cfg safety_first=1.0 --base-time 180 --increment 2 --out $R/reports/v16/match > $R/reports/v16/match.log 2>&1
echo "match done $(date) rc=$?"
tail -3 $R/reports/v16/match.log
