"""Run all five certificates from this directory, stopping on failure."""
import subprocess, sys
from pathlib import Path
base=Path(__file__).resolve().parent
logs=base/'logs'; logs.mkdir(exist_ok=True)
for name in ['keller_two_coordinate_complete','keller_three_coordinate_search','keller_three_equal_weight_test','keller_rank_one_obstruction','keller_last_three']:
    print('Running',name,flush=True)
    with (logs/(name+'.log')).open('w',encoding='utf-8') as f:
        subprocess.run([sys.executable,str(base/(name+'.py'))],cwd=base,stdout=f,stderr=subprocess.STDOUT,check=True)
    print('PASS:',name,flush=True)
print('All 18 + 153 + 816 coordinate supports classified.')
