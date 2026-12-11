import sys, numpy as np, json
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *; from impl import *; from eval_impl_read import report
rows=[json.loads(l) for l in open(WORK+'/qwen_yes.jsonl')]
S={r['img']:np.array(r['s']) for r in rows if r['f']=='F1'}
res={'qwen sub1-5':report('qwen sub',{i:S[i][1:6] for i in S},list(range(5))),
     'qwen crit+sub':report('qwen all6',{i:S[i][0:6] for i in S},list(range(6))),
     'qwen sub2,3 (base qs)':report('qwen base',{i:S[i][[2,3]] for i in S},[0,1])}
json.dump(res,open(WORK+'/res_impl_qwen.json','w'),indent=1)
