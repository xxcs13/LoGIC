# PE frame-retrieval attribution (0-GPU paired analysis)

Deployed dump: /share/LoGIC/eval/exp/videomme_own_baseline_qwen25vl_2026-07-18/qwenvl25_7b/videomme/output.json (raw n=2700, dupes dropped=0, unique=2700)
Uniform dump : /share/LoGIC/eval/exp/videomme_own_baseline_only_qwen25vl_2026-07-19/qwenvl25_7b/videomme/output.json (raw n=2700, dupes dropped=0, unique=2700)
Paired common keys: 2700

PE-routed rows (pe_diag != null) in deployed: 912
  by task_type: {'medium': 12, 'long': 900}
  operator-silent (override_by null) subset: 910
  operator-active (override_by set) subset:  2 (override_by values: {'event_order': 2})
Non-PE rows (pe_diag == null): 1788  by task_type: {'short': 900, 'medium': 888}

## 1. Stack-on-long attribution: deployed.pred vs uniform.pred, PE-routed rows
(Arms differ by the WHOLE stack: retrieval + decode + operators. Not retrieval-isolated.)
### All PE-routed rows (n=912)
n=912  a_acc=67.11%  b_acc=70.07%  delta=+2.96pp
both_right=563  both_wrong=224  fix=76  break=49  net=+27  McNemar p=0.01968

### PE-routed rows, task_type=long (n=900)
n=900  a_acc=66.89%  b_acc=69.89%  delta=+3.00pp
both_right=554  both_wrong=223  fix=75  break=48  net=+27  McNemar p=0.01869
### PE-routed rows, task_type=medium (n=12)
n=12  a_acc=83.33%  b_acc=83.33%  delta=+0.00pp
both_right=9  both_wrong=1  fix=1  break=1  net=+0  McNemar p=1

## 2. Operator-silent PE rows: deployed.pred vs uniform.pred (removes operator effects)
(Remaining delta = retrieval + decode, operators excluded.)
### Operator-silent PE rows (n=910)
n=910  a_acc=67.14%  b_acc=70.11%  delta=+2.97pp
both_right=562  both_wrong=223  fix=76  break=49  net=+27  McNemar p=0.01968
### [for reference] Operator-ACTIVE PE rows excluded above (n=2)
n=2  a_acc=50.00%  b_acc=50.00%  delta=+0.00pp
both_right=1  both_wrong=1  fix=0  break=0  net=+0  McNemar p=nan

## 3. Retrieval-only isolation: uniform.pred vs deployed.pred_base, operator-silent PE rows
(pred_base = deployed arm's pre-operator, post-decode parsed holistic answer;
 both sides are single holistic answers differing ONLY in fed frames -> retrieval-only delta.)
### Operator-silent PE rows, retrieval-only (n=910)
n=910  a_acc=67.14%  b_acc=69.23%  delta=+2.09pp
both_right=568  both_wrong=237  fix=62  break=43  net=+19  McNemar p=0.07849

By task_type:
###   task_type=long (n=898)
n=898  a_acc=66.93%  b_acc=69.04%  delta=+2.12pp
both_right=559  both_wrong=236  fix=61  break=42  net=+19  McNemar p=0.07562
###   task_type=medium (n=12)
n=12  a_acc=83.33%  b_acc=83.33%  delta=+0.00pp
both_right=9  both_wrong=1  fix=1  break=1  net=+0  McNemar p=1

By duration decile (operator-silent PE rows, all task_type=long/medium mixed):
###   duration in [1046, 1980) s (n=180)
n=180  a_acc=65.00%  b_acc=67.78%  delta=+2.78pp
both_right=106  both_wrong=47  fix=16  break=11  net=+5  McNemar p=0.4421
###   duration in [1980, 2238) s (n=182)
n=182  a_acc=68.13%  b_acc=72.53%  delta=+4.40pp
both_right=119  both_wrong=45  fix=13  break=5  net=+8  McNemar p=0.09625
###   duration in [2238, 2558) s (n=182)
n=182  a_acc=64.29%  b_acc=67.03%  delta=+2.75pp
both_right=107  both_wrong=50  fix=15  break=10  net=+5  McNemar p=0.4244
###   duration in [2558, 2882) s (n=183)
n=183  a_acc=71.58%  b_acc=73.22%  delta=+1.64pp
both_right=124  both_wrong=42  fix=10  break=7  net=+3  McNemar p=0.6291
###   duration in [2882, 3581) s (n=183)
n=183  a_acc=66.67%  b_acc=65.57%  delta=-1.09pp
both_right=112  both_wrong=53  fix=8  break=10  net=-2  McNemar p=0.8145

## 4. Context / no-retrieval control: non-PE rows (short/medium), deployed.pred vs uniform.pred
(Frame selection is uniform-450 on BOTH arms here; remaining delta is decode+operators only, not retrieval.)
### All non-PE rows (n=1788)
n=1788  a_acc=76.12%  b_acc=76.62%  delta=+0.50pp
both_right=1339  both_wrong=396  fix=31  break=22  net=+9  McNemar p=0.2717
### Non-PE rows, task_type=short (n=900)
n=900  a_acc=79.00%  b_acc=79.11%  delta=+0.11pp
both_right=700  both_wrong=177  fix=12  break=11  net=+1  McNemar p=1
### Non-PE rows, task_type=medium (n=888)
n=888  a_acc=73.20%  b_acc=74.10%  delta=+0.90pp
both_right=639  both_wrong=219  fix=19  break=11  net=+8  McNemar p=0.2005


## Summary (factual, no design proposals)

On the 912 PE-routed rows, the deployed arm (full stack) beats pure-uniform by +2.96pp (67.11%→70.07%, net +27 fix−break, McNemar p=0.020) — this is the whole-stack (retrieval+decode+operator) delta, not retrieval-isolated, since operators fire on only 2 of these rows. Restricting to the 910 operator-silent PE rows and holding the same uniform reference, isolating retrieval alone (uniform.pred vs deployed.pred_base, i.e. two single holistic answers differing only in fed frames) yields +2.09pp (67.14%→69.23%, net +19, McNemar p=0.078, not significant at 0.05) — retrieval accounts for ~19 of the ~27 net fixes (≈70%) in the operator-silent total. The remaining marginal contribution from decode on top of retrieval, read directly off the same row set (post-decode pred 70.11% minus pre-decode pred_base 69.23%), is +0.88pp, and operators contribute a measured net of 0 (2 rows, 1 unchanged, 1 unchanged) — so on this dump, retrieval is the majority driver of the PE-routed gain and decode is a smaller secondary contributor. The no-retrieval control (1788 non-PE rows, identical uniform-450 frames in both arms) shows only +0.50pp (net +9, McNemar p=0.272, not significant), roughly a sixth of the PE-routed whole-stack delta, indicating decode+operators alone move accuracy much less than they do when retrieval has also changed the fed frames. The retrieval-only delta is not uniform across duration deciles within PE-routed rows (range +4.40pp to −1.09pp across five bins of ~180-183 rows each, all individually non-significant, McNemar p 0.09–0.81), so the aggregate +2.09pp is not being driven by one narrow duration band, though no single decile reaches significance at this sample size.
