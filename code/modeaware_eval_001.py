from modeaware_001 import ModeAware
import gate_repeat_001 as protocol
from gate_repeat_001 import *
if __name__=='__main__':
    base=OUT.parent/'modeaware_001';latest=OUT.parent/'modeaware_002';dst=OUT.parent/'modeaware_002'/'test_eval.json';src=OUT.parent/'ceiling_joint_005/best.pt'
    protocol.m,protocol.h=f.accelerated(1);protocol.m.eval().requires_grad_(False);protocol.h.load_state_dict(load(src)['head']);protocol.h.eval().requires_grad_(False)
    t=data('test',1000);tp=cache(t);scores={}
    for s in (292,293,294):
        p=(latest if s in (292,293) else base)/f'seed_{s}'/'best.pt';net=ModeAware().cuda();net.load_state_dict(load(p));scores[str(s)]=score(net,tp,t);print(s,scores[str(s)],flush=True)
    obj=dict(scores=scores,mean=[sum(v[i] for v in scores.values())/3 for i in range(2)],source_summary=digest(latest/'summary.json'))
    dst.write_text(json.dumps(obj,indent=2));print(obj,flush=True)
