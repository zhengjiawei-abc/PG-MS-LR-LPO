"""Reload and time V10 variants on the same GPU inputs, paired round-robin."""
from compact_v10 import (torch,nn,json,statistics,OUT,balanced,Single,FastExpert,validate,devdata,prediction,digest,SOURCE)

def build(mode):
    m,h=balanced()
    if mode in ('single','both'):
        h=Single(h);h.load_state_dict(torch.load(OUT/'single.pt',map_location='cpu',weights_only=True));h.eval()
    if mode in ('eight','both'):
        for i,state in enumerate(torch.load(OUT/'experts.pt',map_location='cpu',weights_only=True)):
            layer=FastExpert(nn.Sequential(nn.Conv2d(3,8,1),nn.SiLU(),nn.Conv2d(8,1,7,padding=3)).cuda())
            layer.load_state_dict(state);m.grid_output_physics_refiner_experts[i]=layer.eval()
    return m,h

@torch.inference_mode()
def main():
    log=json.loads((OUT/'train.json').read_text());assert digest(SOURCE)==log['source']
    dev=devdata();x=dev[1][:64,:,0].contiguous();modes=['v9','single','eight','both']
    nets={k:build(k) for k in modes};report={}
    for k,(m,h) in nets.items():
        report[k]=dict(**validate(m,h,dev),times=[]);print(k,report[k],flush=True)
    assert abs(report['single']['l2']-min(x['l2'] for x in log['rows']))<1e-6
    for rep in range(8):
        for j in range(len(modes)):
            k=modes[(j+rep)%len(modes)];m,h=nets[k]
            for _ in range(3):prediction(m,h,x,1)
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(8):prediction(m,h,x,1)
            b.record();b.synchronize();report[k]['times'].append(a.elapsed_time(b)/8)
    for k,r in report.items():
        r['ms']=statistics.median(r['times']);print(k,r['ms'],[100*(r[v]/report['v9'][v]-1) for v in ('ms','l2','pde')])
    (OUT/'replay.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
