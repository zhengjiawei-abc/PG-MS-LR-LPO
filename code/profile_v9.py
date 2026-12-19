import torch,json,statistics
from latent_v8 import build,OUT,forward,data,DATA_01_FULL
@torch.inference_mode()
def profile(m,h,x):
    f=lambda:forward(m,h,x,1)
    for _ in range(5):f()
    stamps={};handles=[];saved=[]
    def wrap(obj,key,name):
        orig=getattr(obj,key);saved.append((obj,key,orig))
        def timed(*args,**kw):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record();y=orig(*args,**kw);b.record();stamps.setdefault(name,[]).append((a,b));return y
        setattr(obj,key,timed)
    for obj,key,name in [(m,'forward_grid','backbone'),(m.context,'forward_with_features','context'),(m.dynamics,'rollout','latent'),(m,'_apply_output_physics_refiner','expert'),(h,'forward','fm_call')]:wrap(obj,key,name)
    for key,layer in m.grid_decoder.named_modules():
        if not key or key.startswith('blocks.') or key in ('input_proj','head','skip_gate','context_proj'):
            wrap(layer,'forward','decoder.'+key)
    values=[]
    for _ in range(9):
        stamps.clear(); a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();f();b.record();b.synchronize()
        values.append(dict(total=a.elapsed_time(b),**{k:sum(l.elapsed_time(r) for l,r in pairs) for k,pairs in stamps.items()}))
    for obj,key,orig in saved:setattr(obj,key,orig)
    return {k:statistics.median(v[k] for v in values) for k in values[0]}
if __name__=='__main__':
    m,h=build('diffusion',OUT/'diffusion.pt');print(m.grid_decoder,flush=True)
    x=data(DATA_01_FULL/'dev.cache.npy',64)[:,:,0].contiguous()
    report=profile(m,h,x);print(report);(OUT.parent/'v9_before.json').write_text(json.dumps(report,indent=2))
