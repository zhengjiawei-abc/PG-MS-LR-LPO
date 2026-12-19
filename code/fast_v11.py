"""Full-grid acceleration for known homogeneous batches. No weight updates."""
from temporal_v11 import (torch,nn,F,types,statistics,json,OUT,make,devdata,load_v10,NU,validate,prediction,normalized_pde_feature_channels)
from guided_full_burgers import features,PHYS,normalized_residual_map
from burgers_common import count_parameters

def last(self,x):
    z=self.norm(x).to(dtype=torch.float16,memory_format=torch.channels_last)
    for layer in self.body:z=layer(z)
    return F.conv2d(x,self.skip_w,self.combined_bias)+F.conv2d(z.float(),self.fused_w)

def direct(self,field,viscosity=None):
    c=normalized_pde_feature_channels(field,self.cfg.grid_physics_equation,self.cfg.grid_physics_beta)
    return field+self.grid_output_physics_refiner_experts[self.group](c).squeeze(1)

@torch.no_grad()
def accelerated(i):
    m,h=load_v10();d=m.grid_decoder;b=d.blocks[-1]
    proj=b.body[-1];w=d.head.weight.flatten(1);v=proj.weight.float().flatten(1)
    b.register_buffer('skip_w',d.head.weight.detach())
    b.register_buffer('combined_bias',d.head.bias+w@proj.bias.float())
    b.register_buffer('fused_w',(w@v)[:,:,None,None])
    b.body=b.body[:-1];b.forward=types.MethodType(last,b);d.head=nn.Identity()
    m.group=i;m._apply_output_physics_refiner=types.MethodType(direct,m)
    return m,h

class Runner:
    @torch.no_grad()
    def __init__(self,i,graph=False):
        if i not in (0,1):raise ValueError('0=Nu0.01; 1=Nu0.1')
        self.i=i;self.m,self.h=accelerated(i);self.graph=None
        if graph:
            self.buf=torch.zeros(64,256,device='cuda')
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(4):self.call(self.buf)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):self.out=self.call(self.buf)
    def call(self,x):return prediction(self.m,self.h,x,self.i)
    @torch.inference_mode()
    def __call__(self,x):
        if self.graph is None or x.shape!=(64,256):return self.call(x)
        self.buf.copy_(x);self.graph.replay();return self.out.clone()

@torch.inference_mode()
def check(fn,ys,i):
    parts=[]
    for y in ys.split(64):
        q=fn(y[:,:,0]);assert torch.equal(q[:,:,0],y[:,:,0]) and torch.isfinite(q).all()
        err=(q-y).flatten(1).norm(dim=1)/y.flatten(1).norm(dim=1).clamp_min(1e-8)
        r=normalized_residual_map(q,PHYS[i])[0].mean((1,2))
        parts.append(torch.stack([err,r],1))
    a=torch.cat(parts).mean(0);return [a[0].item(),a[1].sqrt().item()]

@torch.inference_mode()
def main():
    dev=devdata();r={};nets={};x=dev[1][:64,:,0].contiguous()
    for k in ('v10','51','33','fused','graph'):
        if k in ('v10','51','33'):
            m,h=load_v10() if k=='v10' else make(int(k),OUT/'decoder.pt' if k=='51' else None)
            row=validate(m,h,dev);fn=lambda x,m=m,h=h:prediction(m,h,x,1)
        else:
            vals=[]
            for i in [0,1]:
                fn=Runner(i,k=='graph');vals.append(check(fn,dev[i],i))
            row=dict(by_nu=vals,l2=sum(v[0] for v in vals)/2,pde=sum(v[1] for v in vals)/2)
        row['times']=[];r[k]=row;nets[k]=fn;print(k,row,flush=True)
        (OUT/'results.json').write_text(json.dumps(r,indent=2))
    for rep in range(5):
        for j in range(len(nets)):
            k=list(nets)[(j+rep)%len(nets)];fn=nets[k]
            for _ in range(3):fn(x)
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(10):fn(x)
            b.record();b.synchronize();r[k]['times'].append(a.elapsed_time(b)/10)
    for k,v in r.items():v['ms']=statistics.median(v['times']);print(k,v['ms'])
    (OUT/'results.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':main()

