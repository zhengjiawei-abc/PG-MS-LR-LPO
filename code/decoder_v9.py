"""Inference-only V8 decoder reordering. No changes to training checkpoints."""
import torch,json,statistics,types
from torch.nn import functional as F
from latent_v8 import build,OUT,forward,data,DATA_01_FULL,DATA_001,metrics,score,digest,NU
from profile_v9 import profile
from burgers_common import NX,NT
SOURCE=OUT/'diffusion.pt'
DEST=OUT.parent/'decoder_v9_281'

def decode(self,trajectory,context,skip_features=None):
    ctx=self.context_proj(context).transpose(1,2)
    ctx=F.interpolate(ctx,size=trajectory.size(2),mode='linear',align_corners=False)
    # The 1x1 projection commutes with bilinear interpolation; broadcast position once.
    latent=trajectory+ctx.unsqueeze(-1)
    state=F.conv2d(latent,self.latent_weight,self.input_proj.bias)
    state=F.interpolate(state,size=(self.length,NT),mode='bilinear',align_corners=False)
    state=state+self.position
    if self.fast:state=state.to(dtype=torch.float16,memory_format=torch.channels_last)
    for block in self.blocks:state=block(state)
    field=self.head(state.float())
    field=F.interpolate(field,size=(NX,NT),mode='bilinear',align_corners=False).squeeze(1)
    if skip_features is None:return field
    scales=[skip_features,F.adaptive_avg_pool1d(skip_features,NX//2),F.adaptive_avg_pool1d(skip_features,NX//4)]
    maps=[F.interpolate(proj(v),size=NX,mode='linear',align_corners=False) for proj,v in zip(self.skip_projs,scales)]
    gates=torch.sigmoid(self.skip_gate(context.mean(1))).view(len(context),3,NT)
    return field+sum(v.unsqueeze(-1)*gates[:,j].view(len(context),1,1,NT) for j,v in enumerate(maps)).squeeze(1)

class FastExpert(torch.nn.Module):
    def __init__(self,layer):
        super().__init__();self.layer=layer.half().to(memory_format=torch.channels_last)
    def forward(self,x):
        return self.layer(x.to(dtype=torch.float16,memory_format=torch.channels_last)).float()

@torch.no_grad()
def make(mode):
    if mode not in ('base','reorder','fast','full','expert'):raise ValueError(mode)
    m,h=build('diffusion',SOURCE)
    if mode=='base':return m,h
    d=m.grid_decoder;c=d.context_proj.out_features
    pos=d.x_proj(d.x_features).T[None,:,:,None]+d.t_proj(d.t_features).T[None,:,None,:]
    d.register_buffer('position',F.conv2d(pos,d.input_proj.weight[:,c:].contiguous()),persistent=False)
    d.register_buffer('latent_weight',d.input_proj.weight[:,:c].contiguous(),persistent=False)
    d.fast=mode in ('fast','full')
    if d.fast:d.blocks.half().to(memory_format=torch.channels_last)
    d.forward=types.MethodType(decode,d)
    if mode in ('full','expert'):
        experts=m.grid_output_physics_refiner_experts
        for i in range(len(experts)):experts[i]=FastExpert(experts[i])
    return m,h

@torch.inference_mode()
def main():
    DEST.mkdir(exist_ok=False)
    dev=data(DATA_01_FULL/'dev.cache.npy',1000);low=data(DATA_001/'burgers_nu0.01_dev.cache.npy',1000)
    x=dev[:64,:,0].contiguous();modes=['base','reorder','fast','full','expert']
    nets={mode:make(mode) for mode in modes};report={'sha':digest(SOURCE),'gpu':torch.cuda.get_device_name(),'runs':{}}
    m,h=nets['base'];args=m.encode_with_skips(x,x.new_full((len(x),),.1))
    ctx,tr,skip=args
    def fn(mode,part):
        m,h=nets[mode]
        if part=='decoder':return m.grid_decoder(tr,ctx,skip)
        return forward(m,h,x,1)
    for mode,(m,h) in nets.items():
        row=dict(high=metrics(m,h,dev),low=score(m,h,low,0),decoder=[],total=[])
        report['runs'][mode]=row
        print(mode,row,flush=True)
        (DEST/'results.json').write_text(json.dumps(report,indent=2))
    for part in ('decoder','total'):
        for rep in range(5):
            for k in range(len(modes)):
                mode=modes[(k+rep)%len(modes)]
                for _ in range(3):fn(mode,part)
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(6):fn(mode,part)
                b.record();b.synchronize();report['runs'][mode][part].append(a.elapsed_time(b)/6)
        for mode,row in report['runs'].items():
            row[part+'_ms']=statistics.median(row[part]);print(mode,part,row[part+'_ms'],flush=True)
        (DEST/'results.json').write_text(json.dumps(report,indent=2))
    for mode in ('base','full'):
        report['runs'][mode]['layers']=profile(*nets[mode],x)
    assert digest(SOURCE)==report['sha']
    (DEST/'results.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
