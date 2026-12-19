"""V11: temporal subpixel decoder. The full skip path stays at 101 samples."""
import torch,types,json,math,statistics
from torch import nn
from torch.nn import functional as F
from compact_v10 import (OUT as V10,devdata,validate,prediction,NU,DATA_001,DATA_01_FULL,load_cache,gather_fields,digest,SOURCE)
from infer_v10 import load_v10
from pde_residual_1d import normalized_pde_feature_channels
OUT=V10.parent/'temporal_v11_281'

def decode(self,trajectory,context,skip_features=None):
    ctx=F.interpolate(self.context_proj(context).transpose(1,2),size=trajectory.size(2),mode='linear',align_corners=False)
    x=F.conv2d(trajectory+ctx.unsqueeze(-1),self.latent_weight,self.input_proj.bias)
    x=F.interpolate(x,size=(self.length,101),mode='bilinear',align_corners=False)
    x=x.index_select(-1,self.idx)+self.position.index_select(-1,self.idx)
    for block in self.blocks:x=block(x)
    z=self.head(x)
    if self.idx.numel()==51:
        field=z.permute(0,2,3,1).flatten(2)[:,:,:101]
    else:
        field=F.interpolate(z[:,0],size=101,mode='linear',align_corners=True)
    field=F.interpolate(field.transpose(1,2),size=256,mode='linear',align_corners=False).transpose(1,2)
    if skip_features is None:return field
    gates=self.skip_gate(context.mean(1)).sigmoid().view(len(x),3,101)
    for j,proj in enumerate(self.skip_projs):
        s=F.adaptive_avg_pool1d(skip_features,256//2**j) if j else skip_features
        field=field+F.interpolate(proj(s),size=256,mode='linear',align_corners=False).transpose(1,2)*gates[:,j:j+1]
    return field

def make(n,ck=None):
    m,h=load_v10();d=m.grid_decoder
    d.register_buffer('idx',torch.linspace(0,100,n,device='cuda').round().long())
    if n==51:
        head=nn.Conv2d(48,2,1,device='cuda')
        with torch.no_grad():head.weight.copy_(d.head.weight.expand_as(head.weight));head.bias.copy_(d.head.bias.expand(2))
        d.head=head
    d.forward=types.MethodType(decode,d)
    if ck:d.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
    return m,h

@torch.no_grad()
def cache(teacher):
    d=teacher.grid_decoder;sets=[]
    for i,path in enumerate((DATA_001/'burgers_nu0.01_train_000.cache.npy',DATA_01_FULL/'train.cache.npy')):
        arr=load_cache(path,8000);ids=torch.randperm(8000,generator=torch.Generator().manual_seed(1911))[:512].sort().values
        buf=[]
        def save(mod,args,out):buf.append((*args,out))
        hook=d.register_forward_hook(save)
        for idx in ids.split(32):
            x=gather_fields(arr,idx).cuda()[:,:,0,0]
            teacher.forward_grid(x,x.new_full((len(x),),(NU,.1)[i]))
        hook.remove();sets.append([torch.cat(v) for v in zip(*buf)])
    return sets

def main():
    OUT.mkdir(exist_ok=False);torch.manual_seed(1911)
    dev=devdata();t,h=load_v10();r={'source':digest(SOURCE),'v10':validate(t,h,dev),'rows':[]};print('baseline',r,flush=True)
    r['33']=validate(*make(33),dev);print('33',r['33'],flush=True)
    sets=cache(t);m,h=make(51);d=m.grid_decoder
    # Keep FP32 master parameters; autocast only the convolutional paths.
    d.blocks.float().requires_grad_(True);d.head.requires_grad_(True)
    def body(self,x):
        z=self.norm(x).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda',dtype=torch.float16):v=self.body(z)
        return x+v.float()
    for b in d.blocks:b.forward=types.MethodType(body,b)
    opt=torch.optim.AdamW([dict(params=d.blocks.parameters(),lr=5e-5),dict(params=d.head.parameters(),lr=.0002)],weight_decay=0)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,400)
    best=float('inf');stale=0
    for step in range(401):
        if step:
            opt.zero_grad()
            for dataset in sets:
                idx=torch.randint(512,(8,),device='cuda');a,b,c,y=[z.index_select(0,idx) for z in dataset]
                q=d(a,b,c);err=q-y
                loss=(err.square().mean((1,2))/y.square().mean((1,2)).clamp_min(1e-6)).mean()
                (.5*loss).backward()
            torch.nn.utils.clip_grad_norm_(d.parameters(),1.);opt.step();sch.step()
        if step%50:continue
        row=dict(step=step,**validate(m,h,dev));print('51',row,flush=True);r['rows'].append(row)
        if row['l2']<best:
            best,stale=row['l2'],0;torch.save(d.state_dict(),OUT/'decoder.pt')
        else:stale+=1
        (OUT/'train.json').write_text(json.dumps(r,indent=2))
        if stale>=2:break
if __name__=='__main__':main()
