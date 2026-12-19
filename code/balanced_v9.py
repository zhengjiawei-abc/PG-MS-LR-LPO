"""Keep the residual stream in FP32; use FP16 only in convolution paths."""
import torch,types,statistics,json
from decoder_v9 import make,DEST,SOURCE,forward,metrics,score,data,DATA_01_FULL,DATA_001,digest

def residual(self,x):
    z=self.norm(x).to(dtype=torch.float16,memory_format=torch.channels_last)
    return x+self.body(z).float()

def balanced():
    m,h=make('expert')
    for block in m.grid_decoder.blocks:
        block.body.half().to(memory_format=torch.channels_last)
        block.forward=types.MethodType(residual,block)
    return m,h

@torch.inference_mode()
def main():
    dev=data(DATA_01_FULL/'dev.cache.npy',1000);low=data(DATA_001/'burgers_nu0.01_dev.cache.npy',1000)
    x=dev[:64,:,0].contiguous();nets={'base':make('base'),'balanced':balanced(),'full':make('full')}
    report={}
    for k,(m,h) in nets.items():
        report[k]=dict(high=metrics(m,h,dev),low=score(m,h,low,0),ms=[])
        print(k,report[k],flush=True)
    keys=list(nets)
    for r in range(9):
        for k in keys[r%3:]+keys[:r%3]:
            m,h=nets[k]
            for _ in range(3):forward(m,h,x,1)
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(8):forward(m,h,x,1)
            b.record();b.synchronize();report[k]['ms'].append(a.elapsed_time(b)/8)
    for k,v in report.items():
        v['median']=statistics.median(v['ms']);print(k,v['median'],flush=True)
    assert digest(SOURCE)==json.loads((DEST/'results.json').read_text())['sha']
    (DEST/'balanced.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
