"""Multi-horizon extension of the V11 high-viscosity readout."""
import torch
from viscous_readout import ViscousReadout
from burgers_common import NX,NT

class MultiViscous(ViscousReadout):
    def forward(self,q):
        if q.shape[1:]!=(NX,NT):raise ValueError(q.shape)
        v=q.transpose(1,2).contiguous()
        u=torch.fft.rfft(v)[...,1:65]
        b=torch.fft.rfft(v.square())[...,1:65]*self.flux
        defect=self.decay*(u[:,:-1]+b[:,:-1])+b[:,1:]-u[:,1:]
        # Dyadic prefix sums of past defects, damped by the heat propagator.
        total=defect
        for stride in (1,2,4,8):
            prior=torch.nn.functional.pad(total[:,:-stride],(0,0,stride,0))
            total=total+prior*self.decay.pow(stride)
        a,c,d,e=self.gates.tanh().unbind()
        delta=(self.early*a+(1-self.early)*c)*defect
        delta=delta+(self.early*d+(1-self.early)*e)*(total-defect)
        coeff=torch.nn.functional.pad(delta,(1,NX//2-64))
        change=torch.fft.irfft(coeff,n=NX).transpose(1,2)
        return torch.cat((q[:,:,:1],q[:,:,1:]+change),2)
