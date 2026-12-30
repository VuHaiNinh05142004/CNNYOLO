"""FD-YOLO and DTM-YOLO independent paper-guided reimplementations. Not author code.
DOI 10.32604/cmc.2025.071488, equations 1-17 and Figures 1-11.
DTM DOI 10.1007/s11760-026-05592-z, Fig.1-8 and Eq.1-14.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules import Conv

class RoutingAttention(nn.Module):
    """Window-level top-k routing followed by token attention and local context."""
    def __init__(self, c, window=4, topk=4):
        super().__init__()
        self.window, self.topk = window, topk
        self.qkv = nn.Conv2d(c, 3*c, 1, bias=False)
        self.local = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, x):
        b,c,h,w = x.shape
        s = self.window
        ph,pw = (-h)%s,(-w)%s
        q,k,v = self.qkv(F.pad(x,(0,pw,0,ph))).chunk(3,1)
        nh,nw = (h+ph)//s,(w+pw)//s
        def partition(t):
            return t.reshape(b,c,nh,s,nw,s).permute(0,2,4,3,5,1).reshape(b,nh*nw,s*s,c)
        qw,kw,vw = map(partition,(q,k,v))
        routing = (qw.mean(2).float() @ kw.mean(2).float().transpose(-1,-2))
        idx = routing.detach().topk(min(self.topk,nh*nw),dim=-1).indices
        batch_idx = torch.arange(b,device=x.device)[:,None,None]
        kg = kw[batch_idx,idx].flatten(2,3)
        vg = vw[batch_idx,idx].flatten(2,3)
        # each region is a separate attention head; stable torch implementation
        out = F.scaled_dot_product_attention(qw,kg,vg,dropout_p=0.)
        out = out.reshape(b,nh,nw,s,s,c).permute(0,5,1,3,2,4).reshape(b,c,nh*s,nw*s)
        return self.proj((out+self.local(v))[:,:,:h,:w])


class BRAUnit(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.attn = RoutingAttention(c)
        self.ffn = nn.Sequential(Conv(c,2*c,1),Conv(2*c,c,1,act=False))
    def forward(self,x):
        x = x+self.attn(x)
        return x+self.ffn(x)



class RepDW(nn.Module):
    """Fig. 8: parallel depthwise Conv+BN, including sparse dilated kernels."""
    def __init__(self,c,k):
        super().__init__()
        self.k=k
        # Figure gives K=9 example; legal K=5/7 branch sets not specified.
        specs=[(k,1),(3,1),(3,2)] if k==5 else [(k,1),(5,1),(3,2),(3,3)]
        self.branches=nn.ModuleList(nn.Sequential(
            nn.Conv2d(c,c,j,padding=d*(j-1)//2,dilation=d,groups=c,bias=False),
            nn.BatchNorm2d(c)) for j,d in specs)
    def forward(self,x):
        if hasattr(self,'reparam'):
            return self.reparam(x)
        return sum(m(x) for m in self.branches)
    @torch.no_grad()
    def equivalent_kernel(self):
        k=self.k
        first=self.branches[0][0].weight
        W=first.new_zeros((first.shape[0],1,k,k)); B=first.new_zeros(first.shape[0])
        for conv,bn in self.branches:
            gamma=bn.weight/torch.sqrt(bn.running_var+bn.eps)
            w=conv.weight*gamma[:,None,None,None]
            j=conv.kernel_size[0]; d=conv.dilation[0]
            eff=(j-1)*d+1; p=(k-eff)//2
            W[:,:,p:p+eff:d,p:p+eff:d]+=w
            B+=bn.bias-bn.running_mean*gamma
        return W,B
    @torch.no_grad()
    def switch_to_deploy(self):
        if hasattr(self,'reparam'): return self
        assert not self.training
        W,B=self.equivalent_kernel()
        m=nn.Conv2d(W.shape[0],W.shape[0],self.k,padding=self.k//2,groups=W.shape[0],bias=True).to(W)
        m.weight.copy_(W); m.bias.copy_(B)
        self.reparam=m; del self.branches
        return self

class MSDR(nn.Module):
    """Figure 7: input 2c -> RR 3c -> SR (2c,c,c) -> BN -> 1x1 -> 2c + residual."""
    def __init__(self,C):
        super().__init__()
        assert C%2==0
        c=C//2
        self.rr=nn.Sequential(nn.Conv2d(C,3*c,3,padding=1,bias=False),nn.BatchNorm2d(3*c),nn.ReLU())
        self.dw=nn.Conv2d(c,2*c,3,padding=1,groups=c,bias=False)
        self.rep5=RepDW(c,5)
        self.rep7=RepDW(c,7)
        self.norm=nn.BatchNorm2d(4*c)
        self.fuse=nn.Conv2d(4*c,C,1,bias=False)
    def forward(self,x):
        a,b,c=self.rr(x).chunk(3,1)
        return x+self.fuse(self.norm(torch.cat([self.dw(a),self.rep5(b),self.rep7(c)],1)))

class TFEPool(nn.Module):
    """Fig. 5 large-map downsampling: max and avg pooling (ASF interpretation)."""
    def forward(self,x):
        return F.max_pool2d(x,2,2)+F.avg_pool2d(x,2,2)

class GaussianBlur(nn.Module):
    """Equations 6-7, fixed normalized Gaussian, independent per channel."""
    def __init__(self,c,sigma):
        super().__init__()
        radius=math.ceil(2*sigma)
        v=torch.arange(-radius,radius+1,dtype=torch.float32)
        v=torch.exp(-v.square()/(2*sigma*sigma)); v=v/v.sum()
        self.register_buffer('kernel',(v[:,None]*v[None,:])[None,None].repeat(c,1,1,1))
        self.c=c; self.pad=radius
    def forward(self,x):
        return F.conv2d(x,self.kernel.to(dtype=x.dtype),padding=self.pad,groups=self.c)

class SSFF(nn.Module):
    """Aligned Gaussian features -> scale-axis Conv3D -> pooling over scales."""
    def __init__(self,c):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv3d(c,c,1,bias=False),nn.BatchNorm3d(c),nn.LeakyReLU(0.1))
    def forward(self,x):
        return self.conv(torch.stack(x.chunk(3,1),2)).amax(2)

class CPAM(nn.Module):
    """Figure 6: ECA on input 1, add input 2, then coordinate-position weights."""
    def __init__(self,c):
        super().__init__()
        k=max(1,int(abs((math.log2(c)+1)/2))); k += int(k%2==0)
        self.eca=nn.Conv1d(1,1,k,padding=k//2,bias=False)
        self.pos=nn.Sequential(nn.Conv2d(c,c,1,bias=False),nn.BatchNorm2d(c),nn.SiLU())
    def forward(self,x):
        a,b=x.chunk(2,1)
        w=self.eca(a.mean((2,3)).unsqueeze(1)).sigmoid().squeeze(1)[:,:,None,None]
        e=a*w+b
        h,w=e.shape[-2:]
        z=self.pos(torch.cat([e.mean(3,keepdim=True),e.mean(2,keepdim=True).transpose(2,3)],2))
        zh,zw=z.split([h,w],2)
        return e*zh.sigmoid()*zw.transpose(2,3).sigmoid()

class DetailConv(nn.Module):
    """Fig. 11 five difference-kernel operators; equivalent convolution."""
    def __init__(self,c):
        super().__init__()
        self.vc=nn.Conv2d(c,c,3,bias=False)
        self.cdc=nn.Parameter(torch.zeros(c,c,3,3))
        self.adc=nn.Parameter(torch.zeros(c,c,9))
        self.hdc=nn.Parameter(torch.zeros(c,c,3))
        self.vdc=nn.Parameter(torch.zeros(c,c,3))
        self.norm=nn.GroupNorm(math.gcd(8,c),c)
        self.register_buffer('angular_order',torch.tensor([3,0,1,6,4,2,7,8,5]))
    def equivalent_kernel(self):
        a=self.cdc
        center=a-F.pad(a.sum((-2,-1),keepdim=True),(1,1,1,1))
        adc=(self.adc-self.adc.index_select(-1,self.angular_order)).reshape_as(a)
        zeros=torch.zeros_like(self.hdc)
        hdc=torch.stack((self.hdc,zeros,-self.hdc),-1)
        vdc=torch.stack((self.vdc,zeros,-self.vdc),-2)
        return self.vc.weight+center+adc+hdc+vdc
    def forward(self,x):
        y=self.reparam(x) if hasattr(self,'reparam') else F.conv2d(x,self.equivalent_kernel(),padding=1)
        return F.silu(self.norm(y))
    @torch.no_grad()
    def switch_to_deploy(self):
        if hasattr(self,'reparam'): return self
        w=self.equivalent_kernel()
        m=nn.Conv2d(w.shape[1],w.shape[0],3,padding=1,bias=False).to(w)
        m.weight.copy_(w); self.reparam=m
        for a in ('vc','cdc','adc','hdc','vdc'): delattr(self,a)
        return self

class ScaleReg(nn.Conv2d):
    def __init__(self,c,o):
        super().__init__(c,o,1); self.scale=nn.Parameter(torch.ones(1))
    def forward(self,x):
        return super().forward(x)*self.scale

class SDELAdapter(nn.Module):
    """Fig. 10: one per-level Conv-GN, shared DEConv stack computed once."""
    def __init__(self,c,h,shared):
        super().__init__()
        self.proj=nn.Sequential(nn.Conv2d(c,h,1,bias=False),nn.GroupNorm(math.gcd(8,h),h),nn.SiLU())
        self.shared=shared
    def forward(self,x):
        return self.shared(self.proj(x))

VARIANT_NAMES={'FD':'FD-YOLO-reimpl','DTM':'DTM-YOLO-reimpl'}
REVISION='fabric-paper-reimpl-v3-fd-dtm'
def fd_graph(cfg):
    """Build explicit graph from Fig.1. Channels not published: nano widths recorded here."""
    H=[]; tags={}; meta={'pools':[], 'gaussian':{}, 'ssff':[], 'cpam':[], 'adapters':[], 'msdr':[2,4,6,8]}
    def add(f,op,args,tag=None):
        i=11+len(H); H.append([f,1,op,args])
        if tag: tags[tag]=i
        return i
    def conv(f,c,k=1,s=1): return add(f,'Conv',[c,k,s])
    def up(f,s): return add(f,'nn.Upsample',[None,s,'nearest'])
    def cat(f): return add(f,'Concat',[1])
    def msdr(f,c,tag=None):
        i=add(f,'C3k2',[c,False],tag); meta['msdr'].append(i); return i
    def tfe(large,medium,small,c,tag):
        a=conv(large,c); a=add(a,'nn.MaxPool2d',[2,2]); meta['pools'].append(a); a=conv(a,c)
        b=conv(medium,c)
        d=conv(small,c); d=up(d,2); d=conv(d,c)
        return msdr(cat([a,b,d]),c,tag)
    p4=tfe(4,6,10,512,'tfe_p4')
    p3=tfe(2,4,p4,256,'tfe_p3')
    n4=msdr(cat([conv(p3,256,3,2),p4]),512,'pan_p4')
    n5=msdr(cat([conv(n4,512,3,2),10]),1024,'pan_p5')
    def ssff(levels,scales,c,tag):
        al=[]
        for lev,s,sigma in zip(levels,scales,(0.5,1.,1.5)):
            z=conv(lev,c); meta['gaussian'][z]=sigma
            if s!=1: z=up(z,s)
            al.append(z)
        out=conv(cat(al),c); meta['ssff'].append(out); tags[tag]=out; return out
    def cpam(a,b,c,tag):
        out=conv(cat([a,b]),c); meta['cpam'].append(out); tags[tag]=out; return out
    s3=ssff([p3,n4,n5],[1,2,4],256,'ssff_p3')
    f3=cpam(p3,s3,256,'cpam_p3')
    p2=msdr(cat([up(f3,2),2]),128,'p2')
    s2=ssff([p3,n4,n5],[2,4,8],128,'ssff_p2')
    f2=cpam(p2,s2,128,'cpam_p2')
    for lev in (f2,f3,n4,n5):
        i=conv(lev,256); meta['adapters'].append(i)
    add(meta['adapters'],'Detect',['nc'],'detect')
    return H,meta,tags

def variant_yaml(variant,out_dir):
    from pathlib import Path
    import yaml
    from ultralytics.nn.tasks import yaml_model_load
    assert variant in VARIANT_NAMES,variant
    cfg=yaml_model_load('yolo11n.yaml'); cfg.pop('yaml_file',None); cfg['scale']='n'
    assert len(cfg['backbone'])==11
    cfg['head'],_,_=(fd_graph if variant=='FD' else dtm_graph)(cfg)
    cfg['dac']={'paper_variant':variant,'revision':REVISION}
    out=Path(out_dir)/f'yolo11n-{variant.lower()}-reimpl-v3.yaml'
    out.parent.mkdir(parents=True,exist_ok=True); out.write_text(yaml.safe_dump(cfg,sort_keys=False))
    return out

def surgery(model,spec,verbose=True):
    from ultralytics.utils.torch_utils import initialize_weights
    from .dac_build import _probe_channels
    assert spec.get('revision')==REVISION
    if spec['paper_variant']=='DTM': return dtm_surgery(model,spec,verbose)
    assert spec['paper_variant']=='FD'
    layers=model.model; ch=_probe_channels(model); ref=next(model.parameters())
    graph,meta,tags=fd_graph(model.yaml)
    assert len(layers)==11+len(graph)
    changes=[]
    def replace(i,new):
        old=layers[i]; new.i,new.f=old.i,old.f
        new.type=type(new).__name__; new.np=sum(p.numel() for p in new.parameters())
        initialize_weights(new)
        new.to(device=ref.device,dtype=ref.dtype).train(old.training); layers[i]=new
        changes.append((i,new.type))
    old=layers[10]; assert type(old).__name__=='C2PSA'
    old.m=nn.Sequential(*(BRAUnit(old.c) for _ in old.m)); changes.append((10,'C2BRA'))
    for i in meta['msdr']:
        old=layers[i]; assert type(old).__name__=='C3k2'
        old.m=nn.ModuleList(MSDR(old.c) for _ in old.m); changes.append((i,'C3MSDR'))
    for i in meta['pools']: replace(i,TFEPool())
    for i,sigma in meta['gaussian'].items(): replace(i,nn.Sequential(layers[i],GaussianBlur(ch[i],sigma)))
    for i in meta['ssff']: replace(i,SSFF(ch[i]))
    for i in meta['cpam']: replace(i,CPAM(ch[i]))
    hidden=ch[meta['adapters'][0]]
    shared=nn.Sequential(DetailConv(hidden),DetailConv(hidden))
    for i in meta['adapters']:
        assert ch[i]==hidden
        replace(i,SDELAdapter(ch[layers[i].f],hidden,shared))
    head=layers[-1]; assert not getattr(head,'end2end',False)
    head.cv2=nn.ModuleList(nn.Sequential(ScaleReg(hidden,4*head.reg_max)) for _ in meta['adapters'])
    head.cv3=nn.ModuleList(nn.Sequential(nn.Conv2d(hidden,head.nc,1)) for _ in meta['adapters'])
    for a,b,s in zip(head.cv2,head.cv3,head.stride):
        nn.init.constant_(a[0].bias,1.)
        nn.init.constant_(b[0].bias,math.log(5/max(1,head.nc)/(640/float(s))**2))
    assert tuple(int(s) for s in head.stride)==(4,8,16,32),head.stride
    initialize_weights(model); model.to(device=ref.device,dtype=ref.dtype)
    for layer in layers: layer.np=sum(p.numel() for p in layer.parameters())
    model.yaml['dac']=dict(spec)
    if verbose: print(REVISION,changes,tags,'stride',head.stride)
    return changes
# --- DTM-YOLO: Pan et al. (2026), Fig.1-8, Eq.1-14 ---
class TSAM(nn.Module):
    """Section 3.2: spatial Z-score + residual-guided ECA, then F + F*M."""
    def __init__(self,c,k=5,r=3,eps=1e-5):
        super().__init__()
        assert k%2==1 and r%2==1
        self.k=k; self.r=r; self.eps=eps
        self.spatial=nn.Conv2d(1,1,3,padding=1,bias=True)
        q=max(1,int(abs((math.log2(c)+1)/2))); q += int(q%2==0)
        self.eca=nn.Conv1d(1,1,q,padding=q//2,bias=False)
    def pool(self,x):
        return F.avg_pool2d(x,self.k,1,self.k//2,count_include_pad=False)
    def forward(self,x):
        # FP32 through statistics and gates. Avoid sqrt(0) and cancellation in AMP.
        with torch.autocast(device_type=x.device.type,enabled=False):
            f=x.float()
            t=f.mean(1,keepdim=True)                        # (1)
            mu=self.pool(t)                                # (2)
            delta=t-mu
            sigma=(self.pool(delta.square())+self.eps).sqrt() # (3)
            z=delta.abs()/(sigma+self.eps)                 # (4)
            z=F.max_pool2d(z,self.r,1,self.r//2)           # (5)
            ms=F.conv2d(z,self.spatial.weight.float(),self.spatial.bias.float(),padding=1).sigmoid()
            residual=(f-self.pool(f)).abs()                # (7)-(8)
            desc=residual.mean((2,3)).unsqueeze(1)          # (9)
            mc=F.conv1d(desc,self.eca.weight.float(),padding=self.eca.padding[0]).sigmoid()
            mc=mc.squeeze(1)[:,:,None,None]                # (10)
            m=(ms+mc).sigmoid()                            # (11)
            y=f+f*m                                       # (12)
        return y.to(x.dtype)

def _deform_available():
    try:
        from torchvision.extension import _has_ops
        return bool(_has_ops())
    except (ImportError,RuntimeError,AttributeError,OSError):
        return False

class DSConv(nn.Module):
    """Oriented continuous snake sampling (ref.30). Center-anchored cumulative offsets.
    A dense oriented 1xK / Kx1 convolution mixes sampled channels. Offsets and
    interpolation run in FP32, with a pure PyTorch fallback when TV ops are absent.
    """
    def __init__(self,ci,co,k=3,morph=0):
        super().__init__()
        assert k>=3 and k%2==1 and morph in (0,1)
        self.k=k; self.morph=morph
        self.offset=nn.Conv2d(ci,k,3,padding=1)
        nn.init.zeros_(self.offset.weight); nn.init.zeros_(self.offset.bias)
        self.kernel=nn.Parameter(torch.empty(co,ci,k))
        nn.init.kaiming_uniform_(self.kernel,a=math.sqrt(5))
        self.norm=nn.GroupNorm(math.gcd(4,co),co)
        self.use_deform=_deform_available()
    def _accumulate(self,z):
        r=self.k//2
        # No in-place updates or detached offset gradients.
        left=z[:,:r].flip(1).cumsum(1).flip(1)
        right=z[:,r+1:].cumsum(1)
        return torch.cat((left,torch.zeros_like(z[:,r:r+1]),right),1)
    def _sample_torch(self,x,offset):
        # Same zero-padding bilinear sampling as deform_conv2d.
        # Stream one kernel tap at a time (avoid a giant B,C,H,W,K tensor).
        b,c,h,w=x.shape
        yy,xx=torch.meshgrid(torch.arange(h,device=x.device,dtype=x.dtype),
                             torch.arange(w,device=x.device,dtype=x.dtype),indexing='ij')
        yy=yy[None].expand(b,-1,-1); xx=xx[None].expand(b,-1,-1)
        out=None
        for p in range(self.k):
            d=p-self.k//2
            gy=yy+offset[:,p] if self.morph==0 else yy+d
            gx=xx+d if self.morph==0 else xx+offset[:,p]
            grid=torch.stack(((2*gx+1)/w-1,(2*gy+1)/h-1),-1)
            feat=F.grid_sample(x,grid,mode='bilinear',padding_mode='zeros',align_corners=False)
            term=F.conv2d(feat,self.kernel[:,:,p,None,None].float())
            out=term if out is None else out+term
        return out
    def _core(self,x):
        with torch.autocast(device_type=x.device.type,enabled=False):
            f=x.float()
            z=F.conv2d(f,self.offset.weight.float(),self.offset.bias.float(),padding=1).tanh()
            offset=self._accumulate(z)
            if self.use_deform:
                from torchvision.ops import deform_conv2d
                zeros=torch.zeros_like(offset)
                pair=(offset,zeros) if self.morph==0 else (zeros,offset)
                # TorchVision expects (dy,dx) interleaved per kernel tap.
                off=torch.stack(pair,dim=2).flatten(1,2).contiguous()
                weight=self.kernel.float().unsqueeze(2 if self.morph==0 else 3).contiguous()
                pad=(0,self.k//2) if self.morph==0 else (self.k//2,0)
                try:
                    y=deform_conv2d(f.contiguous(),off,weight,padding=pad)
                except (NotImplementedError,RuntimeError) as exc:
                    msg=str(exc).lower()
                    if not isinstance(exc,NotImplementedError) and not any(t in msg for t in ('not implemented','could not run','no such operator','not compiled')):
                        raise
                    self.use_deform=False
                    y=self._sample_torch(f,offset)
            else:
                y=self._sample_torch(f,offset)
        return y
    def forward(self,x):
        # Rematerialize sampled features rather than retaining all high-resolution
        # grids. This changes memory/computation, not the mathematical architecture.
        if self.training and torch.is_grad_enabled() and x.requires_grad:
            from torch.utils.checkpoint import checkpoint
            y=checkpoint(self._core,x,use_reentrant=False)
        else:
            y=self._core(x)
        return F.silu(F.group_norm(y,self.norm.num_groups,self.norm.weight.float(),self.norm.bias.float(),self.norm.eps)).to(x.dtype)

class Bottleneck_DSConv(nn.Module):
    """Fig.3(b) two successive DSConv, third DSConv on residual, concatenate."""
    def __init__(self,c,k=3):
        super().__init__()
        a=c//2; b=c-a
        self.main=nn.Sequential(DSConv(c,a,k,0),DSConv(a,a,k,1))
        self.side=DSConv(c,b,k,1)
    def forward(self,x):
        return torch.cat((self.main(x),self.side(x)),1)

class DSC_C3k(nn.Module):
    """Fig.3(c): two Bottleneck_DSConv, Conv bypass and fusion."""
    def __init__(self,c,k=3):
        super().__init__()
        self.start=Conv(c,c,1)
        self.path=nn.Sequential(Bottleneck_DSConv(c,k),Bottleneck_DSConv(c,k))
        self.side=Conv(c,c,1)
        self.end=Conv(2*c,c,1)
    def forward(self,x):
        y=self.start(x)
        return self.end(torch.cat((self.path(y),self.side(y)),1))

class C3k2_DSConv(nn.Module):
    """Fig.3(d): split, consecutive DSC_C3k(N=2), concatenate, project."""
    def __init__(self,ci,co,hidden,k=3):
        super().__init__()
        self.stem=Conv(ci,2*hidden,1)
        self.body=nn.Sequential(DSC_C3k(hidden,k),DSC_C3k(hidden,k))
        self.fuse=Conv(2*hidden,co,1)
    def forward(self,x):
        a,b=self.stem(x).chunk(2,1)
        return self.fuse(torch.cat((a,self.body(b)),1))

class RepHDWConv(nn.Module):
    """Fig.6 heterogeneous DWConv branches; fuse BN and padded kernel in eval."""
    def __init__(self,c,k1,k2):
        super().__init__()
        assert k1%2==1 and k2%2==1 and k1>=k2
        self.k1=k1
        self.branches=nn.ModuleList([nn.Sequential(
            nn.Conv2d(c,c,k,padding=k//2,groups=c,bias=False),nn.BatchNorm2d(c)
        ) for k in (k1,k2)])
    def forward(self,x):
        if hasattr(self,'reparam'): return self.reparam(x)
        return self.branches[0](x)+self.branches[1](x)
    @torch.no_grad()
    def equivalent_kernel(self):
        w0=self.branches[0][0].weight
        w=w0.new_zeros(w0.shape); b=w0.new_zeros(w0.shape[0])
        for conv,bn in self.branches:
            gamma=bn.weight/(bn.running_var+bn.eps).sqrt()
            kw=conv.weight*gamma[:,None,None,None]
            pad=(self.k1-conv.kernel_size[0])//2
            w+=F.pad(kw,(pad,pad,pad,pad))
            b+=bn.bias-gamma*bn.running_mean
        return w,b
    @torch.no_grad()
    def switch_to_deploy(self):
        if hasattr(self,'reparam'): return self
        assert not self.training
        w,b=self.equivalent_kernel()
        m=nn.Conv2d(w.shape[0],w.shape[0],self.k1,padding=self.k1//2,groups=w.shape[0],bias=True).to(w)
        m.weight.copy_(w); m.bias.copy_(b)
        self.reparam=m; del self.branches
        return self

class AssistedBottleneck(nn.Module):
    """Fig.6 bottleneck: PW -> parallel heterogeneous DWConv -> PW -> add."""
    def __init__(self,c,k):
        super().__init__()
        self.expand=Conv(c,2*c,1)
        self.dw=RepHDWConv(2*c,k,3)
        self.project=Conv(2*c,c,1,act=False)
    def forward(self,x):
        return x+self.project(self.dw(self.expand(x)))

class RepHELAN(nn.Module):
    """Fig.6: PW, X1/X2 split, bottleneck stack, concatenate intermediate outputs."""
    def __init__(self,ci,co,k,n=2):
        super().__init__()
        c=co//2
        self.stem=Conv(ci,2*c,1)
        self.blocks=nn.ModuleList(AssistedBottleneck(c,k) for _ in range(n))
        self.fuse=Conv((2+n)*c,co,1)
    def forward(self,x):
        a,b=self.stem(x).chunk(2,1)
        items=[a,b]
        for m in self.blocks:
            b=m(b); items.append(b)
        return self.fuse(torch.cat(items,1))

def dtm_graph(cfg):
    """Fig.5: 3 SAF(top-down), 3 AAF(bottom-up), 6 RepHELAN.
    SAF eq.13 and AAF eq.14 are explicit Conv/Up/Concat graph nodes.
    Boundary levels omit nonexistent adjacent inputs, as Fig.5 shows.
    """
    H=[]; tags={}; meta={'snake':[2,4,6,8], 'tsam':9, 'rep':{},'saf':[], 'aaf':[]}
    def add(f,op,args,tag=None):
        i=11+len(H); H.append([f,1,op,args])
        if tag: tags[tag]=i
        return i
    def conv(f,c,k=1,s=1): return add(f,'Conv',[c,k,s])
    def down(f,c): return conv(conv(f,c,3,2),c,1)
    def up(f): return add(f,'nn.Upsample',[None,2,'nearest'])
    def cat(fs,tag): return add(fs,'Concat',[1],tag)
    def rep(f,c,k,tag):
        i=conv(f,c); tags[tag]=i; meta['rep'][i]=k; return i
    # nano nominal widths: output P3=256, P4=512, P5=1024 prior to scaling.
    def saf(shallow,cur,deep,c,k,tag):
        fs=[down(shallow,c//2),cur]
        if deep is not None: fs.append(up(deep))
        i=cat(fs,tag); meta['saf'].append(i)
        return rep(i,c,k,tag+'_rep')
    s5=saf(6,10,None,1024,9,'saf5')
    s4=saf(4,6,s5,512,7,'saf4')
    s3=saf(2,4,s4,256,5,'saf3')
    def aaf(shallow,history,cur,deep,c,k,tag):
        fs=[]
        if shallow is not None: fs.append(down(shallow,c//2))
        if history is not None: fs.append(down(history,c))
        fs.append(cur)
        if deep is not None: fs.append(conv(up(deep),c))
        i=cat(fs,tag); meta['aaf'].append(i)
        return rep(i,c,k,tag+'_rep')
    a3=aaf(None,None,s3,s4,256,5,'aaf3')
    a4=aaf(s3,a3,s4,s5,512,7,'aaf4')
    a5=aaf(s4,a4,s5,None,1024,9,'aaf5')
    add([a3,a4,a5],'Detect',['nc'],'detect')
    return H,meta,tags

def dtm_surgery(model,spec,verbose=True):
    from ultralytics.utils.torch_utils import initialize_weights
    from .dac_build import _probe_channels
    layers=model.model; ch=_probe_channels(model); ref=next(model.parameters())
    graph,meta,tags=dtm_graph(model.yaml)
    assert len(layers)==11+len(graph)
    changes=[]
    def replace(i,new):
        old=layers[i]; new.i,new.f=old.i,old.f
        new.type=type(new).__name__; initialize_weights(new)
        new.to(device=ref.device,dtype=ref.dtype).train(old.training)
        new.np=sum(p.numel() for p in new.parameters()); layers[i]=new
        changes.append((i,new.type))
    for i in meta['snake']:
        old=layers[i]; assert type(old).__name__=='C3k2'
        replace(i,C3k2_DSConv(ch[old.f if old.f!=-1 else i-1],ch[i],old.c,k=3))
    # Keep SPPF at its original YAML index and put TSAM directly before it.
    i=meta['tsam']; old=layers[i]; assert type(old).__name__=='SPPF'
    replace(i,nn.Sequential(TSAM(ch[i-1]),old))
    for i,k in meta['rep'].items():
        old=layers[i]
        replace(i,RepHELAN(ch[old.f],ch[i],k,n=2))
    head=layers[-1]
    assert tuple(int(s) for s in head.stride)==(8,16,32),head.stride
    initialize_weights(model); model.to(device=ref.device,dtype=ref.dtype)
    for layer in layers: layer.np=sum(p.numel() for p in layer.parameters())
    model.yaml['dac']=dict(spec)
    if verbose: print(REVISION,'DTM',changes,tags,'stride',head.stride)
    return changes
