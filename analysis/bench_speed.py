import time, torch
from stable_value import Maia
sync=torch.mps.synchronize
for name in ('maia3-5m','maia3-79m'):
    m=Maia(name,device='mps').model
    print(name,'params',sum(p.numel() for p in m.parameters()),'value head',sum(p.numel() for k,p in m.named_parameters() if 'fc_value' in k))
    B=128; x=torch.rand(B,64,97,device='mps'); e=torch.full((B,),1500,device='mps'); y=torch.randint(0,3,(B,),device='mps')
    with torch.no_grad():
        m(x,e,e); sync(); t=time.time()
        for _ in range(5): m(x,e,e)
        sync(); print(f'  forward only: {5*B/(time.time()-t):.0f} pos/s')
    opt=torch.optim.AdamW(m.parameters(),lr=1e-9)
    for i in range(6):
        if i==1: sync(); t=time.time()
        out=m(x,e,e); loss=torch.nn.functional.cross_entropy(out[1].float(),y); opt.zero_grad(); loss.backward(); opt.step()
    sync(); print(f'  full fine-tune step: {5*B/(time.time()-t):.0f} pos/s')
