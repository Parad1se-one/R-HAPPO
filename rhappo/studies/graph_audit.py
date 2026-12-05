"""Recompute all 3,968 fixed-policy graph/source/clip conditions from NPZ."""
import csv
import json
from pathlib import Path
import numpy as np
from rhappo.studies.coparent.environment import BITS,H,nobs,obs_index
from rhappo.studies.coparent.exact_oracle import dynamic_program,policy_arrays
from rhappo.studies.coparent.tabular_ppo import sigmoid
from rhappo.studies.coparent.masks import ORDER

DATA=Path(__file__).resolve().parents[2]/'data/extended/graph_errors'


def catalogue():
    edges=[(i,j)for pos,i in enumerate(ORDER)for j in ORDER[pos+1:]]
    graphs=[]
    for gid in range(64):
        selected=[edge for bit,edge in enumerate(edges)if gid&(1<<bit)]
        reach=np.eye(4,dtype=bool)
        for i,j in selected:reach[i,j]=True
        for k in ORDER:reach|=reach[:,k,None]&reach[None,k,:]
        masks={i:tuple(j for j in ORDER[:ORDER.index(i)]if np.any(reach[i]&reach[j]))for i in ORDER}
        # True co-influence predecessors for 0,3,1,2 respectively.
        truth={0:(),3:(),1:(0,),2:(0,1)}
        covered=all(set(truth[i])<=set(masks[i])for i in ORDER)
        graphs.append((gid,masks,{(0,2),(1,2)}<=set(selected),covered))
    return graphs


def verify():
    graphs=catalogue()
    assert sum(g[2]for g in graphs)==16 and sum(g[3]for g in graphs)==27
    source=np.load(DATA/'graph_audit_policies.npz',allow_pickle=False)
    names=sorted({k.rsplit('_',2)[0]for k in source.files})
    assert len(names)==31
    with (DATA/'all_graph_audit.csv').open()as f:
        stored={(r['source'],int(r['clip']),int(r['graph_id'])):r for r in csv.DictReader(f)}
    max_safe=0.;max_increase=0.;checked=0
    for name in names:
        old=[source[f'{name}_old_{i}']for i in range(4)]
        new=[source[f'{name}_new_{i}']for i in range(4)]
        dp=dynamic_program(old,.8);np_,_=policy_arrays(new,.8);rho=np_/dp['probs']
        before=np.sum(dp['joint']*dp['q'],axis=-1)[...,None]*np.ones((1,1,16))
        advantages={}
        for pos,i in enumerate(ORDER):
            after=np.empty_like(dp['q'])
            for a in range(16):
                keep=np.all(BITS[:,ORDER[:pos+1]]==BITS[a,ORDER[:pos+1]],axis=1)
                w=dp['joint'][...,keep]
                after[...,a]=np.sum(w*dp['q'][...,keep],axis=-1)/w.sum(axis=-1)
            advantages[i]=after-before;before=after
        for clipped in (0,1):
            cache={}
            for i in ORDER:
                pi=sigmoid(new[i][np.arange(H)[:,None]*nobs(i,.8)+obs_index(BITS,i,.8)[None,:]])
                a=advantages[i];r=rho[...,i]
                gate=np.where(a>=0,r<=1.2,r>=.8)if clipped else np.ones_like(r)
                base=a*r*gate*(BITS[None,None,:,i]-pi[:,:,None])
                for bits in range(1<<ORDER.index(i)):
                    mask=tuple(j for bit,j in enumerate(ORDER[:ORDER.index(i)])if bits&(1<<bit))
                    values=base*np.prod(rho[...,list(mask)],axis=-1)
                    mean=np.sum(dp['joint']*values,axis=-1)
                    var=np.maximum(0,np.sum(dp['joint']*values**2,axis=-1)-mean**2)
                    cache[i,mask]=(mean,var)
            for gid,masks,contains,covered in graphs:
                gap=0.;increase=0.
                for i in ORDER:
                    m,v=cache[i,masks[i]];fm,fv=cache[i,tuple(ORDER[:ORDER.index(i)])]
                    gap=max(gap,float(np.max(abs(m-fm))))
                    increase=max(increase,float(np.max(v-fv)))
                row=stored[name,clipped,gid]
                assert abs(gap-float(row['max_conditional_gradient_gap']))<2e-14
                assert abs(increase-float(row['max_conditional_variance_increase']))<2e-14
                if covered:max_safe=max(max_safe,gap);max_increase=max(max_increase,increase)
                checked+=1
    assert checked==3968 and max_safe<1e-12 and max_increase<1e-12
    return {'status':'PASS','conditions':checked,'true_edge_supersets':16,
            'safe_mask_covering_graphs':27,'max_safe_gradient_error':max_safe,
            'max_safe_conditional_variance_increase':max_increase}


if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
