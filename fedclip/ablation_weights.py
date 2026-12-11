"""Budget-matched GM / UNI / LYR / MAG / SHF / Ours definitions."""
import numpy as np

METHODS = ("GM", "UNI", "LYR", "MAG", "SHF", "Ours")
SITES = [f"{layer:02d}{p}" for layer in range(1, 13) for p in "QKV"]
EPS = np.finfo(np.float64).eps


def components(M,S):
    if M.shape!=(100,36) or S.shape!=(36,36) or M.dtype!=np.float64 or S.dtype!=np.float64:
        raise ValueError('Unexpected moment shape or precision')
    b=np.sum(M*M,axis=0); e=np.diag(S).copy()
    if not (np.isfinite(S).all() and np.isfinite(b).all()) or np.any(e<0) or np.any((e==0)&(b!=0)):
        raise ValueError('Nonfinite moments, negative total energy, or a nonzero mean at zero energy')
    raw_v=e-b; tol=64*EPS*np.maximum(e,b)
    if np.any(raw_v < -tol):
        bad=np.flatnonzero(raw_v < -tol)
        raise ValueError('Negative variance beyond FP64 roundoff: '+str([(SITES[i],e[i],b[i],raw_v[i]) for i in bad]))
    v=np.maximum(raw_v,0.)
    ratio=np.divide(np.minimum(b,e),e,out=np.zeros_like(e),where=e>0)
    return b,e,v,ratio


def source_positions(j):
    if not 0<=j<20: raise ValueError(j)
    rng=np.random.RandomState(1000+j)
    source=np.empty((12,3),dtype=np.int64)
    for p in range(3): source[:,p]=3*rng.permutation(12)+p
    return source.ravel()


def energy(e,w):
    return float(np.sum(e*np.square(1.-w),dtype=np.float64))


def match(e,r,target):
    if not np.isfinite(r).all() or np.any(r<0): raise ValueError('Invalid shrinkage scores')
    reach=float(np.sum(e[r>0],dtype=np.float64))
    if target>reach and target-reach>8*EPS*max(reach,target):
        return None,None,reach,'positive target exceeds energy of positive-score support'
    if target==0: return np.ones_like(e),0.,reach,''
    if reach==0: return None,None,reach,'no nonzero-energy module has positive score'
    def weights(c): return 1.-np.minimum(1.,c*r)
    lo,hi=0.,1.
    while energy(e,weights(hi))<target:
        if np.all(hi*r[r>0]>=1): break
        hi*=2
        if not np.isfinite(hi): raise ArithmeticError('FP64 bracket overflow')
    for _ in range(160):
        mid=lo+(hi-lo)/2
        if mid==lo or mid==hi: break
        if energy(e,weights(mid))<target: lo=mid
        else: hi=mid
    c=min((lo,hi),key=lambda n:abs(energy(e,weights(n))-target))
    w=weights(c)
    if abs(energy(e,w)-target)/target>1e-8: raise ArithmeticError('Returned weights miss the target budget')
    return w,c,reach,''


def fit(seed,M,S,frozen):
    b,e,v,ratio=components(M,S)
    official=np.clip(1.-np.divide(b,e,out=np.zeros(36),where=e>0),0.,1.)
    np.testing.assert_array_equal(official,frozen)
    np.testing.assert_allclose(np.divide(v,e,out=np.ones(36),where=e>0),frozen,atol=2*EPS,rtol=2*EPS)
    target=energy(e,frozen)
    layers_e=e.reshape(12,3).sum(1)
    layer_score=np.repeat(np.divide(np.minimum(b,e).reshape(12,3).sum(1),layers_e,out=np.zeros(12),where=layers_e>0),3)
    magnitude=e/e.mean() if np.any(e) else np.zeros(36)
    identity=np.arange(36); audits=[]; sites=[]; vectors={}
    for method in METHODS:
        for j in (range(20) if method=='SHF' else [None]):
            key=method if j is None else f'SHF_{j:02d}'
            pos=source_positions(j) if j is not None else identity
            scores={'UNI':np.ones(36),'LYR':layer_score,'MAG':magnitude,'SHF':ratio[pos]}.get(method)
            c=None; reason=''; reach=None
            if method=='GM': w=np.ones(36); applied=np.zeros(36)
            elif method=='Ours': w=frozen.copy(); applied=ratio
            else:
                w,c,reach,reason=match(e,scores,target); applied=scores
            meta=dict(seed=seed,method=method,permutation=j if j is not None else '',condition=key)
            achieved=energy(e,w) if w is not None else None
            delta=achieved-target if achieved is not None else None
            matched=method not in ('GM','Ours')
            relative=abs(delta)/target if target>0 and delta is not None and method!='GM' else None
            row=dict(**meta,role='matched' if matched else ('uncalibrated' if method=='GM' else 'target'),
                     feasible=not bool(reason),reason=reason,target_energy=target,max_reachable=reach,c=c,
                     achieved_energy=achieved,absolute_error=abs(delta) if method!='GM' and delta is not None else None,
                     relative_error=relative,total_energy=float(e.sum()),target_fraction=target/e.sum() if e.sum()>0 else None,
                     weight_min=None,weight_max=None,n_at_zero=None,n_at_one=None,n_strictly_clipped=None,
                     variance_roundoff_clips=int(np.sum(e-b<0)),zero_energy_modules=int(np.sum(e==0)))
            if w is not None:
                assert np.isfinite(w).all() and np.all((w>=0)&(w<=1))
                if method=='LYR': assert np.all(w.reshape(12,3)==w[::3,None])
                row.update(weight_min=float(w.min()),weight_max=float(w.max()),n_at_zero=int(np.sum(w==0)),n_at_one=int(np.sum(w==1)),
                           n_strictly_clipped=int(np.sum(c*applied>1.)) if matched else None)
                vectors[key]=w
            audits.append(row)
            for s,name in enumerate(SITES):
                sites.append(dict(**meta,site=name,layer=s//3+1,projection=name[-1],b=b[s],e=e[s],v_raw=e[s]-b[s],v=v[s],
                                  shrink_score=applied[s],shuffled_source_site=SITES[pos[s]] if j is not None else '',c=c,
                                  weight=float(w[s]) if w is not None else None))
    return vectors,sites,audits
