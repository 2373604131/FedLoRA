"""Federated factor aggregation and deployment baselines. See THIRD_PARTY_NOTICES.md."""
import math
import torch
from torch.nn import functional as F

FAIR_DEFAULTS = dict(iterations=1000, learning_rate=.01, lambda_reg=1.)
FAIR_COMMIT = "6afb36c4d8ff9f7b5dce5fd4be7728d4f9467d5a"
ADAM = dict(beta1=.9, beta2=.99, tau=1e-3, eta=.01)


def freeze_a(model):
    model.train_factors('B')
    for name, params in model.factors():
        assert all(p.requires_grad == name.endswith('.B') for p in params)


def weighted_factors(clients, weights, initial=None):
    """With initial supplied, A is copied bit-for-bit, never averaged."""
    assert len(clients) == len(weights) and abs(sum(weights) - 1.) < 1e-12
    result = {}
    for key in clients[0]:
        if initial is not None and key.endswith('.A'):
            assert all(torch.equal(local[key], initial[key]) for local in clients)
            result[key] = initial[key].clone()
        else:
            result[key] = torch.zeros_like(clients[0][key])
            for local, weight in zip(clients, weights):
                result[key].add_(local[key], alpha=float(weight))
    return result


def refine_b(a, b, target, *, iterations=1000, learning_rate=.01, lambda_reg=1., delta=None):
    """Official column-cosine + squared Frobenius objective, all modules batched.

    Shapes: A [modules, r, in], B [modules, out, r], target [modules,out,in].
    Xavier is applied to each 2D B separately, as in the author implementation.
    No early stopping, normalization of lambda, clipping or rank modification.
    """
    a, b, target = a.detach(), b.detach(), target.detach()
    if delta is None:
        delta = torch.empty_like(b)
        for matrix in delta:
            torch.nn.init.xavier_uniform_(matrix)
    delta = delta.detach().clone().requires_grad_(True)
    optimizer = torch.optim.SGD([delta], lr=learning_rate)
    first = None
    for step in range(iterations):
        optimizer.zero_grad()
        reconstructed = torch.bmm(b + delta, a)
        correction = 1 - F.cosine_similarity(target, reconstructed, dim=1).mean(dim=1)
        regularization = lambda_reg * torch.linalg.vector_norm(delta, dim=(1, 2)).square()
        loss = (correction + regularization).sum()
        if step == 0:
            first = float(loss.detach())
        loss.backward()
        optimizer.step()
    assert torch.isfinite(delta).all(), 'Nonfinite LoRA-FAIR correction'
    with torch.no_grad():
        final_cos = F.cosine_similarity(target, torch.bmm(b + delta, a), dim=1).mean()
    return delta.detach(), dict(initial_objective=first, last_objective=float(loss.detach()),
        final_mean_column_cosine=float(final_cos), delta_frobenius=float(delta.detach().norm()),
        **dict(iterations=iterations, learning_rate=learning_rate, lambda_reg=lambda_reg))


def aggregate_fair(clients, weights, *, seed, device='cuda'):
    average = weighted_factors(clients, weights)
    sites = [key[:-2] for key in average if key.endswith('.A')]
    a = torch.stack([average[s + '.A'] for s in sites]).to(device)
    b = torch.stack([average[s + '.B'] for s in sites]).to(device)
    target = torch.zeros((len(sites), b.shape[1], a.shape[2]), device=device, dtype=a.dtype)
    for local, weight in zip(clients, weights):
        local_a = torch.stack([local[s + '.A'] for s in sites]).to(device)
        local_b = torch.stack([local[s + '.B'] for s in sites]).to(device)
        target.add_(torch.bmm(local_b, local_a), alpha=float(weight))
    devices = [torch.cuda.current_device()] if torch.device(device).type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed(seed)
        delta, audit = refine_b(a, b, target, **FAIR_DEFAULTS)
    for index, site in enumerate(sites):
        average[site + '.B'] = (b[index] + delta[index]).cpu()
        assert torch.equal(average[site + '.A'], a[index].cpu())
    audit.update(seed=seed, official_commit=FAIR_COMMIT, client_weighting='sample_count',
                 factor_rank=int(a.shape[1]), modules=len(sites))
    return average, audit


def client_log_prior(local_targets,classes,device):
    counts=torch.bincount(torch.as_tensor(local_targets,dtype=torch.long),minlength=classes).float()
    if counts.numel()!=classes or counts.sum()==0:
        raise ValueError('Invalid local training class counts')
    return (counts/counts.sum()).log().to(device)


def local_la_loss(logits,targets,log_prior):
    return F.cross_entropy(logits+log_prior.unsqueeze(0),targets)


def adam_initial(state):
    return dict(m={k:torch.zeros_like(v) for k,v in state.items()},
                v={k:torch.full_like(v,ADAM['tau']**2) for k,v in state.items()})


@torch.no_grad()
def fedadam(state,client_states,weights,server):
    if len(client_states)!=len(weights) or not math.isclose(sum(weights),1.,abs_tol=1e-12):
        raise ValueError('Invalid participants or weights')
    new={}
    for k,old in state.items():
        delta=torch.zeros_like(old)
        for client,weight in zip(client_states,weights):
            delta.add_(client[k]-old,alpha=float(weight))
        m=server['m'][k].mul(ADAM['beta1']).add_(delta,alpha=1-ADAM['beta1'])
        v=server['v'][k].mul(ADAM['beta2']).addcmul_(delta,delta,value=1-ADAM['beta2'])
        new[k]=old.addcdiv(m,v.sqrt().add_(ADAM['tau']),value=ADAM['eta'])
        server['m'][k],server['v'][k]=m,v
    return new,server


@torch.no_grad()
def monosoup(a,b,base_norm,scale=2.):
    # QR of both skinny factors gives the nonzero spectrum of the original effective update.
    a64,b64=a.double(),b.double()
    qb,rb=torch.linalg.qr(b64,mode='reduced')
    qa,ra=torch.linalg.qr(a64.T,mode='reduced')
    u,s,vh=torch.linalg.svd(scale*(rb@ra.T),full_matrices=False)
    s=s.cpu()
    separate = float(s[0])*max(a.shape[1],b.shape[0])*torch.finfo(torch.float64).eps
    rank=int((s>separate).sum().item())
    norm=float(s.norm())
    relative=norm/(float(base_norm)+1e-12)
    record=dict(positive_rank=rank,singular_values=s.tolist(),relative_update=relative)
    raw=scale*(b.float()@a.float())
    if rank==0 or norm*norm<1e-12 or (base_norm>=1e-12 and relative<1e-6):
        return raw,dict(**record,k=rank,rho=0.,cos_alpha=0.,lambda_H=1.,lambda_L=0.,copied=True)
    pos=s[:rank]
    p=pos/pos.sum()
    k=min(rank,max(1,math.ceil(math.exp(float(-(p*p.log()).sum())))))
    rho=float((pos[k]/pos[0])**2) if k<rank else 0.
    cosine=float(pos[k:].norm()/pos.norm())
    low=rho+(1-rho)*cosine
    if k==rank:
        edit=raw
    else:
        t=pos.to(a.device)
        factors=torch.full_like(t,low)
        factors[:k]=1-low
        edit=(((qb@u[:,:rank])*(t*factors))@(vh[:rank]@qa.T)).float()
    return edit,dict(**record,k=k,rho=rho,cos_alpha=cosine,lambda_H=1-low,lambda_L=low,copied=False)
