"""Rank-1 churn between out-of-fold rankers on holdout S2 (model swaps vs seed-only controls).

One-off diagnostic for plan item 1.9 (2026-11-24); needs the OOF dumps named below.
"""
import sys; sys.path.insert(0,'scripts')
import numpy as np, pandas as pd
from diagnose_spectral_dilution import emb_rr, oof, HOLD, RESULTS, ROOT, Split, rr
ids=np.array(sorted(Split.load(ROOT/'data'/'splits'/f'{HOLD}.npz').truth))
table=pd.read_parquet(RESULTS/f'table_{HOLD}_S2.parquet',columns=['molecule_id','ik14','pop','hit']).drop_duplicates(['molecule_id','ik14']).sort_values('molecule_id',kind='stable').reset_index(drop=True)
e1,e2=emb_rr(table,'fpdual_v1',ids),emb_rr(table,'fpdual_mfp_e4',ids)
o1,o2=oof('_oof'),oof('_oofmfp')
r1,r2=rr(o1,o1.score.to_numpy(),ids),rr(o2,o2.score.to_numpy(),ids)
inpool=table.groupby('molecule_id').hit.any().reindex(ids).fillna(False).astype(bool)
for name,m in [('v1 ranker solved (RR=1)',r1==1),('v1 ranker not solved, answer present',(r1<1)&inpool),('answer absent from candidates',~inpool)]:
    print(f"{name:40s} n={int(m.sum()):4d}  d_emb={(e2-e1)[m].mean():+.3f}  d_ranker={(r2-r1)[m].mean():+.3f}  emb_mfp={e2[m].mean():.3f} ranker_mfp={r2[m].mean():.3f}")
up=(e2>e1)
print('emb improved on',int(up.sum()),'molecules; of these v1 ranker already RR=1:',int((up&(r1==1)).sum()))
oi=oof('_oofiso'); ri=rr(oi,oi.score.to_numpy(),ids)
for a,b,n in [(r1,r2,'v1->mfp'),(r1,ri,'v1->iso'),(ri,r2,'iso->mfp')]:
    gain=int(((a<1)&(b==1)).sum()); loss=int(((a==1)&(b<1)).sum())
    print(f"{n}: rank-1 gained {gain}, lost {loss}, net {gain-loss}; molecules with any RR change {int((a!=b).sum())}; mean |dRR| {np.abs(b-a).mean():.3f}")
s1o,s2o=oof('_oofs1'),oof('_oofs2'); rs1,rs2=rr(s1o,s1o.score.to_numpy(),ids),rr(s2o,s2o.score.to_numpy(),ids)
print('mean RR S2: v1', round(r1.mean(),4), 'v1 seed1', round(rs1.mean(),4), 'v1 seed2', round(rs2.mean(),4))
for a,b,n in [(r1,rs1,'v1 -> v1 seed1'),(rs1,rs2,'v1 seed1 -> seed2')]:
    gain=int(((a<1)&(b==1)).sum()); loss=int(((a==1)&(b<1)).sum())
    print(f"{n}: rank-1 gained {gain}, lost {loss}, net {gain-loss}; any RR change {int((a!=b).sum())}; mean |dRR| {np.abs(b-a).mean():.3f}")
