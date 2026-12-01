"""The original 510 base and 80 topology descriptors, with preserved feature order.

Inputs are curated chemical entities from supplementary Table S1b. No assay
conditions or observed MIC values enter these descriptors. Graph descriptors
encode recorded bonds, not experimentally measured three-dimensional structure.
"""
from collections import Counter
import math
import json
from io import StringIO
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path

AA = "ACDEFGHIKLMNPQRSTVWY"

HYDRO = dict(zip("ACDEFGHIKLMNPQRSTVWY", [1.8,2.5,-3.5,-3.5,2.8,-.4,-3.2,4.5,-3.9,3.8,1.9,-3.5,-1.6,-3.5,-4.5,-.8,-.7,4.2,-.9,-1.3]))

def descriptor(row):
    raw_sequence = row.sequence
    if getattr(row, "simple_head_tail_cycle", False):
        raw_sequence = min(raw_sequence[i:]+raw_sequence[:i] for i in range(len(raw_sequence)))
    sequence = raw_sequence.upper()
    n = len(sequence)
    count = Counter(sequence)
    h = np.array([HYDRO[a] for a in sequence])
    charge = np.array([1. if a in "KR" else -1. if a in "DE" else .1 if a == "H" else 0. for a in sequence])
    d = {"length": float(n), "log_length": math.log1p(n),
         "hydrophobic_fraction": sum(count.get(a, 0) for a in "AILMFWVY")/n,
         "aromatic_fraction": sum(count.get(a, 0) for a in "FWY")/n,
         "basic_fraction": sum(count.get(a, 0) for a in "KR")/n,
         "acidic_fraction": sum(count.get(a, 0) for a in "DE")/n,
         "approx_charge": float(charge.sum()), "charge_density": float(charge.mean()),
         "hydrophobicity_mean": float(h.mean()), "hydrophobicity_sd": float(h.std()),
         "composition_entropy": -sum((v/n)*math.log(v/n) for v in count.values()),
         "n_terminal_acetyl": float(row.n_terminal == "ACT"),
         "n_terminal_unannotated": float(not row.n_terminal),
         "n_terminal_other": float(row.n_terminal not in ("", "ACT")),
         "c_terminal_amide": float(row.c_terminal == "AMD"),
         "c_terminal_unannotated": float(not row.c_terminal),
         "c_terminal_other": float(row.c_terminal not in ("", "AMD")),
         "d_residue_fraction": float(row.n_d_residues_case_encoded)/n,
         "disulfide_count": float(row.n_disulfide_bonds),
         "other_intrachain_bonds": float(row.n_other_intrachain_bonds),
         "log_mass": math.log1p(row.mass_Da) if pd.notna(row.mass_Da) and row.mass_Da>0 else np.nan,
         "molecular_logp": float(row.molecular_logp), "molecular_tpsa": float(row.molecular_tpsa),
         "molecular_rotatable_bonds": float(row.molecular_rotatable_bonds)}
    d.update({"aac_"+a: count.get(a, 0)/n for a in AA})
    compact_count = len(d)
    # These describe sequence organization; they are not experimentally measured
    # secondary/tertiary structures.
    for angle in (100,180):
        phase = np.arange(n)*np.deg2rad(angle)
        d[f"hydrophobic_moment_{angle}"] = float(abs(np.dot(h, np.exp(1j*phase)))/n)
        d[f"charge_moment_{angle}"] = float(abs(np.dot(charge, np.exp(1j*phase)))/n)
    d["charge_adjacent_product"] = float(np.mean(charge[:-1]*charge[1:]))
    d["hydrophobic_adjacent_product"] = float(np.mean(h[:-1]*h[1:]))
    pair_counts = Counter(sequence[i:i+2] for i in range(n-1))
    d.update({"dpc_"+a+b: pair_counts.get(a+b, 0)/(n-1) for a in AA for b in AA})
    for part, indices in enumerate(np.array_split(np.arange(n),3)):
        sub = Counter(sequence[i] for i in indices)
        d.update({f"position_third_{part}_{a}": sub.get(a, 0)/max(1,len(indices)) for a in AA})
    return d, compact_count

def topology(row):
    seq=row.sequence
    if row.simple_head_tail_cycle:
        seq=min(seq[i:]+seq[:i] for i in range(len(seq)))
    n=len(seq); upper=seq.upper()
    ds=np.array([c.islower() for c in seq],dtype=float)
    charge=np.array([1. if c in 'KR' else -1. if c in 'DE' else .1 if c=='H' else 0. for c in upper])
    hydro=np.array([HYDRO[c] for c in upper])
    result={'explicit_head_tail_cycle':float(row.simple_head_tail_cycle)}
    result.update({'D_aac_'+a:sum(c==a.lower() for c in seq)/n for a in AA})
    for part,ix in enumerate(np.array_split(np.arange(n),3)):
        result['D_third_'+str(part)]=float(ds[ix].mean()) if len(ix) else 0.
    result['D_position_mean']=float(np.dot(ds,np.arange(n)/max(1,n-1))/max(1,ds.sum()))
    result['D_charge_sum']=float(np.dot(ds,charge))
    result['D_hydrophobicity_sum']=float(np.dot(ds,hydro))
    for freq in [1,2,3]:
        result['D_circular_moment_'+str(freq)]=float(abs(np.dot(ds,np.exp(2j*np.pi*freq*np.arange(n)/n)))/n)
    graph=np.zeros((n,n),float)
    for i in range(n-1):graph[i,i+1]=graph[i+1,i]=1
    bonds=json.loads(row.bond_annotation)
    endpoints=[];spans=[]
    for kind in ['DSB','AMD','EST','other']:
        result['bond_type_'+kind]=0.
    for kind in ['MMB','SSB','MSB','other']:
        result['bond_chain_'+kind]=0.
    for b in bonds:
        kind=b.get('type',{}).get('name','');chain=b.get('chainParticipating',{}).get('name','')
        result['bond_type_'+(kind if kind in ['DSB','AMD','EST'] else 'other')]+=1
        result['bond_chain_'+(chain if chain in ['MMB','SSB','MSB'] else 'other')]+=1
        a,c=b.get('position1'),b.get('position2')
        if isinstance(a,(int,float)) and isinstance(c,(int,float)) and 1<=a<=n and 1<=c<=n:
            a,c=int(a)-1,int(c)-1;graph[a,c]=graph[c,a]=1
            endpoints.extend([a,c]);spans.append(abs(a-c)/max(1,n-1))
    result['bond_span_min']=min(spans,default=0.)
    result['bond_span_max']=max(spans,default=0.)
    result['bond_span_mean']=float(np.mean(spans)) if spans else 0.
    result['bond_endpoint_D_fraction']=float(ds[endpoints].mean()) if endpoints else 0.
    for a in AA:result['bond_endpoint_'+a]=sum(upper[i]==a for i in endpoints)/max(1,len(endpoints))
    ii,jj=np.where(np.triu(graph,1)>0)
    for a in [0,1]:
        for b in [0,1]:
            result[f'graph_chirality_pair_{a}{b}']=float(((ds[ii]==a)&(ds[jj]==b)).mean()) if len(ii) else 0.
    dist=shortest_path(graph,directed=False,unweighted=True)
    result['graph_mean_distance']=float(dist[np.triu_indices(n,1)].mean())/n
    result['graph_diameter_normalized']=float(dist.max())/n
    for distance in [1,2,3,4]:
        ii,jj=np.where(np.triu(dist==distance,1))
        for label,v in [('charge',charge),('hydro',hydro),('D',ds)]:
            result[f'graph_{label}_product_d{distance}']=float((v[ii]*v[jj]).mean()) if len(ii) else 0.
    return result

def feature_matrices(frame):
    """Return base and topology matrices in input row order."""
    rows=frame.copy()
    for name in ['n_terminal','c_terminal']:
        rows[name]=rows[name].fillna('')
    if rows.sequence.isna().any() or any(len(s)<2 or set(s.upper())-set(AA) for s in rows.sequence):
        raise ValueError('Expected curated standard-residue sequences of length >=2')
    values=rows.simple_head_tail_cycle.astype(str).str.lower()
    if not values.isin(['true','false','1','0']).all():
        raise ValueError('Ambiguous cyclic-identity flag')
    rows['simple_head_tail_cycle']=values.isin(['true','1'])
    entities=rows.drop_duplicates('entity_id').reset_index(drop=True)
    base=pd.DataFrame([descriptor(r)[0] for r in entities.itertuples(index=False)],index=entities.entity_id)
    extra=pd.DataFrame([topology(r) for r in entities.itertuples(index=False)],index=entities.entity_id)
    if base.shape[1]!=510 or extra.shape[1]!=80:
        raise ValueError('Unexpected feature dimensions')
    # Original training read these matrices from CSV. Retain that numerical
    # boundary: float parsing can affect tie-breaking in tree splits even when
    # the differences are only around machine precision.
    base=pd.read_csv(StringIO(base.to_csv(index=False)))
    extra=pd.read_csv(StringIO(extra.to_csv(index=False)))
    lookup={entity:i for i,entity in enumerate(entities.entity_id)}
    indices=[lookup[entity] for entity in rows.entity_id]
    return base.iloc[indices].reset_index(drop=True),extra.iloc[indices].reset_index(drop=True)
