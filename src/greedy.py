"""Exact forward selection: all unseen pairs, ranked by validation accuracy only."""
from itertools import combinations

def best_addition(selected, d, score, width=2, observe=None):
    remaining=[j for j in range(d) if j not in selected]
    if len(remaining)<width:
        return None
    best=None;count=0
    for move in combinations(remaining,width):
        cols=tuple(sorted((*selected,*move)))
        metric=score(cols);count+=1
        # Enumeration is lexicographic: an accuracy tie keeps the first pair.
        if best is None or metric['accuracy']>best['metric']['accuracy']:
            best=dict(added=list(move),columns=list(cols),metric=metric)
        if observe:observe(count,move,metric)
    best['candidates_evaluated']=count
    return best

def pair_path(d,score,threshold,on_step=None,observe=None):
    selected=[];trace=[]
    while d-len(selected)>=2:
        best=best_addition(selected,d,score,2,observe)
        selected=best['columns'];trace.append(best)
        if on_step:on_step(trace)
        if best['metric']['accuracy']>=threshold-1e-12:
            return trace,True
    return trace,False
