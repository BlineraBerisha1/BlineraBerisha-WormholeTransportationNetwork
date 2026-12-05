"""Experimental resource-constrained beam search; original evaluator unchanged."""
import argparse, time
from pathlib import Path
import numpy as np
from numba import njit
from solver.search.alns import CompetitiveSolver
from solver.model.chromosome import to_paths,to_chromosome
from solver.heuristics.route_builder import _node_potentials

@njit(cache=True)
def beam(offsets, targets, means, variances, origins, end_edges, blocked,
         direction, required, upper, limit, width, price, potential, discount, noise, seed):
    np.random.seed(seed)
    N=len(offsets)-1
    nodes=np.zeros(width,np.int32)
    costs=np.zeros(width,np.float64)
    times=np.zeros(width,np.float64)
    paths=np.zeros((width,limit),np.int32)
    visited=np.zeros((width,N),np.bool_)
    count=0
    for o in origins:
        if blocked[o]: continue
        nodes[count]=o
        visited[count,o]=True
        paths[count,0]=o
        count+=1
        if count==width:break
    best=1e100
    result=np.zeros(limit,np.int32)
    # best incoming label for each node
    for depth in range(1,limit+1):
        if count==0: break
        rank=np.full(N,1e100)
        parent=np.full(N,-1,np.int32)
        choice=np.full(N,-1,np.int32)
        for i in range(count):
            u=nodes[i]
            j=end_edges[u]
            if j>=0:
                progress=times[i]+direction*means[j]
                v=costs[i]+variances[j]
                if required<=progress<=upper and v<best:
                    best=v
                    result[:]=0
                    result[:depth]=paths[i,:depth]
            if depth==limit or costs[i]>=best:continue
            for j in range(offsets[u],offsets[u+1]):
                v=targets[j]
                if blocked[v] or visited[i,v]:continue
                c=costs[i]+variances[j]
                t=times[i]+direction*means[j]
                if c>=best or t+.002*(limit-depth)<required:continue
                r=c-price*t+discount*potential[v]+noise*np.random.random()
                if r<rank[v]:
                    rank[v]=r
                    parent[v]=i
                    choice[v]=j
        if depth==limit:break
        ids=np.argsort(rank)[:width]
        next_nodes=np.zeros_like(nodes)
        next_costs=np.zeros_like(costs)
        next_times=np.zeros_like(times)
        next_paths=np.zeros_like(paths)
        next_vis=np.zeros_like(visited)
        count=0
        for v in ids:
            i=parent[v]
            if i<0:break
            j=choice[v]
            next_nodes[count]=v
            next_costs[count]=costs[i]+variances[j]
            next_times[count]=times[i]+direction*means[j]
            next_paths[count,:depth]=paths[i,:depth]
            next_paths[count,depth]=v
            next_vis[count]=visited[i]
            next_vis[count,v]=True
            count+=1
        nodes,costs,times,paths,visited=next_nodes,next_costs,next_times,next_paths,next_vis
    return result,best

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--resume',type=Path,default=Path('results/best_solution.npy'))
    p.add_argument('--output-dir',type=Path,default=Path('beam_results'))
    p.add_argument('--minutes',type=float,default=3)
    p.add_argument('--width',type=int,default=96)
    p.add_argument('--target',type=float,default=299.99)
    p.add_argument('--iterations',type=int,default=None,help='Optional deterministic trial limit')
    p.add_argument('--seed',type=int,default=112)
    args=p.parse_args()
    if args.output_dir.exists(): raise ValueError('Use a new output directory')
    s=CompetitiveSolver(Path('data/database.npz'),args.output_dir,args.seed)
    s.init([args.resume])
    g=s.graph
    deadline=time.monotonic()+args.minutes*60
    step=0
    while time.monotonic()<deadline and s.best>=args.target and (args.iterations is None or step<args.iterations):
        paths=to_paths(s.best_x,s.sparse)
        score=s.proxy.score(paths)
        ship=int(np.argmax(score.costs))
        other=np.delete(score.arrival,ship)
        lo=float(other.max()-g.window+.00008)
        hi=float(other.min()+g.window-.00008)
        delay=float(g.delays[ship])
        direction=1. if delay<lo else -1.
        required,upper=(lo-delay,hi-delay) if direction>0 else (delay-hi,delay-lo)
        blocked=s.occupancy(s.best_x,exclude=ship)>0
        blocked[g.destination]=True
        price=float(s.rng.choice([.045,.05,.055,.06,.065,.07,.075,.08,.09,.1,.11]))
        discount=float(s.rng.choice([.65,.8,.9,.95]))
        noise=float(s.rng.choice([0.,.00001,.00003,.00005]))
        pot=_node_potentials(g.offsets,g.targets,g.means,g.variances,price,direction,discount,20)
        row,cost=beam(g.offsets,g.targets,g.means,g.variances,g.origins[ship],g.dest_edges,blocked,direction,required,upper,g.jump_limit,args.width,price,pot,discount,noise,int(s.rng.integers(2**31-1)))
        step+=1
        print('beam',step,'ship',ship+1,'cost',cost*10000,'price',price,'discount',discount,'len',np.count_nonzero(row),flush=True)
        if np.any(row):
            paths[ship]=row[row!=0]
            s.evaluate(to_chromosome(paths,s.sparse),'resource constrained beam search')
    s._save('final_official_validation')
    print('FINAL',s.official(s.best_x),flush=True)
if __name__=='__main__':main()
