"""Small deterministic checks of experimental constrained beam search."""
import numpy as np
from solver.search.beam_experiment import beam

def test_beam_respects_cost_duration_and_blocked_nodes():
    # 1->2->4 is cheaper but arrives too early; 1->3->4 meets timing.
    offsets=np.array([0,0,2,3,4,4],np.int64)
    targets=np.array([2,3,4,4],np.int32)
    means=np.array([.0005,.001,.0005,.001],np.float32)
    variances=np.array([.00005,.0001,.00005,.0001],np.float32)
    end_edges=np.array([-1,-1,2,3,-1],np.int32)
    blocked=np.zeros(5,np.bool_)
    blocked[4]=True
    def run(lo,hi):
        return beam(offsets,targets,means,variances,np.array([1],np.int32),
            end_edges,blocked,1.,lo,hi,3,3,.05,np.zeros(5,np.float32),.8,0.,42)
    row,cost=run(.0019,.0021)
    np.testing.assert_array_equal(row,[1,3,0])
    assert np.isclose(cost,.0002)
    row,cost=run(.0009,.0011)
    np.testing.assert_array_equal(row,[1,2,0])
    assert np.isclose(cost,.0001)
    blocked[3]=True
    row,_=run(.0019,.0021)
    assert not np.any(row)
