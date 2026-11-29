import numpy as np
from vn2_from_scratch import sku_policy as s
from vn2_from_scratch.batch_policy import score_scenarios, scenario_arrays

def test_series_cost_sums_to_existing_simulator():
    rng=np.random.default_rng(42)
    n=12
    demand,opening=scenario_arrays([(rng.poisson(3,(8,n)).astype(float),tuple(rng.uniform(0,5,n) for _ in range(3))) for _ in range(9)])
    target=rng.uniform(0,10,(6,n))
    for fc in (None,rng.uniform(0,5,(6,n,3))):
        nominal,stress=s.series_cost(target,demand,opening,fc)
        np.testing.assert_allclose(stress.sum(),score_scenarios(target,demand,opening,fc)["cost"],atol=1e-8)
        np.testing.assert_allclose(nominal.sum(),score_scenarios(target,demand[:,::3],tuple(a[::3] for a in opening),fc)["cost"],atol=1e-8)

def test_policy_selection_is_cost_only_and_chronological():
    costs=np.array([[[0.,10.],[10.,0.]]]*8)
    groups=np.array([0,0])
    result=s.select_modes(costs,groups)
    assert result["selected"]==0.
    np.testing.assert_array_equal(result["choices"],[0,1])
    assert result["prequential"][0]["cost"]==10
    assert result["prequential"][2]["cost"]==0
    altered=costs.copy()
    altered[-1]=100
    np.testing.assert_array_equal(s.choose(costs[:-1],groups,.5),s.choose(altered[:-1],groups,.5))
