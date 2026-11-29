from types import SimpleNamespace
import numpy as np
from vn2_from_scratch import evolutionary_policy as e
from vn2_from_scratch import opus_research as op
from vn2_from_scratch.batch_policy import scenario_arrays, score_scenarios
from vn2_from_scratch.simulator import simulate

def test_policy_has_28_parameters_and_causal_exact_cost():
    rng = np.random.default_rng(42)
    n = 12
    arrays = {"actual":rng.poisson(3,(24,n,3)).astype(float)}
    arrays.update({"outer_"+k:rng.uniform(0,5,(6,n,3)) for k in op.COMPONENT_KEYS})
    arrays.update({"inner_"+k:rng.uniform(0,5,(24,n,3)) for k in op.COMPONENT_KEYS})
    model = SimpleNamespace(c=rng.poisson(2,(n,160)).astype(float))
    policy = e.ExpandedPolicy(arrays,model,63)
    assert len(e.PARAMETERS) == len(e.BOUNDS) == 28
    x = e.DEFAULT.copy()
    scenarios=[(rng.poisson(3,(8,n)).astype(float),tuple(rng.uniform(0,5,n) for _ in range(3))) for _ in range(3)]
    demand,opening=scenario_arrays(scenarios)
    target,fc=policy.target(x)
    score=score_scenarios(target,demand,opening,fc)
    results=[]
    for d,o in scenarios:
        orders=policy.orders(x,d,o)
        changed=d.copy()
        changed[2:]+=100
        np.testing.assert_array_equal(orders[:3],policy.orders(x,changed,o)[:3])
        results.append(simulate(orders,d,*o).scored_cost)
    np.testing.assert_allclose(score["cost"],np.mean(results),atol=1e-8,rtol=0)
    altered=model.c.copy()
    altered[:,63:]+=100
    other=e.ExpandedPolicy(arrays,SimpleNamespace(c=altered),63)
    for a,b in zip(policy.target(x),other.target(x)):
        np.testing.assert_array_equal(a,b)

def test_evolution_is_reproducible_bounded_and_cost_only():
    def objective(x):
        return float(np.sum((x-e.DEFAULT)**2))
    first=e.optimize(objective, population=8, generations=2, seed=7)
    second=e.optimize(objective, population=8, generations=2, seed=7)
    assert first["evaluations"]==24
    assert first["cost"]==0
    np.testing.assert_array_equal(first["parameters"],second["parameters"])
    assert np.all(first["parameters"]>=np.array(e.BOUNDS)[:,0])
    assert np.all(first["parameters"]<=np.array(e.BOUNDS)[:,1])
