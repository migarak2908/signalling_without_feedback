import jax
import jax.numpy as jnp
import numpy as np

from signalling import StageAConfig, StageBConfig
from signalling import attention as att
from signalling import metrics as mt
from signalling.scenes import pair_scenes, single_scenes
from signalling.stage_a import make_generation_step
from signalling.stage_b import make_sweep, round_step


def test_param_count():
    assert att.N_PARAMS == 41


def test_attention_sums_to_one():
    theta = att.init_genomes(jax.random.key(0), (), 0.5)
    feats, _, _ = single_scenes(jax.random.key(1), 50, 0.5, 3, 0.2)
    rho = att.attention(theta, feats)
    assert rho.shape == (50, 3)
    np.testing.assert_allclose(rho.sum(-1), 1.0, rtol=1e-5)


def test_marked_rate():
    q, m = 0.5, 3
    _, r, marked = single_scenes(jax.random.key(0), 20000, q, m, 0.2)
    assert abs(float(jnp.mean(r == marked)) - (q + (1 - q) / m)) < 0.02


def test_pair_scene_sharing():
    _, _, _, mi, mj = pair_scenes(jax.random.key(0), 20000, 0.0, 1.0, 3, 0.2)
    assert bool(jnp.all(mi == mj))
    _, _, _, mi, mj = pair_scenes(jax.random.key(0), 20000, 0.0, 0.0, 3, 0.2)
    assert abs(float(jnp.mean(mi == mj)) - 1 / 3) < 0.02


def test_metrics_limits():
    n, s, m = 5, 3, 3
    uniform = jnp.zeros((n, s, m))
    assert abs(float(mt.convention_metrics(uniform)[1])) < 1e-6
    assert abs(float(mt.variability(uniform))) < 1e-6

    perfect = jnp.tile(20.0 * jnp.eye(s), (n, 1, 1))  # same one-to-one code for all
    _, G, V = mt.convention_metrics(perfect)
    assert float(G) > 0.999 and float(V) < 1e-6


def test_alignment_identical_and_independent():
    rho = jax.nn.softmax(jax.random.normal(jax.random.key(0), (5000, 3)), -1)
    other = jax.nn.softmax(jax.random.normal(jax.random.key(1), (5000, 3)), -1)
    assert abs(float(mt.alignment(rho, rho)) - 1.0) < 1e-5
    assert abs(float(mt.alignment(rho, other))) < 0.05


def test_ga_step_keeps_elites_best_first():
    cfg = StageAConfig(q_values=(0.5,), n_seeds=2, pop_size=20, n_elite=2, n_scenes=100)
    pops = att.init_genomes(jax.random.key(0), (1, 2, 20), 0.5)
    new, fit = make_generation_step(cfg)(pops, jax.random.key(1), jnp.array([0.5]))
    assert new.shape == pops.shape
    assert bool(jnp.all(jnp.diff(fit, axis=-1) <= 0))  # sorted, best first
    # every elite row is an unchanged member of the old population
    for k in range(2):
        for e in range(2):
            assert bool(jnp.any(jnp.all(pops[0, k] == new[0, k, e], axis=-1)))


def test_round_updates_only_receiver():
    cfg = StageBConfig(n_agents=4)
    p = {"q": 0.5, "sigma": 0.5, "eta": 0.1, "delta": 0.0, "tau": 1.0,
         "theta": att.init_genomes(jax.random.key(0), (), 0.5)}
    W = jax.random.normal(jax.random.key(1), (4, 3, 3))
    W2 = round_step(W, jax.random.key(2), p, cfg)
    changed = jnp.any(W2 != W, axis=(1, 2))
    assert int(changed.sum()) == 1


def test_sweep_shapes():
    cfg = StageBConfig(n_agents=4, n_rounds=300, n_runs=2)
    settings = {"q": jnp.array([0.5, 0.75]), "sigma": jnp.array([0.0, 1.0]),
                "eta": jnp.full(2, 0.1), "delta": jnp.zeros(2), "tau": jnp.ones(2),
                "theta": att.init_genomes(jax.random.key(0), (2,), 0.5)}
    keys = jax.random.split(jax.random.key(1), 4).reshape(2, 2)
    W, mets = make_sweep(cfg)(keys, settings)
    assert W.shape == (2, 2, 4, 3, 3)
    assert mets["G"].shape == (2, 2, 4)  # round 0 plus 3 measurements
