"""Scene generation. Objects stay in fixed slots: slot m is always object m."""

import jax
import jax.numpy as jnp


def draw_marked(key, r, q, n_objects):
    """Marked object: r with probability q, otherwise uniform over all objects."""
    k_keep, k_other = jax.random.split(key)
    keep = jax.random.bernoulli(k_keep, q)
    other = jax.random.randint(k_other, (), 0, n_objects)
    return jnp.where(keep, r, other)


def draw_features(key, marked, n_objects, feature_noise):
    """Features [M, 3]: f1 = marked indicator + noise, f2 and f3 = N(0, 1)."""
    k_noise, k_dist = jax.random.split(key)
    f1 = (jnp.arange(n_objects) == marked).astype(jnp.float32)
    f1 = f1 + feature_noise * jax.random.normal(k_noise, (n_objects,), dtype=jnp.float32)
    distractors = jax.random.normal(k_dist, (n_objects, 2), dtype=jnp.float32)
    return jnp.concatenate([f1[:, None], distractors], axis=1)


def single_scene(key, q, n_objects, feature_noise):
    """Stage A scene for one agent. Returns (feats [M, 3], r, marked)."""
    k_r, k_mark, k_feat = jax.random.split(key, 3)
    r = jax.random.randint(k_r, (), 0, n_objects)
    marked = draw_marked(k_mark, r, q, n_objects)
    feats = draw_features(k_feat, marked, n_objects, feature_noise)
    return feats, r, marked


def pair_scene(key, q, sigma, n_objects, feature_noise):
    """Stage B scene for two agents.

    With probability sigma both agents see one shared marked object; otherwise
    each draws its own marked object by the Stage A rule. Noise and distractors
    are always drawn separately per agent.
    Returns (feats_i, feats_j, r, marked_i, marked_j).
    """
    k_r, k_shared, k_ms, k_mi, k_mj, k_fi, k_fj = jax.random.split(key, 7)
    r = jax.random.randint(k_r, (), 0, n_objects)
    shared = jax.random.bernoulli(k_shared, sigma)
    m_shared = draw_marked(k_ms, r, q, n_objects)
    m_i = jnp.where(shared, m_shared, draw_marked(k_mi, r, q, n_objects))
    m_j = jnp.where(shared, m_shared, draw_marked(k_mj, r, q, n_objects))
    f_i = draw_features(k_fi, m_i, n_objects, feature_noise)
    f_j = draw_features(k_fj, m_j, n_objects, feature_noise)
    return f_i, f_j, r, m_i, m_j


def single_scenes(key, n, q, n_objects, feature_noise):
    keys = jax.random.split(key, n)
    return jax.vmap(single_scene, in_axes=(0, None, None, None))(
        keys, q, n_objects, feature_noise)


def pair_scenes(key, n, q, sigma, n_objects, feature_noise):
    keys = jax.random.split(key, n)
    return jax.vmap(pair_scene, in_axes=(0, None, None, None, None))(
        keys, q, sigma, n_objects, feature_noise)
