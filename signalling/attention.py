"""Attention network as a pure function of a flat 41-parameter vector.

The same network scores every object: 3 features -> 8 tanh units -> 1 score.
Attention is the softmax of the scores over objects.
"""

import jax
import jax.numpy as jnp

N_FEATURES = 3
N_HIDDEN = 8
N_PARAMS = N_FEATURES * N_HIDDEN + N_HIDDEN + N_HIDDEN + 1  # 41


def unpack(theta):
    i = 0
    w1 = theta[i:i + N_FEATURES * N_HIDDEN].reshape(N_FEATURES, N_HIDDEN)
    i += N_FEATURES * N_HIDDEN
    b1 = theta[i:i + N_HIDDEN]
    i += N_HIDDEN
    w2 = theta[i:i + N_HIDDEN]
    i += N_HIDDEN
    b2 = theta[i]
    return w1, b1, w2, b2


def scores(theta, feats):
    """feats [..., M, 3] -> scores [..., M]."""
    w1, b1, w2, b2 = unpack(theta)
    h = jnp.tanh(feats @ w1 + b1)
    return h @ w2 + b2


def object_score(theta, f):
    """Score of a single object, f [3] -> scalar (used for feature gradients)."""
    return scores(theta, f[None, :])[0]


def attention(theta, feats):
    """feats [..., M, 3] -> rho [..., M], sums to 1 over objects."""
    return jax.nn.softmax(scores(theta, feats), axis=-1)


def log_attention(theta, feats):
    return jax.nn.log_softmax(scores(theta, feats), axis=-1)


def init_genomes(key, shape, sd):
    """Genomes drawn N(0, sd^2), shape (*shape, 41)."""
    return sd * jax.random.normal(key, (*shape, N_PARAMS), dtype=jnp.float32)
