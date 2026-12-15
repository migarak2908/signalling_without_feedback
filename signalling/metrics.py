"""Convention and attention metrics. All functions are pure JAX and jit-safe."""

import jax
import jax.numpy as jnp

_EPS = 1e-12


def signal_probs(W):
    """phi[l, s, m] = softmax(W_l[:, m])[s]; W has shape [N, S, M]."""
    return jax.nn.softmax(W, axis=1)


def blind_success(W):
    """p_s averaged over ordered pairs i != j, objects uniform.

    p_ij = (1/M) sum_m sum_s phi_i(s|m) * phi_j(s|m) / sum_mu phi_j(s|mu)
    """
    phi = signal_probs(W)
    n, _, m = phi.shape
    decode = phi / jnp.sum(phi, axis=2, keepdims=True)  # receiver j's s -> m
    p = jnp.einsum("ism,jsm->ij", phi, decode) / m
    return (jnp.sum(p) - jnp.trace(p)) / (n * (n - 1))


def communicative_gain(p_s, n_signals, n_objects):
    """G = (M p_s - 1) / (S - 1)."""
    return (n_objects * p_s - 1.0) / (n_signals - 1.0)


def variability(W):
    """V: per object m, sum_s Var_l[phi] / (1 - sum_s E_l[phi]^2), mean over m."""
    phi = signal_probs(W)
    mean = jnp.mean(phi, axis=0)  # [S, M]
    var = jnp.var(phi, axis=0)  # [S, M]
    num = jnp.sum(var, axis=0)
    den = 1.0 - jnp.sum(mean ** 2, axis=0)
    v_m = jnp.where(den > _EPS, num / jnp.maximum(den, _EPS), 0.0)
    return jnp.mean(v_m)


def convention_metrics(W):
    """Returns (p_s, G, V) for one population."""
    _, s, m = W.shape
    p_s = blind_success(W)
    return p_s, communicative_gain(p_s, s, m), variability(W)


def certainty(rho):
    """C = sum_m Var[rho(m)] / (1 - sum_m E[rho(m)]^2); rho [n_scenes, M]."""
    var = jnp.var(rho, axis=0)
    mean = jnp.mean(rho, axis=0)
    return jnp.sum(var) / (1.0 - jnp.sum(mean ** 2))


def alignment(rho_i, rho_j):
    """A = sum_m Cov[rho_i(m), rho_j(m)] / sum_m sqrt(Var[rho_i(m)] Var[rho_j(m)])."""
    di = rho_i - jnp.mean(rho_i, axis=0)
    dj = rho_j - jnp.mean(rho_j, axis=0)
    cov = jnp.mean(di * dj, axis=0)
    norm = jnp.sqrt(jnp.mean(di ** 2, axis=0) * jnp.mean(dj ** 2, axis=0))
    return jnp.sum(cov) / jnp.maximum(jnp.sum(norm), _EPS)


def gamma(C, A, V):
    """Gamma = C (1 - V) (A - (1 - V) / (1 + V))."""
    return C * (1.0 - V) * (A - (1.0 - V) / (1.0 + V))
