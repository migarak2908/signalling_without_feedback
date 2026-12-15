"""Stage B: cultural run with no selection and no feedback.

A run is a nested lax.scan (outer over measurement blocks, inner over the rounds
in a block). Runs are vmapped, and so are sweep settings, all inside one jit.
"""

import functools
import itertools
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import attention as att
from . import metrics as mt
from .config import StageBConfig
from .io_utils import save_json, save_npz
from .scenes import pair_scene, pair_scenes


def build_settings(cfg: StageBConfig, q_genomes, genomes):
    """Full grid of swept parameters. Returns dict of arrays with leading axis n_settings."""
    rows = list(itertools.product(cfg.q_values, cfg.sigma_values, cfg.eta_values,
                                  cfg.delta_values, cfg.tau_values))
    thetas = []
    for q, *_ in rows:
        match = np.where(np.isclose(q_genomes, q))[0]
        if match.size == 0:
            raise ValueError(f"no Stage A genome for q={q}; available: {list(q_genomes)}")
        thetas.append(genomes[match[0]])
    cols = np.asarray(rows, np.float32)
    return {
        "q": cols[:, 0], "sigma": cols[:, 1], "eta": cols[:, 2],
        "delta": cols[:, 3], "tau": cols[:, 4],
        "theta": np.stack(thetas).astype(np.float32),
    }


def round_step(W, key, p, cfg):
    """One signalling round. W [N, S, M]; p holds this setting's parameters."""
    n, s_dim, m_dim = cfg.n_agents, cfg.n_signals, cfg.n_objects
    k_i, k_j, k_scene, k_sig = jax.random.split(key, 4)
    i = jax.random.randint(k_i, (), 0, n)
    j = (i + jax.random.randint(k_j, (), 1, n)) % n  # uniform over j != i
    f_i, f_j, _, _, _ = pair_scene(k_scene, p["q"], p["sigma"], m_dim, cfg.feature_noise)
    rho_i = att.attention(p["theta"], f_i)
    rho_j = att.attention(p["theta"], f_j)

    # Signaller samples; it does not learn.
    s = jax.random.categorical(k_sig, (W[i] @ rho_i) / p["tau"])

    # Receiver interprets the signal with its own world model.
    W_j = W[j]
    lik = jax.nn.softmax(W_j, axis=0)[s]  # [M]
    post = rho_j * lik
    post = post / jnp.sum(post)

    # Receiver learns to predict s from its updated attention (no knowledge of r).
    pred = jax.nn.softmax(W_j @ post)
    target = jax.nn.one_hot(s, s_dim, dtype=jnp.float32)
    W_j = (1.0 - p["delta"]) * W_j + p["eta"] * jnp.outer(target - pred, post)
    return W.at[j].set(W_j)


def single_run(key, p, cfg):
    """One run from W = 0. Returns (W_final, metrics dict of [n_blocks + 1])."""
    n_blocks = cfg.n_rounds // cfg.measure_every
    W0 = jnp.zeros((cfg.n_agents, cfg.n_signals, cfg.n_objects), jnp.float32)

    def inner(W, k):
        return round_step(W, k, p, cfg), None

    def outer(W, k):
        W, _ = jax.lax.scan(inner, W, jax.random.split(k, cfg.measure_every))
        return W, mt.convention_metrics(W)

    W_final, (p_s, G, V) = jax.lax.scan(outer, W0, jax.random.split(key, n_blocks))
    p0, G0, V0 = mt.convention_metrics(W0)
    cat = lambda a, b: jnp.concatenate([a[None], b])
    return W_final, {"p_s": cat(p0, p_s), "G": cat(G0, G), "V": cat(V0, V)}


def make_sweep(cfg):
    """Jitted: keys [n_settings, n_runs], settings dict -> (W_final, metrics)."""
    run = functools.partial(single_run, cfg=cfg)
    over_runs = jax.vmap(run, in_axes=(0, None))
    over_settings = jax.vmap(over_runs, in_axes=(0, 0))
    return jax.jit(over_settings)


def make_attention_stats(cfg):
    """Jitted: certainty C and alignment A per setting, from fresh pair scenes."""

    def stats(key, p):
        f_i, f_j, _, _, _ = pair_scenes(key, cfg.n_alignment_scenes, p["q"], p["sigma"],
                                        cfg.n_objects, cfg.feature_noise)
        rho_i = att.attention(p["theta"], f_i)
        rho_j = att.attention(p["theta"], f_j)
        return mt.certainty(rho_i), mt.alignment(rho_i, rho_j)

    return jax.jit(jax.vmap(stats, in_axes=(0, 0)))


gamma_jit = jax.jit(mt.gamma)


def load_stage_a(stage_a_dir):
    data = np.load(os.path.join(stage_a_dir, "stage_a_results.npz"))
    return data["q_values"], data["best_genomes"]


def run_stage_b(cfg: StageBConfig, out_dir, stage_a_dir=None, genomes=None,
                q_genomes=None, verbose=True):
    """Run the full sweep and save results. Genomes come from stage_a_dir or are passed in."""
    os.makedirs(out_dir, exist_ok=True)
    if genomes is None:
        q_genomes, genomes = load_stage_a(stage_a_dir)
    settings_np = build_settings(cfg, np.asarray(q_genomes), np.asarray(genomes))
    settings = {k: jnp.asarray(v) for k, v in settings_np.items()}
    n_set, n_runs = settings_np["q"].shape[0], cfg.n_runs

    key = jax.random.key(cfg.seed)
    k_runs, k_stats = jax.random.split(key)
    run_keys = jax.random.split(k_runs, n_set * n_runs).reshape(n_set, n_runs)

    sweep = make_sweep(cfg)
    t0 = time.perf_counter()
    compiled = sweep.lower(run_keys, settings).compile()
    compile_s = time.perf_counter() - t0
    if verbose:
        print(f"[stage B] compiled sweep in {compile_s:.2f}s "
              f"({n_set} settings x {n_runs} runs x {cfg.n_rounds} rounds)")

    t0 = time.perf_counter()
    W_final, mets = compiled(run_keys, settings)
    jax.block_until_ready((W_final, mets))
    run_s = time.perf_counter() - t0
    per_run_s = run_s / (n_set * n_runs)
    if verbose:
        print(f"[stage B] all runs in {run_s:.2f}s -> {per_run_s * 1e3:.2f} ms per run "
              f"(amortised over {n_set * n_runs} vmapped runs)")

    C, A = make_attention_stats(cfg)(jax.random.split(k_stats, n_set), settings)
    Gam = gamma_jit(C[:, None, None], A[:, None, None], mets["V"])

    mets = {k: np.asarray(v) for k, v in mets.items()}
    C, A, Gam = np.asarray(C), np.asarray(A), np.asarray(Gam)
    measure_rounds = np.arange(0, cfg.n_rounds + 1, cfg.measure_every)

    timing = {"compile_s": compile_s, "total_run_s": run_s, "s_per_run": per_run_s,
              "n_runs_total": n_set * n_runs}
    per_setting = []
    for k in range(n_set):
        per_setting.append({
            **{name: float(settings_np[name][k]) for name in
               ("q", "sigma", "eta", "delta", "tau")},
            "certainty_C": float(C[k]), "alignment_A": float(A[k]),
            "final_G_mean": float(mets["G"][k, :, -1].mean()),
            "final_G_sd": float(mets["G"][k, :, -1].std()),
            "final_p_s_mean": float(mets["p_s"][k, :, -1].mean()),
            "final_V_mean": float(mets["V"][k, :, -1].mean()),
            "final_V_sd": float(mets["V"][k, :, -1].std()),
            "final_Gamma_mean": float(Gam[k, :, -1].mean()),
        })
    summary = {"config": cfg.to_dict(), "stage_a_dir": stage_a_dir, "timing": timing,
               "per_setting": per_setting}

    save_npz(os.path.join(out_dir, "stage_b_results.npz"),
             measure_rounds=measure_rounds,
             **{f"setting_{k}": v for k, v in settings_np.items()},
             p_s=mets["p_s"], G=mets["G"], V=mets["V"], Gamma=Gam,
             certainty_C=C, alignment_A=A, W_final=np.asarray(W_final))
    save_json(os.path.join(out_dir, "stage_b_summary.json"), summary)

    if verbose:
        print_stage_b_summary(summary)
    return {"summary": summary, "settings": settings_np, "measure_rounds": measure_rounds,
            "G": mets["G"], "V": mets["V"], "p_s": mets["p_s"], "Gamma": Gam,
            "C": C, "A": A, "W_final": np.asarray(W_final)}


def print_stage_b_summary(summary):
    print(f"[stage B] {'q':>5} {'sigma':>6} {'eta':>5} {'delta':>6} {'tau':>5} | "
          f"{'C':>6} {'A':>6} | {'G final':>14} {'V final':>14} {'Gamma':>8}")
    for e in summary["per_setting"]:
        print(f"[stage B] {e['q']:5.2f} {e['sigma']:6.2f} {e['eta']:5.2f} "
              f"{e['delta']:6.3f} {e['tau']:5.2f} | {e['certainty_C']:6.3f} "
              f"{e['alignment_A']:6.3f} | {e['final_G_mean']:6.3f} ± {e['final_G_sd']:5.3f} "
              f"{e['final_V_mean']:6.3f} ± {e['final_V_sd']:5.3f} "
              f"{e['final_Gamma_mean']:8.4f}")
