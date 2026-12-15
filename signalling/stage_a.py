"""Stage A: evolve the attention network with a truncation GA.

One jitted function advances every population (all q values x all seeds) by one
generation. The generation loop itself is a Python loop around that function.
"""

import functools
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import attention as att
from .config import StageAConfig
from .io_utils import save_json, save_npz
from .scenes import single_scenes


def fitness(theta, feats, r):
    """Mean log rho[r] over a batch of scenes. feats [B, M, 3], r [B]."""
    log_rho = att.log_attention(theta, feats)
    return jnp.mean(jnp.take_along_axis(log_rho, r[:, None], axis=1))


def _ga_step(pop, key, q, cfg):
    """One generation for one population [P, 41]."""
    k_scene, k_mut = jax.random.split(key)
    feats, r, _ = single_scenes(k_scene, cfg.n_scenes, q, cfg.n_objects, cfg.feature_noise)
    fit = jax.vmap(fitness, in_axes=(0, None, None))(pop, feats, r)
    order = jnp.argsort(-fit)
    elites = pop[order[:cfg.n_elite]]  # best first
    n_children = cfg.pop_size - cfg.n_elite
    parents = elites[jnp.arange(n_children) % cfg.n_elite]
    children = parents + cfg.mutation_sd * jax.random.normal(
        k_mut, parents.shape, dtype=jnp.float32)
    new_pop = jnp.concatenate([elites, children], axis=0)
    return new_pop, fit[order]


def make_generation_step(cfg):
    """Jitted step: pops [Q, K, P, 41], key, q [Q] -> (new pops, sorted fitness [Q, K, P])."""
    n_q, n_seeds = len(cfg.q_values), cfg.n_seeds
    step_one = functools.partial(_ga_step, cfg=cfg)
    over_seeds = jax.vmap(step_one, in_axes=(0, 0, None))
    over_q = jax.vmap(over_seeds, in_axes=(0, 0, 0))

    @jax.jit
    def step(pops, key, q):
        keys = jax.random.split(key, n_q * n_seeds).reshape(n_q, n_seeds)
        return over_q(pops, keys, q)

    return step


def optimal_fitness(q, n_objects):
    """Expected log rho[r] for the Bayes-optimal attention given the marked object."""
    a = q + (1.0 - q) / n_objects
    b = (1.0 - a) / (n_objects - 1)
    return a * np.log(a) + (1.0 - a) * np.log(b) if b > 0 else a * np.log(a)


def make_analysis(cfg):
    """Jitted report for genomes [Q, K, 41] on held-out scenes."""
    grad_score = jax.grad(att.object_score, argnums=1)

    def analyse(theta, key, q):
        feats, r, marked = single_scenes(key, cfg.n_eval_scenes, q, cfg.n_objects,
                                         cfg.feature_noise)
        rho = att.attention(theta, feats)
        idx = jnp.arange(feats.shape[0])
        grads = jax.vmap(jax.vmap(grad_score, in_axes=(None, 0)), in_axes=(None, 0))(
            theta, feats)  # [B, M, 3]
        return {
            "fitness": fitness(theta, feats, r),
            "attention_on_marked": jnp.mean(rho[idx, marked]),
            "attention_on_relevant": jnp.mean(rho[idx, r]),
            "mean_abs_grad": jnp.mean(jnp.abs(grads), axis=(0, 1)),
        }

    over_seeds = jax.vmap(analyse, in_axes=(0, None, None))  # same scenes for all seeds
    over_q = jax.vmap(over_seeds, in_axes=(0, 0, 0))
    return jax.jit(over_q)


def run_stage_a(cfg: StageAConfig, out_dir, verbose=True, log_every=25):
    """Evolve, report and save. Returns a dict with best genomes and summary."""
    os.makedirs(out_dir, exist_ok=True)
    n_q, n_seeds = len(cfg.q_values), cfg.n_seeds
    q = jnp.asarray(cfg.q_values, dtype=jnp.float32)

    key = jax.random.key(cfg.seed)
    key, k_init = jax.random.split(key)
    pops = att.init_genomes(k_init, (n_q, n_seeds, cfg.pop_size), cfg.init_sd)

    step = make_generation_step(cfg)
    t0 = time.perf_counter()
    compiled = step.lower(pops, key, q).compile()
    compile_s = time.perf_counter() - t0
    if verbose:
        print(f"[stage A] compiled generation step in {compile_s:.2f}s "
              f"({n_q} q x {n_seeds} seeds x {cfg.pop_size} genomes)")

    best_hist = np.zeros((cfg.n_generations, n_q, n_seeds), np.float32)
    mean_hist = np.zeros_like(best_hist)
    gen_times = np.zeros(cfg.n_generations)
    for g in range(cfg.n_generations):
        key, sub = jax.random.split(key)
        t = time.perf_counter()
        pops, fit_sorted = compiled(pops, sub, q)
        fit_sorted.block_until_ready()
        gen_times[g] = time.perf_counter() - t
        fit_np = np.asarray(fit_sorted)
        best_hist[g] = fit_np[..., 0]
        mean_hist[g] = fit_np.mean(axis=-1)
        if verbose and (g % log_every == 0 or g == cfg.n_generations - 1):
            print(f"[stage A] gen {g:4d}  best fitness per q (mean over seeds): "
                  + ", ".join(f"q={qq:.2f}: {b:.4f}" for qq, b in
                              zip(cfg.q_values, best_hist[g].mean(axis=1)))
                  + f"  ({gen_times[g] * 1e3:.1f} ms/gen)")

    # Row 0 of each population is the best genome of the last evaluated generation.
    best_per_seed = pops[:, :, 0, :]
    key, k_eval = jax.random.split(key)
    analyse = make_analysis(cfg)
    report = jax.tree_util.tree_map(
        np.asarray, analyse(best_per_seed, jax.random.split(k_eval, n_q), q))
    best_seed = np.argmax(report["fitness"], axis=1)  # [Q]
    best_genomes = np.asarray(best_per_seed)[np.arange(n_q), best_seed]

    summary = {"config": cfg.to_dict(),
               "timing": {"compile_s": compile_s,
                          "mean_s_per_generation": float(gen_times.mean()),
                          "median_s_per_generation": float(np.median(gen_times)),
                          "total_evolution_s": float(gen_times.sum())},
               "per_q": []}
    for qi, qq in enumerate(cfg.q_values):
        s = best_seed[qi]
        entry = {
            "q": qq,
            "best_seed": int(s),
            "heldout_fitness": float(report["fitness"][qi, s]),
            "heldout_fitness_all_seeds": report["fitness"][qi].tolist(),
            "optimal_fitness": float(optimal_fitness(qq, cfg.n_objects)),
            "attention_on_marked": float(report["attention_on_marked"][qi, s]),
            "expected_attention_on_marked": qq + (1 - qq) / cfg.n_objects,
            "attention_on_relevant": float(report["attention_on_relevant"][qi, s]),
            "mean_abs_grad_f1_f2_f3": report["mean_abs_grad"][qi, s].tolist(),
        }
        summary["per_q"].append(entry)

    save_npz(os.path.join(out_dir, "stage_a_results.npz"),
             q_values=np.asarray(cfg.q_values, np.float32),
             best_genomes=best_genomes,
             best_per_seed=np.asarray(best_per_seed),
             final_populations=np.asarray(pops),
             best_fitness_history=best_hist,
             mean_fitness_history=mean_hist,
             generation_times_s=gen_times,
             heldout_fitness=report["fitness"],
             attention_on_marked=report["attention_on_marked"],
             mean_abs_grad=report["mean_abs_grad"])
    save_json(os.path.join(out_dir, "stage_a_summary.json"), summary)

    if verbose:
        print_stage_a_summary(summary)
    return {"summary": summary, "best_genomes": best_genomes,
            "best_fitness_history": best_hist, "mean_fitness_history": mean_hist,
            "generation_times_s": gen_times}


def print_stage_a_summary(summary):
    t = summary["timing"]
    print(f"[stage A] time per generation: mean {t['mean_s_per_generation'] * 1e3:.2f} ms, "
          f"median {t['median_s_per_generation'] * 1e3:.2f} ms "
          f"(compile {t['compile_s']:.2f}s, total {t['total_evolution_s']:.2f}s)")
    for e in summary["per_q"]:
        g = e["mean_abs_grad_f1_f2_f3"]
        print(f"  q={e['q']:.2f}  seed {e['best_seed']}: held-out fitness "
              f"{e['heldout_fitness']:.4f} (optimum {e['optimal_fitness']:.4f}); "
              f"attention on marked {e['attention_on_marked']:.3f} "
              f"(expected {e['expected_attention_on_marked']:.3f}); "
              f"mean |d score/d f| = [{g[0]:.3f}, {g[1]:.4f}, {g[2]:.4f}]")
