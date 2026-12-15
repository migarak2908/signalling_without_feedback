# signalling_without_feedback

Does a shared signalling convention form, with no feedback, in a population of
agents whose attention is evolved and whose signal use is learned by
self-supervised prediction?

- **Stage A** evolves a small attention network with a genetic algorithm.
- **Stage B** freezes that network and runs a cultural simulation. There is no
  selection, and receivers are never told the relevant object.

Everything is written in JAX (float32, explicit keys, jit). NumPy and matplotlib
are used only to save results and draw figures.

## Running on Colab

Open `notebooks/colab.ipynb` in Colab and run all cells. It mounts Google Drive,
clones this repository and writes each run to
`MyDrive/signalling_without_feedback/<timestamp>/{stage_a,stage_b}/`.

## Running locally

```bash
pip install -e ".[test]"
python -m signalling --out outputs --quick         # small end-to-end check
python -m signalling --out outputs                 # full defaults, both stages
python -m signalling --out outputs --stage b --stage-a-dir outputs/<run>/stage_a
pytest -q
```

## Layout

| file | contents |
|---|---|
| `signalling/config.py` | `StageAConfig`, `StageBConfig` (defaults below) |
| `signalling/attention.py` | 41-parameter network as a pure function of a flat vector |
| `signalling/scenes.py` | single and pair scenes |
| `signalling/stage_a.py` | GA step (vmapped over q, seeds and population), post-evolution report |
| `signalling/stage_b.py` | round update, nested `lax.scan` run, vmapped sweep, C and A |
| `signalling/metrics.py` | p_s, G, V, C, A, Gamma |
| `signalling/plotting.py`, `io_utils.py` | figures and saving (outside jit) |

## Model

**Scene.** There are M = 3 objects in fixed slots. The relevant object r is
uniform. The marked object is r with probability q and otherwise uniform. Each
object has the features `f1 = [marked] + N(0, 0.2²)` and `f2, f3 ~ N(0, 1)`.

**Attention.** Each object is scored by a 3 → 8 tanh → 1 network, and
rho = softmax(scores). The genome is the 41 raw weights, initialised N(0, 0.5²).

**GA.** The population is 200. Fitness is the mean of log rho[r] over 2000
scenes, which are shared within a generation and redrawn every generation. The
top 10 genomes are kept unchanged, best first. The other 190 are copies of the
elites, taken in turn, with N(0, 0.05²) noise added. There is no crossover. A
run is 300 generations, and all q values and seeds are run together in one
jitted step. Afterwards each seed's best genome is scored on 10000 held-out
scenes. The report gives held-out fitness and the Bayes-optimal value, the mean
attention on the marked object (expected q + (1−q)/M), and the mean |∂score/∂f|
for each feature (the distractors should be near 0). The best seed for each q is
used in Stage B.

**Pair scene.** With probability σ both agents see one shared marked object.
Otherwise each agent draws its own. Noise and distractors are always drawn
separately for each agent.

**Round.** Signaller i and receiver j ≠ i are chosen uniformly.
1. The signaller samples s ~ softmax(W_i rho_i / τ).
2. The receiver forms rho_after ∝ rho_j · softmax(W_j[:, m])[s].
3. The receiver updates
   `W_j ← (1−δ) W_j + η (onehot(s) − softmax(W_j rho_after)) rho_afterᵀ`.

**Defaults.** N = 20, S = 3, M = 3, 20000 rounds, η = 0.1, δ = 0, τ = 1,
10 runs per setting. The default sweep is q ∈ {0.25, 0.5, 0.75} ×
σ ∈ {0, 0.25, 0.5, 0.75, 1}. Every swept field in `StageBConfig` is a tuple, and
the full grid is run.

## Measurements

These are computed at round 0 and then every 100 rounds, inside jit, by a nested
scan:
- **p_s**: blind success, averaged over ordered pairs i ≠ j.
- **G** = (M p_s − 1)/(S − 1).
- **V**: variability between agents.

These are computed once per setting, from 10000 pair scenes:
- **C**: certainty.
- **A**: alignment.

**Gamma** = C (1 − V)(A − (1 − V)/(1 + V)) is stored for every run and every
measurement.

## Outputs

`stage_a/`
- `stage_a_results.npz` holds the best genomes, final populations, fitness
  histories, time per generation and the held-out report.
- `stage_a_summary.json`
- `stage_a_fitness.png`

`stage_b/`
- `stage_b_results.npz` holds the settings, `measure_rounds`, `p_s`, `G`, `V`
  and `Gamma` (each `[settings, runs, T]`), `certainty_C`, `alignment_A` and
  `W_final`.
- `stage_b_summary.json`
- Figures for G and V over rounds, and final G against σ and Γ.

## Timing

Compilation is timed separately through `jit(...).lower().compile()`. Stage A
reports the wall-clock time of every generation step. Stage B runs every setting
and run in one vmapped call, so the time per run it reports is the total run
time divided by the number of runs.
