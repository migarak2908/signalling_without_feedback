"""Configuration for both stages.

Integer fields fix array shapes and are treated as static by jit. Float fields
that appear as tuples in StageBConfig are swept: every combination becomes one
setting and all settings are vmapped together.
"""

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class StageAConfig:
    q_values: tuple = (0.25, 0.5, 0.75)  # one evolved network per q
    feature_noise: float = 0.2
    n_objects: int = 3
    pop_size: int = 200
    n_elite: int = 10  # top 5% of 200
    mutation_sd: float = 0.05
    init_sd: float = 0.5
    n_scenes: int = 2000
    n_generations: int = 300
    n_seeds: int = 5
    n_eval_scenes: int = 10000  # held-out scenes for the post-evolution report
    seed: int = 0

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class StageBConfig:
    n_agents: int = 20
    n_signals: int = 3
    n_objects: int = 3
    n_rounds: int = 20000
    measure_every: int = 100
    n_runs: int = 10
    feature_noise: float = 0.2
    n_alignment_scenes: int = 10000
    # Swept parameters: the full grid of these is run.
    q_values: tuple = (0.25, 0.5, 0.75)
    sigma_values: tuple = (0.0, 0.25, 0.5, 0.75, 1.0)
    eta_values: tuple = (0.1,)
    delta_values: tuple = (0.0,)
    tau_values: tuple = (1.0,)
    seed: int = 1

    def __post_init__(self):
        if self.n_rounds % self.measure_every != 0:
            raise ValueError("n_rounds must be a multiple of measure_every")
        if self.n_agents < 2:
            raise ValueError("need at least 2 agents")

    def to_dict(self):
        return asdict(self)
