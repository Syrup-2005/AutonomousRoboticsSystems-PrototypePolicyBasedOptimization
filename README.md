# Autonomous Robotics Systems – Policy Update Optimisation

## 1. Project Overview

This project explores ways to make reinforcement learning more computationally efficient by adjusting how frequently an agent updates its policy.

In reinforcement learning, an agent learns by interacting with an environment. It observes the current situation, takes an action, receives feedback, and uses that experience to improve its future decisions.

Many learning approaches perform policy updates at a fixed frequency. However, an environment may remain relatively stable for some time and then change. This project investigates whether information about changes in the environment can help determine when more learning updates are needed and when fewer updates may be sufficient.

The experiments use two environments:

- **CartPole** – a discrete-action control task in which an agent balances a pole on a moving cart.
- **BipedalWalker** – a continuous-control task in which an agent learns to control a simulated two-legged walker (planned).

**Current milestone:** Phase 2 implementation reported complete, including controlled reproducibility, shared offline data, result verification, cooperative timeouts, execution-duration reporting and storage awareness. Independent source and export review remains pending.

## 2. Research Question

> Can change-aware policy updates reduce computation while preserving adaptation speed in non-stationary and dynamic environments?

The experiments investigate this question through online, offline and hybrid learning approaches.

## 3. Main Ideas

### Policy updates

A policy determines which action an agent should take in a given situation. A policy update changes the agent's behaviour based on collected experience. In the current DQN experiments, policy-update counts refer to executed learning updates rather than merely requested updates.

### Non-stationary environment

A non-stationary environment is one whose underlying conditions or dynamics can change over time. An agent that performs well before a change may need to adapt after that change.

### Change-aware learning

A dynamics predictor estimates the next environment state. Prediction error is used as an indication of possible environmental change and adjusts the frequency of learning updates. Prediction error is not definitive proof of an environmental change.

### Online learning

The agent learns while interacting with the environment and collecting new experience.

### Offline learning

The agent trains using previously collected experience without gathering new live experience during policy training.

### Hybrid learning

The agent first trains using a pre-collected dataset and then continues learning through interaction with the environment.

## 4. Project Structure

```text
.
├── Prototype.py
├── README.md
├── AGENTS.md
├── .gitignore
├── datasets/                 # Generated locally
│   └── cartpole/
└── results/                  # Generated locally
    └── cartpole/
        ├── poc1/
        ├── poc2/
        └── poc3/
```

All six PoCs are intended to reside in a single `Prototype.py` file, with separate CartPole and BipedalWalker agent implementations and clearly organised supporting functions. Currently only PoCs 1–3 are implemented.

`AGENTS.md` documents development conventions, experimental integrity, attribution and approval requirements. Generated datasets, results and temporary files are excluded from Git by default. GitHub is used for source-code recovery and development history, not as a runtime dependency.

## 5. Experimental Approaches

### CartPole experiments

The first three PoCs use a Deep Q-Network (DQN) agent and Gymnasium CartPole.

| PoC | Approach | Purpose |
|---|---|---|
| 1 | Online learning | Compare fixed-frequency and change-aware updates. |
| 2 | Pure offline learning | Train from previously collected experience. |
| 3 | Hybrid offline-online learning | Combine offline pretraining and online fine-tuning. |

#### PoC 1 – Change-aware online learning

Two strategies are compared:

- **Fixed-frequency:** regular policy-update attempts during environment interaction.
- **Change-aware:** a dynamics predictor estimates the next state and prediction error controls update activity.

Both approaches train for 120 episodes unless terminated early. The environment changes before episode 61, with pole mass multiplied by 3.5 and gravity multiplied by 1.5. The controlled protocol pairs the two approaches using matching initial DQN parameters and corresponding training seeds.

#### PoC 2 – Pure offline learning

The experiment uses a nominal-environment dataset containing 10,000 transitions and performs 3,000 offline gradient updates. The trained agent is evaluated separately in stable and shifted environments.

#### PoC 3 – Hybrid offline-online learning

1. Load the shared offline dataset containing 10,000 transitions.
2. Pretrain the agent using 3,000 offline updates.
3. Transfer offline experience into the online replay buffer.
4. Continue training through online interaction for 120 episodes.
5. Introduce the same environmental shift during training.
6. Evaluate the final agent in stable and shifted environments.

PoCs 2 and 3 use the same verified dataset recipe and corresponding offline pretraining conditions, with independent working replay buffers.

### BipedalWalker experiments (planned)

The next three PoCs will use a separate Soft Actor-Critic (SAC) agent within `Prototype.py`. SAC supports continuous actions, whereas the current DQN implementation is designed for discrete actions. The CartPole replay buffer and predictor cannot be reused unchanged.

| PoC | Approach | Purpose |
|---|---|---|
| 4 | Online learning (SAC) | Compare fixed-frequency and change-aware updates. |
| 5 | Pure offline learning (SAC) | Train using a BipedalWalker dataset. |
| 6 | Hybrid offline-online learning (SAC) | Pretrain using the shared walker dataset and fine-tune online. |

The BipedalWalker dataset, environment-change condition and training configuration remain to be finalised. No BipedalWalker experimental results are available yet.

## 6. Algorithms

| Environment | Algorithm | Reason |
|---|---|---|
| CartPole | Deep Q-Network (DQN) | Discrete action space. |
| BipedalWalker | Soft Actor-Critic (SAC), planned | Continuous action space. |

The algorithms differ but share the broader research goal of investigating how learning-update activity can respond to changes in environmental dynamics. Update counts across different algorithms are not necessarily equivalent measures of computational cost.

## 7. Running the Current CartPole Experiments

### Requirements

The current implementation requires Python, Gymnasium, NumPy and PyTorch. Use a compatible Python environment with these dependencies installed. For a basic installation:

```powershell
python -m pip install gymnasium numpy torch
```

PyTorch installation may differ depending on the intended CPU or GPU configuration. Exact dependency versions should be recorded for research runs. BipedalWalker dependencies will be documented after implementation and testing.

### Execution

Open a terminal in the cloned repository root, where the updated `Prototype.py` is located. Do not execute an older copy of the script from a parent directory.

```powershell
# Display supported arguments
python Prototype.py --help

# Run all implemented PoCs once
python Prototype.py

# Run an individual PoC
python Prototype.py --poc 1
python Prototype.py --poc 2
python Prototype.py --poc 3

# Run five paired PoC 1 comparisons (ten individual attempts)
python Prototype.py --poc 1 --runs 5

# Apply a 180-second allowance to each attempt
python Prototype.py --poc 1 --runs 5 --timeout 180
```

The 180-second allowance is illustrative, not a final research setting. Omitting `--timeout` permits unlimited execution subject to the configured training budgets.

### CLI options

| Argument | Purpose |
|---|---|
| `--help` | Display command-line help. |
| `--poc` | Select an implemented PoC (1, 2 or 3). |
| `--runs` | Set the number of repetitions; default is one. |
| `--timeout` | Set an optional finite positive execution allowance in seconds per attempt. |
| `--verify-results` | Verify a saved result directory without retraining. |
| `--storage-info` | Display local storage information without training. |
| `--storage-warning-mib` | Configure the generated-data warning threshold. |
| `--min-free-mib` | Configure the minimum free-space warning threshold. |

## 8. Experimental Reproducibility

Phase 2 introduces a versioned controlled experimental protocol.

| Setting | Value or method |
|---|---|
| DQN initialisation seed | 42 |
| Dynamics predictor initialisation seed | 43 |
| Training seed | 100 + one-based run index |
| Default evaluation seeds | 2001–2010 |
| Offline dataset root seed | 1000 |

Fixed initial parameters, fresh optimisers and independently derived random-number streams help isolate experimental conditions. Matching seeds do not guarantee identical trajectories between different learning approaches.

Initial model fingerprints, dataset checksums, seed information and corresponding offline pretraining evidence are recorded for validation. Exact numerical reproducibility across different hardware and software versions is not guaranteed.

### Shared offline dataset

The CartPole offline dataset is persisted locally in a versioned NumPy artifact. The expected collection recipe, contents and checksums are validated before reuse. PoCs 2 and 3 receive independent replay copies. Corrupt existing data should be rejected rather than silently overwritten.

Before final timed comparisons, prepare and validate the shared dataset so that neither approach uniquely incurs the dataset-collection cost. Confirm that corresponding attempts reuse the same dataset checksum.

## 9. Result Exports and Verification

Experimental results are stored in uniquely identified batch directories under `results/cartpole/`. Existing published records are not overwritten.

A current batch can contain individual attempt JSON records, `summary.csv` and `batch.json`. Records include experimental configuration, reproducibility information, execution status, available measurements and timing evidence. Failed, interrupted and timed-out attempts retain available evidence where publication succeeds.

Batch summaries report completed attempts, failures, timeouts, interruptions, completion rates and applicable aggregate statistics. Sample standard deviation is unavailable when fewer than two observations exist. Incomplete or invalid attempts are excluded from applicable completed-run aggregates, but poor learning performance alone is not a reason to exclude a completed run.

### Verify saved results

From the repository root, use the actual batch directory printed by the experiment. For example, a batch generated during manual Phase 2 testing was:

```powershell
python Prototype.py --verify-results "results/cartpole/poc1/20261203T233413008688Z-3efa1fbbd525"
```

This example works only if that local batch exists. Replace the folder name with your own batch ID. Do not type a literal `<batch-id>` placeholder or navigate into the result folder before invoking `Prototype.py`.

The read-only checker validates applicable saved evidence and recalculates supported aggregate statistics. It checks timing consistency between exports where applicable. Earlier Phase 2 records may lack newer timing fields; unavailable values must not be fabricated. Verification of saved evidence does not independently establish the research hypothesis.

## 10. Execution Time and Timeout Handling

Each attempt records its final status, total execution duration and timeout allowance. Timed-out attempts additionally report deadline overrun.

Total attempt execution time includes model setup, dataset work, training, evaluation and pre-export validation. Cleanup following timeout detection and result publication are outside the attempt allowance. Batch wall time is measured separately through attempt-log publication, excluding final report publication.

Completed-attempt timing summaries include the measured sample count, mean, sample standard deviation, minimum and maximum. Detailed training-only and predictor-overhead measurements remain Phase 3 work.

Timeout enforcement is cooperative: the program checks its monotonic deadline at safe execution boundaries. It cannot immediately interrupt a blocked simulator, filesystem, native or GPU operation. Consequently, observed elapsed time can exceed the configured allowance.

A timed-out attempt is an unsuccessful execution of the intended protocol. Available progress is preserved, the affected pair is incomplete, and later scheduled attempts continue after cleanup. The batch returns an unsuccessful exit status if an attempt times out. There is no automatic retry or extension. Completed-run averages must be interpreted alongside completion rates and timeout counts.

## 11. Storage Management

```powershell
# Inspect generated data and available disk space
python Prototype.py --storage-info

# Use custom warning thresholds
python Prototype.py --storage-info --storage-warning-mib 512 --min-free-mib 1024
```

Default warnings are triggered when generated data exceeds 1,024 MiB or free space falls below 256 MiB on a relevant storage volume. Normal experimental runs perform a storage preflight check.

Warnings are advisory, not enforced storage quotas. Storage reporting is a snapshot of logical file sizes and available disk space, which can change during execution.

Experimental evidence and datasets are not automatically deleted. Cleanup, archival and restoration commands are not currently implemented. Future cleanup must require a preview and explicit approval, and archives must be verified before original files are removed.

Generated data is ignored by Git. Source-code recovery through GitHub does not recover local experimental evidence; important research results and datasets require separate backups.

## 12. Experimental Results and Interpretation

### Historical Demo 1 results

These results were obtained before the Phase 2 controlled protocol and are retained for historical comparison. They must not be pooled with Phase 2 results.

| PoC 1 measure | Fixed-frequency | Change-aware |
|---|---:|---:|
| Policy updates | 13,483 | 5,392 |
| Final average training reward (last 10 episodes) | 103.20 | 220.60 |

| Evaluation condition | PoC 2 offline | PoC 3 hybrid |
|---|---:|---:|
| Stable environment | 197.60 | 272.90 |
| Shifted environment | 186.70 | 129.60 |

### Preliminary Phase 2 manual results

A manual execution of all three CartPole PoCs under the controlled protocol produced:

| Approach | Policy updates | Last 10 training reward | Stable evaluation | Shifted evaluation |
|---|---:|---:|---:|---:|
| PoC 1 fixed-frequency | 10,941 | 120.90 | — | — |
| PoC 1 change-aware | 4,454 | 220.30 | — | — |
| PoC 2 offline | 3,000 | — | 200.10 | 185.00 |
| PoC 3 hybrid | 17,725 | 91.60 | 115.40 | 95.20 |

Five repeated PoC 1 comparisons produced the following results:

| Run | Fixed updates | Change-aware updates | Fixed final training reward | Change-aware final training reward |
|---|---:|---:|---:|---:|
| 1 | 10,941 | 4,454 | 120.90 | 220.30 |
| 2 | 13,013 | 4,722 | 132.50 | 220.00 |
| 3 | 13,703 | 4,437 | 113.00 | 262.10 |
| 4 | 12,497 | 4,018 | 133.00 | 178.20 |
| 5 | 13,482 | 4,552 | 147.50 | 181.20 |
| Mean | 12,727.20 | 4,436.60 | 129.38 | 212.36 |
| Sample SD | 1,100.81 | 259.95 | 13.15 | 34.40 |

Both approaches completed all five attempts. Repeating the same five seed pairs with a 180-second timeout produced matching reported update counts and rewards, with no timeouts. These are repeated checks of the same seed pairs, not ten independent repetitions per approach.

The change-aware approach executed approximately 65.14% fewer policy updates based on the ratio of group means. Its mean final training reward was also higher in these preliminary runs.

**Interpretation limitations:** these measurements do not establish an equivalent reduction in total computation or prove faster adaptation. The dynamics predictor introduces additional computational cost, and episode-based budgets can yield different transition counts. PoC 1 rewards are training returns rather than independent policy evaluations. Detailed runtime and recovery measurements remain necessary. These manual results preceded the latest timing and storage refinements and are not final research results.

## 13. Testing and Development Verification

Phase 2 development reports describe synthetic deadline and failure tests, short real CartPole smoke tests, reproducibility checks, dataset corruption rejection, evaluation isolation, saved-result verification, duration aggregate checks and read-only storage checks.

Manual testing additionally confirmed execution of all three CartPole PoCs and repeated PoC 1 batches with and without a timeout. Smoke tests establish functionality rather than research performance. Independent inspection of the latest source and exported records remains pending.

## 14. Research Foundations and Attribution

The project uses established reinforcement learning methods and investigates a project-specific combination of dynamics prediction and adaptive update scheduling. The following references provide algorithmic background and methodological guidance:

- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533. https://doi.org/10.1038/nature14236 — DQN background.
- Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. *ICML*. https://proceedings.mlr.press/v80/haarnoja18b.html — planned SAC implementation.
- Henderson, P., et al. (2018). Deep Reinforcement Learning That Matters. *AAAI*. https://arxiv.org/abs/1709.06560 — reproducibility and experimental reporting.
- Agarwal, R., et al. (2021). Deep Reinforcement Learning at the Edge of the Statistical Precipice. *NeurIPS*. https://arxiv.org/abs/2108.13264 — careful statistical interpretation of RL experiments.

The exact seed choices, timeout policy and storage safeguards are project-specific decisions, not requirements prescribed by these papers. Further literature comparison will document similarities, differences and actual methodological influences before making originality claims.

## 15. Limitations and Future Work

- Measure training time, predictor overhead, environment transitions and updates per transition.
- Define independent evaluation and adaptation-recovery measurements before final experiments.
- Establish final timeout allowances through pilot testing.
- Implement and test the separate SAC-based BipedalWalker PoCs.
- Establish a suitable shared BipedalWalker dataset and controlled environmental change.
- Compare results using compatible protocols, repeated runs and clearly defined metrics.
- Maintain separate backups of research evidence and reassess storage needs as measurements expand.

## 16. Project Status

| Component | Status |
|---|---|
| CartPole PoCs 1–3 | Implemented; preliminary results available |
| Phase 1: CLI and result logging | Implemented |
| Phase 2: reproducibility and shared offline data | Implemented, reported tested |
| Phase 2: saved-result verification | Implemented, reported tested |
| Phase 2: timeouts and execution duration | Implemented, reported tested |
| Phase 2: storage awareness | Implemented, reported tested |
| Independent Phase 2 review | Pending |
| Phase 3: detailed cost and adaptation measurements | Planned |
| Phase 4: BipedalWalker online SAC (PoC 4) | Planned |
| Phase 5: BipedalWalker offline and hybrid SAC (PoCs 5–6) | Planned |
| Phase 6: final verification and repeated experiments | Planned |
| Phase 7: final research report | Planned |
| Phase 8: Demo 2 preparation guide | Planned |

---

*This README is a working project guide. Historical and preliminary results are retained separately from future final research findings. Documentation will be updated as implementation, verification and experiments progress.*
