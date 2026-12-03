# Autonomous Robotics Systems – Policy Update Optimisation

## 1. Project Overview

This project explores ways to make reinforcement learning more computationally efficient by adjusting how frequently an agent updates its policy.

In reinforcement learning, an agent learns by interacting with an environment. It observes the current situation, takes an action, receives feedback, and uses that experience to improve its future decisions.

Many learning approaches perform policy updates at a fixed frequency. However, an environment may remain relatively stable for some time and then change. This project investigates whether an agent can use information about changes in the environment to decide when more learning updates are needed and when fewer updates may be sufficient.

The experiments use two environments:

- **CartPole** – a discrete-action control task in which an agent balances a pole on a moving cart.
- **BipedalWalker** – a continuous-control task in which an agent learns to control a simulated two-legged walker.

The two environments use different agent implementations because their observation and action spaces are different.

## 2. Research Question

> Can change-aware policy updates reduce computation while preserving adaptation speed in non-stationary and dynamic environments?

The experiments investigate this question through online, offline, and hybrid learning approaches.

## 3. Main Ideas

### Policy updates

A policy determines which action an agent should take in a given situation. A policy update changes the agent's behaviour based on collected experience.

### Non-stationary environment

A non-stationary environment is one whose underlying conditions or dynamics can change over time. An agent that performs well before a change may need to adapt after that change.

### Change-aware learning

In this project, change-aware learning refers to using a dynamics predictor to estimate how the environment behaves and detect when its behaviour differs from the prediction. The experiment can then adjust the frequency of policy updates.

### Online learning

The agent learns while interacting with the environment and collecting new experience.

### Offline learning

The agent trains using previously collected experience. During the policy-training stage, it does not need to interact with the live environment.

### Hybrid learning

The agent first trains using a pre-collected dataset and then continues learning through interaction with the environment.

## 4. Project Structure

The repository currently contains the CartPole implementation. The BipedalWalker implementation and its supporting files will be added separately.

```text
.
├── Prototype.py
├── BipedalWalker/
│   └── (planned implementation)
└── results/
    ├── cartpole/
    └── bipedalwalker/
```

The existing `Prototype.py` contains the CartPole experiments. The BipedalWalker experiments will use a separate implementation rather than modifying the existing CartPole agent.

## 5. Experimental Approaches

The project is organised into six proof-of-concept experiments (PoCs).

### CartPole experiments

The first three PoCs use a Deep Q-Network (DQN) agent and the Gymnasium CartPole environment.

| PoC | Approach | Purpose |
|---|---|---|
| PoC 1 | Change-aware online learning | Compare fixed-frequency policy updates with change-aware policy updates while the agent interacts with CartPole. |
| PoC 2 | Pure offline learning | Train an agent using a pre-collected dataset without live environment interaction during policy training. |
| PoC 3 | Hybrid offline-online learning | Combine offline pretraining with online fine-tuning. |

#### PoC 1 – Change-aware online learning

This experiment compares two update strategies:

- **Fixed-frequency updates:** the agent performs policy updates at a regular frequency.
- **Change-aware updates:** a dynamics predictor estimates the next environment state. Prediction error is used to identify possible changes and adjust policy-update activity.

The CartPole environment is modified during training to introduce a change in its dynamics.

Recorded results:

| Measure | Fixed-frequency | Change-aware |
|---|---:|---:|
| Policy updates | 13,483 | 5,392 |
| Final average training reward (last 10 episodes) | 103.20 | 220.60 |

The change-aware approach performed approximately 60% fewer policy updates in this run.

**Important limitation:** fewer policy updates do not automatically mean lower total computation or shorter runtime. The dynamics predictor also requires computation, and runtime has not yet been measured.

The reward values above are averages over the final 10 training episodes. They are not separate stable-environment and shifted-environment evaluation results.

#### PoC 2 – Pure offline learning

This experiment collects 10,000 transitions and trains a DQN agent using 3,000 offline gradient updates.

Recorded evaluation results:

| Evaluation condition | Average reward |
|---|---:|
| Stable environment | 197.60 |
| Shifted environment | 186.70 |

The policy-training stage uses the collected dataset rather than interacting with the environment to gather new experience.

#### PoC 3 – Hybrid offline-online learning

This experiment combines offline pretraining and online fine-tuning:

1. Collect 10,000 transitions.
2. Pretrain the agent using 3,000 offline updates.
3. Transfer the offline experience into the online replay buffer.
4. Continue training through online environment interaction for 120 episodes.
5. Introduce an environment dynamics shift during training.

Recorded evaluation results:

| Evaluation condition | Average reward |
|---|---:|
| Stable environment | 272.90 |
| Shifted environment | 129.60 |

The hybrid agent achieved a higher stable-environment evaluation reward than the recorded offline-only result, but a lower shifted-environment reward.

This is an observed difference, not proof of a particular cause. A fully controlled comparison would require confirming that both experiments use the same dataset, seed, and relevant initialisation settings.

### BipedalWalker experiments

The next three PoCs will use a separate Soft Actor-Critic (SAC) agent.

SAC is used because BipedalWalker has continuous actions, whereas the existing CartPole DQN implementation is designed for discrete actions. The CartPole replay buffer and dynamics predictor also make discrete-action assumptions, so they will not be reused unchanged.

| PoC | Approach | Purpose |
|---|---|---|
| PoC 4 | Change-aware online learning (SAC) | Compare fixed-frequency and change-aware policy updates while the walker interacts with the environment. |
| PoC 5 | Pure offline learning (SAC) | Train the walker using a pre-collected BipedalWalker dataset. |
| PoC 6 | Hybrid offline-online learning (SAC) | Pretrain using the BipedalWalker dataset and then fine-tune through online interaction. |

The BipedalWalker dataset is intended to be saved and reused by PoCs 5 and 6. This will allow both experiments to begin with the same collected experience.

The dataset must be collected specifically for BipedalWalker. CartPole data cannot be reused because the environments have incompatible observation and action spaces.

**Status:** PoCs 4–6 are planned and have not yet produced experimental results. The environment-change condition, dataset-collection method, and training configuration still need to be finalised and tested.

## 6. Algorithms

| Environment | Algorithm | Reason |
|---|---|---|
| CartPole | Deep Q-Network (DQN) | CartPole uses a discrete action space. |
| BipedalWalker | Soft Actor-Critic (SAC) | BipedalWalker uses a continuous action space. |

The algorithms differ, but the experiments share the broader goal of investigating how policy-update activity can respond to changes in environment dynamics.

## 7. Running the Current CartPole Experiments

The current CartPole implementation is in `Prototype.py`.

From the repository directory, run:

```bash
python Prototype.py
```

The script uses run-selection settings near the end of the file to control which PoCs execute. Check those settings before running the script.

The Python environment must have the dependencies used by the implementation installed, including Gymnasium, NumPy, and PyTorch.

The BipedalWalker run instructions will be added after its implementation and dependencies have been established.

## 8. Experimental Results and Interpretation

Results should be recorded from actual experiment runs. Useful measurements include:

- Number of policy updates.
- Training and evaluation rewards.
- Performance before and after an environment change.
- Time taken to train.
- Any additional computation introduced by the dynamics predictor.
- Dataset size and collection settings for offline experiments.

A reduction in policy-update count is one measure of learning activity. It should not be treated as proof of lower total computational cost unless predictor overhead and runtime are also considered.

Results may vary between runs. Comparisons should record relevant settings such as random seeds, dataset identity, environment configuration, and training parameters.

## 9. Limitations and Future Work

Current and planned work includes:

- Measure runtime and, where practical, additional computation rather than relying only on policy-update counts.
- Make offline datasets persistent so that experiments can reuse the same data.
- Establish a suitable and reproducible dataset-collection method for BipedalWalker.
- Select and verify a controlled BipedalWalker environment change.
- Implement and evaluate the SAC-based PoCs.
- Compare results carefully while accounting for differences between the two environments and their algorithms.

## 10. Project Status

| Component | Status |
|---|---|
| CartPole PoC 1 – Online learning | Implemented; recorded results available |
| CartPole PoC 2 – Offline learning | Implemented; recorded results available |
| CartPole PoC 3 – Hybrid learning | Implemented; recorded results available |
| BipedalWalker PoC 4 – Online learning | Planned |
| BipedalWalker PoC 5 – Offline learning | Planned |
| BipedalWalker PoC 6 – Hybrid learning | Planned |
| BipedalWalker dataset persistence | Planned |
| Runtime and computational-cost measurements | Future work |

---

*This README is a working project guide. It will be updated as the BipedalWalker implementation, experiments, and verified results are added.*
