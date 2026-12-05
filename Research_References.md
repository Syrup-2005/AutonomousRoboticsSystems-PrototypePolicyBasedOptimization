# Research References and Methodology Learning Register

This living register connects the academic literature, the CartPole methods implemented through Phase 3, and the evidence needed for the final report and Demo 2. PoC 4 adds online BipedalWalker SAC. PoC 5 adds offline BipedalWalker SAC. PoC 6 continues the same pretraining with fixed-frequency online SAC fine-tuning.

## Reading and attribution conventions

Each academic entry records **bibliographic status**, **original-paper access**, **scope reviewed**, and **implementation relevance status**. Metadata verification, PDF access, and substantive review are separate. Abstract-level findings below are attributed to the authors. A relation identified during code review does not demonstrate that the paper influenced the original design.

| Category | Examples and reporting rule |
|---|---|
| Established academic method | Discounted returns, Q-learning, experience replay, target networks, epsilon-greedy exploration. |
| Adopted or adapted method | The DQN replay and target-network pattern corresponds to Mnih et al. The prototype has a different architecture, task and schedule. The date the original designer consulted the paper is unconfirmed. |
| Independently developed project implementation | The configured CartPole shift, residual-gated scheduler, assigned seeds and returned-step accounting. Project-specific describes the implementation and does not assert novelty. |
| Related research located retrospectively | Change-point and context-adaptation work identified during later review. The five submitted Task 1 references are Zhao et al. (2025), Lee et al. (2024), Liu et al. (2025), Gerogiannis et al. (2025), and Hamadanian et al. (2025). Their influence on particular code decisions remains to be documented. |
| Official technical documentation | Python timing and PyTorch execution semantics. |
| Supporting software engineering | Hash-based provenance, strict result validation, no-overwrite publication, cooperative timeouts and storage warnings. |

## Academic source register

### RL-TEXT — Reinforcement Learning: An Introduction

Richard S. Sutton and Andrew G. Barto (2018), *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press. [Publisher record](https://mitpress.mit.edu/9780262039246/reinforcement-learning/)

- **Bibliographic status:** Publisher-confirmed textbook. Article peer-review status does not apply.
- **Original-paper access:** Not applicable to a textbook. The publisher record was accessed.
- **Scope reviewed:** Edition, authorship and description. Chapter and equation references await review against the book.
- **Implementation relevance status:** Conceptual mapping examined for the notes below on returns, action values and exploration. Use in report background after confirming chapter citations.

### DQN — Human-level control through deep reinforcement learning

Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Andrei A. Rusu, Joel Veness, Marc G. Bellemare, Alex Graves, Martin Riedmiller, Andreas K. Fidjeland, Georg Ostrovski, Stig Petersen, Charles Beattie, Amir Sadik, Ioannis Antonoglou, Helen King, Dharshan Kumaran, Daan Wierstra, Shane Legg, and Demis Hassabis (2015), *Nature* 518, 529–533. DOI `10.1038/nature14236`. [Publication](https://www.nature.com/articles/nature14236) · [Original article PDF mirror](https://web.stanford.edu/class/psych209/Readings/MnihEtAlHassibis15NatureControlDeepRL.pdf)

- **Bibliographic status:** Confirmed peer-reviewed journal publication.
- **Original-paper access:** Original published article accessed via the PDF mirror.
- **Scope reviewed:** Introduction, Q-value loss, Methods and Algorithm 1 excerpts. Full experiment and appendix review remains pending.
- **Implementation relevance status:** Verified against `ReplayBuffer`, `QNetwork`, `DQNAgent.select_action`, `update_policy` and `sync_target`. The paper uses uniform replay minibatches and periodically copied targets to stabilise learning from visual Atari inputs, and reports strong results in that benchmark. The prototype adapts the replay and target pattern to low-dimensional CartPole observations with a fully connected network, Adam, and its own sync settings. The Atari evidence does not establish CartPole shift performance. Use for the DQN methods and target equation below.

### REPRO — Deep Reinforcement Learning that Matters

Peter Henderson, Riashat Islam, Philip Bachman, Joelle Pineau, Doina Precup, and David Meger (2018), *Proceedings of the AAAI Conference on Artificial Intelligence*. [AAAI proceedings PDF](https://ojs.aaai.org/index.php/AAAI/article/download/11694/11553) · [Author manuscript](https://arxiv.org/abs/1709.06560)

- **Bibliographic status:** Confirmed peer-reviewed AAAI publication. The arXiv posting predates the conference.
- **Original-paper access:** Proceedings excerpts accessed.
- **Scope reviewed:** Abstract and random-seed experiment associated with Figure 5. Detailed comparisons of significance procedures remain pending.
- **Implementation relevance status:** Examined as evaluation guidance for `prepare_attempt` and `compare_runs`. The authors investigate variability attributable to seeds and other factors. Their tested algorithms and environments differ from ours. Fixed initialisation and paired seed values are project decisions. Use in the report to justify documenting and controlling variability.

### FEW-RUN — Deep Reinforcement Learning at the Edge of the Statistical Precipice

Rishabh Agarwal, Max Schwarzer, Pablo Samuel Castro, Aaron C. Courville, and Marc G. Bellemare (2021), *Advances in Neural Information Processing Systems 34*. [Proceedings record](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html) · [Original paper](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf)

- **Bibliographic status:** Confirmed peer-reviewed NeurIPS publication.
- **Original-paper access:** Original proceedings paper accessed.
- **Scope reviewed:** Abstract, introduction and Table 1 recommendations. Bootstrap details and applicability to our matched single-task runs remain pending.
- **Implementation relevance status:** Examined as interpretation guidance for `write_batch_summary`. The authors show how few-run point estimates can obscure uncertainty. They recommend interval estimates, performance profiles and robust summaries such as the interquartile mean. Our current summaries report descriptive means and sample standard deviations. The paper’s bootstrap and benchmark aggregation methods have not been adopted. Use for limitations on inference.

### PURE — Sample and Computationally Efficient Continuous-Time Reinforcement Learning with General Function Approximation

Runze Zhao, Yue Yu, Adams Yiyue Zhu, Chen Yang, and Dongruo Zhou (2025), *Proceedings of the Forty-first Conference on Uncertainty in Artificial Intelligence*, PMLR 286, 5030–5057. [Proceedings and original paper](https://proceedings.mlr.press/v286/zhao25a.html)

- **Bibliographic status:** Confirmed peer-reviewed UAI publication and identified match for the proposal’s Zhao et al. PURE citation.
- **Original-paper access:** Original proceedings paper accessed.
- **Scope reviewed:** Introduction, Section 5.1, Section 7 limitations, and Appendix G.4 excerpts. Formal guarantees and theorem assumptions require further study.
- **Implementation relevance status:** Examined against `run_poc1_pure_online`. PURE is model-based continuous-time RL. Its low-switch variant uses structured update decisions tied to model confidence; experiments also examine batched schedules. The authors report fewer policy updates or rollouts in their settings and note discretisation and closely spaced observation assumptions. Our discrete-step DQN reacts to one observed prediction residual. The two mechanisms are distinct; PURE guarantees and results do not transfer here. Use in related work on update efficiency. Original-design influence is unconfirmed.

### HOLD — Pausing Policy Learning in Non-stationary Reinforcement Learning

Hyunin Lee, Ming Jin, Javad Lavaei, and Somayeh Sojoudi (2024), *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235, 26661–26685. [Proceedings and original paper](https://proceedings.mlr.press/v235/lee24l.html)

- **Bibliographic status:** Confirmed peer-reviewed ICML publication and identified match for the proposal’s policy-hold citation.
- **Original-paper access:** Original paper accessed.
- **Scope reviewed:** Section 4 and Algorithm 1, with excerpts of Sections 5 and 6. Formal assumptions and quantitative results remain pending.
- **Implementation relevance status:** Examined against `run_poc1_pure_online`. The paper forecasts future Q-values, alternates update and hold periods, and analyses dynamic regret under its assumptions. During a hold, `π(t+1) = π(t)`. The authors report settings in which a hold improves performance. Our reactive residual gate has neither forecasted-Q hold windows nor a dynamic regret guarantee. Use for related work. Original-design influence is unconfirmed.

### LATENT — Learning Latent and Changing Dynamics in Real Non-Stationary Environments

Zihe Liu, Jie Lu, Junyu Xuan, and Guangquan Zhang (2025), *IEEE Transactions on Knowledge and Data Engineering* 37(4), 1930–1942. [DOI](https://doi.org/10.1109/TKDE.2025.3535961) · [DBLP record](https://dblp.org/rec/journals/tkde/LiuLXZ25.html)

- **Bibliographic status:** Journal publication confirmed by DOI and bibliographic record; one of the five submitted Task 1 references.
- **Original-paper access:** Full text not accessed in this check.
- **Scope reviewed:** Bibliographic details only. Methods, equations, and findings remain pending.
- **Implementation relevance status:** Pending comparison with the CartPole predictor and controlled dynamics shift. No adopted method is attributed to this source.

### PRIOR-FREE — Is Prior-Free Black-Box Non-Stationary Reinforcement Learning Feasible?

Argyrios Gerogiannis, Yu-Han Huang, and Venugopal Veeravalli (2025), *Proceedings of the 28th International Conference on Artificial Intelligence and Statistics*, PMLR 258, 2692–2700. [Proceedings record](https://proceedings.mlr.press/v258/gerogiannis25a.html)

- **Bibliographic status:** Peer-reviewed AISTATS publication confirmed by the proceedings; one of the five submitted Task 1 references.
- **Original-paper access:** Proceedings landing page accessed; original paper not reviewed in this check.
- **Scope reviewed:** Bibliographic details only. Formal assumptions, methods, and findings remain pending.
- **Implementation relevance status:** Pending comparison with PoC 1. The prototype's predictor and scheduler are not attributed to this source.

### LCPO — Online Reinforcement Learning in Non-Stationary Context-Driven Environments

Pouya Hamadanian, Arash Nasr-Esfahany, Malte Schwarzkopf, Siddartha Sen, and Mohammad Alizadeh (2025), *International Conference on Learning Representations*. [Original conference paper](https://openreview.net/pdf?id=l6QnSQizmN) · [Author manuscript](https://arxiv.org/abs/2302.02182)

- **Bibliographic status:** Confirmed peer-reviewed ICLR 2025 publication.
- **Original-paper access:** Original conference PDF accessed.
- **Scope reviewed:** Abstract and selected Section 4 passages. Formal constraints and broader experimental limitations remain pending.
- **Implementation relevance status:** Confirmed by the project owner as the LCPO reference in the submitted Task 1 proposal. Method comparison examined. LCPO constrains policy outputs on prior experiences while optimising for current contexts to address catastrophic forgetting. The prototype changes when ordinary DQN updates run and uses a single abrupt shift. Its replay alone does not implement LCPO or establish resistance to forgetting. Use only for related work.

### SEQUENTIAL — Continuous Inspection Schemes

E. S. Page (1954), *Biometrika* 41(1–2), 100–115. DOI `10.1093/biomet/41.1-2.100`. [Publisher record](https://academic.oup.com/biomet/article-abstract/41/1-2/100/456627?login=false)

- **Bibliographic status:** Confirmed journal article. The historical review process was not independently inspected.
- **Original-paper access:** Full text not accessed in this review.
- **Scope reviewed:** Bibliographic record. The original statistic, assumptions and findings remain pending full-text review.
- **Implementation relevance status:** Contextual only. The prototype thresholds a single transition residual and has no cumulative-sum (CUSUM) procedure. Potential background for future detection latency and false alarms once the method has been reviewed.

### NONSTATIONARY — Reinforcement learning algorithm for non-stationary environments

Sindhu Padakandla, Prabuchandran K. J., and Shalabh Bhatnagar (2020), *Applied Intelligence* 50, 3590–3606. DOI `10.1007/s10489-020-01758-5`. [Journal record](https://link.springer.com/article/10.1007/s10489-020-01758-5) · [Author manuscript under an earlier title](https://arxiv.org/abs/1905.03970)

- **Bibliographic status:** Confirmed peer-reviewed journal publication. Use the journal title in the report.
- **Original-paper access:** Publisher page and manuscript listing accessed; full journal text not reviewed.
- **Scope reviewed:** Publisher metadata and abstract-level approach linking change-point detection to learning in changing environments. Algorithm details and findings require version-matched review.
- **Implementation relevance status:** Preliminary retrospective comparison. No method from this paper has been identified as adopted by the wrapper or residual scheduler.

### MIN-DELAY — Minimum-Delay Adaptation in Non-Stationary Reinforcement Learning via Online High-Confidence Change-Point Detection

Lucas N. Alegre, Ana L. C. Bazzan, and Bruno C. da Silva (2021), *Proceedings of the 20th International Conference on Autonomous Agents and Multiagent Systems*. [Original proceedings paper](https://www.ifaamas.org/Proceedings/aamas2021/pdfs/p97.pdf)

- **Bibliographic status:** Confirmed peer-reviewed AAMAS publication. Cite Alegre et al. rather than the earlier shorthand naming only later authors.
- **Original-paper access:** Original proceedings paper accessed.
- **Scope reviewed:** Abstract, introduction and selected problem-formulation and experimental passages. Proofs and detection guarantees remain pending detailed review.
- **Implementation relevance status:** Examined as retrospective related work. The paper uses probabilistic dynamics predictors and context-specific policies to study detection delay and false alarms. Our single predictor, residual threshold, and one current DQN do not implement that method. Use to motivate separating measurement of detection from policy recovery.

### SAC — Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor

Tuomas Haarnoja, Aurick Zhou, Pieter Abbeel, and Sergey Levine (2018), *Proceedings of the 35th International Conference on Machine Learning*, PMLR 80, 1861–1870. [Proceedings and original paper](https://proceedings.mlr.press/v80/haarnoja18b.html)

- **Bibliographic status:** Confirmed peer-reviewed ICML publication.
- **Original-paper access:** Original proceedings paper accessed.
- **Scope reviewed:** Abstract and opening introduction. Detailed losses, quantitative claims, and differences among SAC versions remain pending.
- **Implementation relevance status:** Foundational context for online PoC 4. SAC balances return and policy entropy using an off-policy stochastic actor–critic. It was evaluated on continuous-control tasks. CartPole remains DQN. PoC 4 implements the later SAC variant documented in SAC-EXT.

### SAC-EXT — Soft Actor-Critic Algorithms and Applications

Tuomas Haarnoja, Aurick Zhou, Kristian Hartikainen, George Tucker, Sehoon Ha, Jie Tan, Vikash Kumar, Henry Zhu, Abhishek Gupta, Pieter Abbeel, and Sergey Levine (2018 preprint, revised 2019). [arXiv record](https://arxiv.org/abs/1812.05905) · [Original manuscript](https://arxiv.org/pdf/1812.05905)

- **Bibliographic status:** Original arXiv preprint metadata verified. No peer-reviewed venue is assumed for this version. The separate SAC entry above is the peer-reviewed ICML paper.
- **Original-paper access:** Original manuscript accessed.
- **Scope reviewed:** Sections 4–5 excerpts on the soft critic target, reparameterised actor objective and automatic entropy adjustment. Full experimental claims and benchmarks are outside this review.
- **Implementation relevance status:** Compared with `WalkerActor` and `WalkerSAC.update`. PoC 4 uses the later method's entropy-adjusted target, sampled actor objective and learned temperature, with a joint optimiser for two critics. The predictor, gate, command scaling, seeds and transition-budget choices are project adaptations. They do not inherit the paper's empirical results.

### OFFLINE — Conservative Q-Learning for Offline Reinforcement Learning

Aviral Kumar, Aurick Zhou, George Tucker, and Sergey Levine (2020), *Advances in Neural Information Processing Systems 33*. [Proceedings record](https://proceedings.neurips.cc/paper/2020/hash/0d2b2061826a5df3221116a5085a6052-Abstract.html) · [Original paper](https://proceedings.neurips.cc/paper/2020/file/0d2b2061826a5df3221116a5085a6052-Paper.pdf)

- **Bibliographic status:** Confirmed peer-reviewed NeurIPS publication.
- **Original-paper access:** Original proceedings paper accessed.
- **Scope reviewed:** Abstract and opening of Section 3. Objective variants, lower-bound assumptions and benchmark details remain pending.
- **Implementation relevance status:** Limitation context for PoCs 2, 3 and 5. CQL adds a conservative value penalty intended to limit overestimation for poorly supported actions. The CartPole offline stages use ordinary DQN. PoC 5 uses vanilla SAC with a fixed dataset. Neither applies the CQL penalty.

## Technical documentation and engineering decisions

| Source or decision | Use and verification |
|---|---|
| [Python `time.perf_counter`](https://docs.python.org/3/library/time.html#time.perf_counter) | Official semantics for the monotonic elapsed clock used by attempt timing, batch timing and the implemented CPU training-only measurement. |
| [PyTorch 2.15 CUDA semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html) and [CUDA events](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.Event.html) | Official documentation. Timing sections consulted for the Stage 3B proposal. Component event timing has not been implemented or tested. |
| Data integrity and retention | `dataset_content_sha256` validates content. `publish_result_file` stages files and publishes without overwriting. These engineering choices preserve evidence. A digest supports a consistency check and does not establish scientific validity. |
| Operational safeguards | `AttemptExecution` checks a cooperative deadline. A blocked operation can overrun. `report_storage` warns about configured thresholds. Neither safeguard changes the learning rules. |
| Batch clock boundary | Current CLI runs time setup from batch initialisation, including Git provenance collection, through per-attempt publication. The clock excludes initial storage reporting and publication of the batch manifest and summary. Historical Walker batches started their clock later, inside the Walker runner. Training-only and attempt durations have separate boundaries. |

## Methodology learning notes

Examples are illustrative unless they explicitly refer to saved test or experimental evidence. All numerical defaults below describe this project.

### 1. Reinforcement learning fundamentals

- **Conceptual:** The agent observes the environment, chooses an action, receives a reward, and observes what happened. A policy is the action selection rule. In CartPole, staying balanced longer usually earns more reward.
- **Mathematical:** A stored transition is `(s, a, r, s′, done)`, where `s` and `s′` are the current and next observations, `a` is an action index, `r` is reward, and `done` marks the end of an episode. An episode return is `Σrₜ` in reward units. The discounted return from a step is `Σγᵏrₜ₊ₖ`, with dimensionless discount `γ`. Two successive rewards of 1 have an undiscounted sum of 2 and a discounted sum of 1.99 at `γ = 0.99`.
- **Implementation:** `run_poc1_pure_online` and `run_poc3_hybrid` accumulate undiscounted training returns. `evaluate_agent` runs a greedy policy in fresh nominal or shifted environments without updating it. PoC 1 retains training returns and separately reports checkpoint evaluations. PoCs 2 and 3 report independent final evaluation. A reward is not classification accuracy or a cost measure. See **RL-TEXT** and **DQN**.

### 2. DQN, Bellman targets, and the target network

- **Conceptual:** DQN estimates each action's future value. To update an estimate, it combines the immediate reward with a guess about what can be earned from the next observation. The target network is copied periodically so the guess used as a teaching target does not change every update.
- **Mathematical:** The prototype uses `y = r + (1 − done) γ maxₐ′ Q_target(s′, a′)` and minimises minibatch mean `(Q_online(s,a) − y)²`. Values and target `y` are in reward units. The loss is in squared reward units. With reward 1, best next Q-value 10, and `γ = 0.99`, the target is 10.9 if the transition continues and 1 if done.
- **Implementation:** `QNetwork` outputs one value per action. `DQNAgent.update_policy` gathers the chosen action’s value, builds the target without gradients, and applies Adam. `sync_target` copies weights on each runner’s existing schedule. Current `done` combines termination and truncation, so time-limit truncation also masks bootstrapping. A target copy is not a gradient step. Lower replay loss alone does not establish higher return. See **DQN**, Methods and Algorithm 1.

### 3. Experience replay and exploration

- **Conceptual:** Replay lets the agent reuse prior experience. Exploration sometimes chooses an action the learned values would rank lower, allowing the agent to see different outcomes.
- **Mathematical:** A default update needs 64 stored transitions. Sampling is uniform without replacement within the minibatch. Later minibatches can reuse the same transition. With probability `ε`, choose uniformly at random; otherwise choose `argmaxₐ Q_online(s,a)`. With two actions and a unique greedy action, `ε = 0.2` gives the other action probability 0.1.
- **Implementation:** `ReplayBuffer.push` appends a transition and a full buffer evicts the oldest entry. `ReplayBuffer.sample` uses its own sampling RNG. `DQNAgent.select_action` uses the exploration stream and takes the greedy path without a random draw at `ε = 0`. Training epsilon starts at 1.0 in PoC 1 and 0.2 during hybrid fine-tuning, decaying by 0.98 per episode to a floor of 0.05. Replay draws do not add live transitions, and replay can mix pre- and post-shift data. See **DQN** for the established pattern. The numerical exploration schedule is a project choice.

### 4. Dynamics prediction, error, and update scheduling

- **Conceptual:** Predict the next observation from the current observation and action. A large difference tells the scheduler that a transition was surprising to the model. It can then allocate more DQN calls.
- **Mathematical:** With predictor `fθ` and observation dimension `d`, the residual is `e = (1/d) Σᵢ [fθ(s,a)ᵢ − s′ᵢ]²`. Four errors `[0, 0, 0, 0.6]` give `e = 0.09`. The raw observation coordinates have different physical units and scales, so this mean squared numerical error has no single physical unit. During the first 500 transitions, the change-aware arm schedules one DQN call per transition. Afterward, it schedules two when `e > 0.08`. Otherwise it schedules one with probability 0.25 and none with probability 0.75.
- **Implementation:** `DynamicsPredictor` takes the observation and a one-hot action. `compute_residual_error` scores the transition before predictor training on that transition. `run_poc1_pure_online` applies the predictor step and the schedule. The fixed arm schedules one DQN call per transition and has no predictor. Replay warmup can still skip a scheduled call.
- **Interpretation:** Model error can grow because physics changed, the predictor is immature, or the policy visits unfamiliar states. A threshold crossing is not proof of an environmental change, and fewer DQN steps do not measure predictor cost. The 500-step warmup, threshold and scheduling probability are project choices. See **PURE**, **HOLD**, **LCPO**, **SEQUENTIAL**, **NONSTATIONARY**, and **MIN-DELAY** for distinct methods and comparisons.

### 5. Environmental non-stationarity

- **Conceptual:** A change in physics can change the next state produced by the same action and starting observation.
- **Mathematical:** The experiment switches from nominal transition dynamics `P₀(s′|s,a)` to perturbed dynamics `P₁(s′|s,a)`. The training perturbation multiplies pole mass by 3.5 and gravity by 1.5, both dimensionless factors, before zero-based episode 60, the 61st episode.
- **Implementation:** `NonStationaryEnvironment.trigger_shift` updates the physics and dependent mass terms. The change persists across resets. PoCs 1 and 3 apply it during training, and PoCs 2 and 3 use fresh shifted environments for independent evaluation.
- **Interpretation:** This is a controlled abrupt joint perturbation. The experiment does not isolate the two physics parameters or establish behaviour under gradual, recurring, or different changes. The shift is a project design.

### 6. Online, offline, and hybrid learning

- **Conceptual:** Online learning collects new experience while the policy trains. Offline learning learns from a fixed collection. Hybrid learning begins offline, then builds on that policy with newly collected data.
- **Mathematical:** The default offline dataset contains 10,000 transitions and the offline phase budgets 3,000 updates. If the dataset is reused, all 3,000 steps can take place with zero live training transitions. Online and offline updates therefore need separate counts and denominators.
- **Implementation:** `collect_offline_dataset` generates nominal uniform-random experience when needed. `load_offline_replay` validates the artifact and prepares a private replay copy. `train_offline_agent` updates from replay. PoC 2 evaluates afterward. PoC 3 retains the trained model and optimiser, seeds the online replay with offline transitions, fine-tunes, and evaluates.
- **Interpretation:** Dataset coverage limits what the offline learner can infer about actions. Shifted evaluation of a frozen PoC 2 model measures robustness under that condition. It cannot measure learning-based recovery. Comparing PoCs 2 and 3 does not isolate scheduling because PoC 3 also receives more data and updates. **OFFLINE** is limitation context and future-phase reading.

### 7. Experimental reproducibility

- **Conceptual:** Comparable runs start with equivalent weights and data, and different sources of randomness are controlled separately. A replay draw should not advance the exploration or scheduler RNG.
- **Mathematical:** Training seed is `100 + run_index` using a one-based index. Separate seeds are derived from a hash of the protocol, seed, namespace, and stream label. Fixed initialisation seeds are 42 for the DQN and 43 for its dynamics predictor. The dataset root seed is 1000, and default evaluation reset seeds are 2001–2010. SHA-256 fingerprints provide compact values to compare exact serialized array contents.
- **Implementation:** `prepare_attempt` and `derive_seed` define assignment. `initial_model` creates a reference for independent copies, and `verify_initial_model` checks weights and optimiser freshness. `offline_checkpoint` makes corresponding PoC 2/3 pretraining states and counts comparable. `compare_runs` checks the applicable saved evidence.
- **Interpretation:** Matching seeds permit matched-start comparisons; trajectories can still diverge as policies differ. Exact fingerprint equality concerns the arrays compared under recorded conditions. Fixed weights and data restrict the sources of variation explored. See **REPRO** and **FEW-RUN** for context. The numerical seeds and fingerprints scheme are project choices.

### 8. Stage 3A execution accounting and normalised update frequency

- **Conceptual:** A scheduled update, a method entered, a replay skip, and a completed optimiser call represent different events. Count them separately so the analysis can explain any gap.
- **Mathematical:** In a completed attempt, scheduled calls equal attempted calls, and attempted calls equal replay skips plus returned DQN steps. An incomplete run can contain calls that were scheduled but not entered or entered without a confirmed return. Stage 3A computes `online DQN steps / online training transitions`. For 69 returned steps and 132 online training transitions, the ratio is about 0.5227 steps per transition. No online exposure means the ratio is unavailable. Collection, evaluation, and offline optimiser steps stay outside that ratio.
- **Implementation:** `AttemptExecution` records phase progress and episode histories. A runner records the selected calls, `DQNAgent.update_policy` records entry and replay skips, and a successful return from Adam increments the step count. `measure_progress` derives totals and `validate_measurements` reconciles the evidence. The new measurements use `cartpole-counters-v1` independently of the seed protocol.
- **Interpretation:** Counts indicate observed learning activity, not elapsed time or FLOPs. A predictor step and a DQN step are different workloads. If an optimiser call is interrupted before returning, the method cannot confirm what its backend completed. The Stage 3A smoke and corruption checks establish accounting behaviour for the tested cases.

### 9. Validation, timing, and statistical interpretation

- **Conceptual:** Validation tests whether a result agrees with the recorded evidence. Statistical analysis asks how much the runs support a research claim. A consistent export can contain low rewards or an inconclusive comparison.
- **Mathematical:** Mean is `Σxᵢ/n` and sample standard deviation is `sqrt(Σ(xᵢ − mean)²/(n − 1))` for `n > 1`. A compatible pair can be summarised by fixed-frequency minus change-aware values with the sign retained. Repeating the same seed pair does not produce additional independent seeds. Report completion rate as completed attempts divided by planned attempts.
- **Implementation:** `validate_completed_run` and `validate_measurements` check evidence prior to publication. `write_batch_summary` currently aggregates applicable saved completions by approach. `verify_saved_results` independently reconciles supported raw evidence and CSV statistics. Attempt elapsed time includes setup, dataset work, training, evaluation, and validation. Batch wall time spans through attempt-log publication. Stage 3B also records separate CPU training-only and predictor-component durations.
- **Interpretation:** Saved measurements allow consistency checks and recalculation, not independent proof of the historical runtime. Historical missing values remain unavailable. With timeouts, completed-run statistics describe only the completed subset. Sources: **REPRO** and **FEW-RUN** for methodology, not a prescription for our thresholds or configurations.

### 10. Stage 3B computational efficiency measurements

- **Conceptual:** Wall-clock time is elapsed time seen by an observer, including waits and scheduling delays. Process CPU time counts time spent executing CPU instructions on the process's threads and answers a different question. The prototype measures CPU-executed training using host wall-clock time. Fewer DQN steps can save work while predictor inference and predictor training add work. Environment steps and replay handling also consume time.
- **Mathematical:** Let `T_off` and `T_on` be complete offline and online training wall times in seconds. Add applicable segments for total training time `T`. The component times sit inside these segments and are not added to `T`. Mean DQN or predictor training time is that component's timed seconds divided by its own number of covered completed steps. Online wall seconds per transition is `T_on / N_online`. For a complete, fully covered CPU online segment, the predictor wall fraction is `(T_inference + T_predictor_train) / T_on`. A paired reduction is `T_fixed − T_aware`, and the percentage is `100 × (T_fixed − T_aware) / T_fixed`. The paired DQN count reduction subtracts change-aware online DQN steps from fixed online DQN steps. The normalised reduction subtracts each arm's online steps per transition. Zero denominators and unavailable timings produce no ratio.
- **Implementation:** `AttemptExecution.training_segment` uses `perf_counter()` in the existing offline and online loops. Training starts after model/replay setup and ends before evaluation, checkpoint hashing, environment cleanup, and export. The loops include the environment interactions, action selection and training work that occur in them. `DQNAgent.update_policy` starts its CPU timer after the replay guard and stops after the Adam call returns, before the original loss scalar return. The PoC 1 change-aware path separately times the residual calculation and predictor training through Adam. `timing_metrics` derives the ratios, `validate_training_timing` checks boundaries and sample coverage, and `verify_saved_results` recalculates the measures and paired CSV. `--training-timing off` keeps the learning path and Stage 3A counters active while disabling the Stage 3B timers. On CUDA the new measurements are explicitly unavailable. Existing attempt and batch clocks retain their original boundaries.
- **Worked example:** Suppose the fixed and change-aware arms take 10 and 8 seconds of online training for a matched seed. The saving is 2 seconds or 20%. If the change-aware arm used 0.5 seconds for predictor inference and 1.5 seconds for predictor training, predictor work occupies 25% of its 8-second segment. With 1,000 online transitions, that arm used 0.008 seconds per transition. If it completed 400 DQN steps and spent 3 seconds in those measured updates, mean DQN time was 0.0075 seconds per step. These are illustrative values, not experimental findings.
- **Interpretation and limitations:** The stage records host elapsed time, not process CPU time, energy, or FLOPs. Component totals do not re-create the parent duration because environment, action selection and other work also occupy it. Saved values verify internal consistency and cannot re-prove elapsed historical runtime. Complete pairs need matching timing modes, settings and provenance. Reduced-budget off/on pilots alternate order and check learning evidence as well as elapsed time. The provisional 5% median overhead tolerance is a project decision; clock noise and unequal overhead across arms can obscure small effects. CUDA asynchronous work would require a distinct, tested event/synchronisation mode. No such mode is implemented in Stage 3B.
- **Attribution:** Python `perf_counter()` and PyTorch CPU/CUDA semantics are official technical documentation. **REPRO** and **FEW-RUN** motivate careful comparisons and reporting variability. The timer locations, paired reduction convention, coverage policy, and overhead tolerance are project decisions.

**Stage 3B pilot evidence.** Five off/on pairs per approach were timed on CPU with one PyTorch intra-op thread in the pilot harness, using alternating order and an already prepared shared dataset. Both PoC 1 arms used 35 episodes, offline segments used 120 updates, and the hybrid used six online episodes. All change-aware pilot runs passed detector warmup. Returns, counters and applicable saved initialisation and pretraining evidence matched between modes. The median paired overhead was +0.67% for fixed-frequency, +3.28% for change-aware, −4.10% for offline, and +2.39% for hybrid. The respective pair ranges were −3.26% to +6.11%, −22.13% to +8.57%, −6.30% to +10.60%, and −4.69% to +6.87%. Negative estimates and the width of the ranges show the variability of these short CPU measurements. The medians pass the provisional 5% check for this pilot, with a 2.61 percentage-point median difference between the PoC 1 arms. This does not establish the overhead on other devices, default thread settings, or research-budget runs.

### 11. Phase 3 PoC 1 evaluation, recovery, and change indicators

- **Conceptual:** Training rewards include exploration and are affected by ongoing updates. A separate greedy probe asks how the policy at a defined checkpoint performs with its current weights. A large one-step prediction error is a change indicator. It can arise from model error or unfamiliar observations even when the physics have not changed.
- **Mathematical:** Let the nominal mean of the ten episode-60 evaluation returns be `B` in reward units. The provisional qualifying threshold is `0.9 × B`. Two consecutive shifted checkpoint means at or above the threshold confirm recovery at the second checkpoint. For example, if `B = 100` and the shifted means at episodes 65, 70 and 80 are 91, 89 and 94, recovery has not been confirmed. If the episode-100 mean is 96, confirmation occurs at episode 100, after 40 shifted episodes. The transition delay is the confirmation checkpoint's online training count minus the count immediately before the shift. Evaluation interactions stay out of that delay. Detection evidence records the eligible nominal transitions and their threshold crossings, plus the first eligible shifted crossing if observed. Eligibility begins after 500 training transitions.
- **Implementation:** `run_poc1_pure_online` probes the current policy after episodes 60, 65, 70, 80, 100 and 120, where the training budget reaches them. `evaluate_poc1_checkpoint` calls the existing greedy `evaluate_agent` with seeds 2001–2010 in fresh environments. The episode-60 evaluation is nominal and later evaluations are shifted. Probes use no optimiser or replay updates and do not advance training RNGs. Each evaluation has its own elapsed time, excluded from online training wall time while still counting toward the attempt's cooperative timeout. `poc1_recovery` derives the outcome and the saved-result checker reconciles it with the raw checkpoint returns and training exposure.
- **Interpretation:** Recovery is observed at checkpoint resolution. It may occur between probes and an unrecovered run can still be valid and completed. A low nominal baseline can make recovery easier to satisfy, so retain the raw nominal and shifted returns alongside the outcome. The 90% criterion, confirmation rule and probe schedule are provisional project decisions. See **MIN-DELAY**, **SEQUENTIAL** and **HOLD** for context; this probe rule is not attributed to them.
- **Interaction-budget limitation:** The legacy PoC 1 episode protocol shifts before episode 61 and can produce unequal transition exposure. The optional matched transition protocol below implements the Task 1 equal-interaction comparison. PoC 3 still uses an episode budget. Normalising by observed transitions helps interpretation but does not enforce equal exposure.

**Phase 3 shift pilot.** In one matched seed-101 comparison shortened to 70 training episodes, nominal / shifted checkpoint means at episodes 60 / 65 / 70 were 95.9 / 182.4 / 176.1 for fixed-frequency and 153.0 / 239.2 / 255.6 for change-aware. Both confirmed recovery at episode 70. They used 1,227 and 1,443 online training transitions after the shift, respectively. The change-aware arm emitted 14 eligible pre-shift triggers across 3,254 eligible pre-shift transitions and no eligible post-shift trigger by episode 70. These observations illustrate separate detection and learning outcomes and unequal transition exposure under equal episode budgets. A single reduced pilot does not establish comparative performance.


### Final PoC 1 interaction-budget protocol

Use `python Prototype.py --poc 1 --runs 5 --transition-protocol` for matched interaction budgets. Bare and episode-based commands keep their previous behaviour. The final protocol uses 10,500 live training transitions per arm and switches physics after 3,500 returned training transitions, before transition 3,501. The previous shift settings are unchanged. The seed-101 pilot reached episode 60 after 3,256 and 3,754 transitions, which motivated the common 3,500-transition boundary. The cap is close to the lower exposure in prior 120-episode runs and keeps costs practical. Probe at 4,000, 4,500, 5,500, 7,500 and 10,500 training transitions. These are project budget choices. No research-budget timing or results have been collected under this protocol.

At 3,500 transitions, evaluate the same unchanged policy first in nominal CartPole, then in shifted CartPole, using the same ten evaluation seeds. This second probe occurs before any live shifted training transition. If it already meets the 90% nominal threshold, classify the arm as `not_observably_degraded` by the provisional criterion, rather than crediting it with recovery. This classification concerns the immediate probe only. Later returns can still dip below the threshold, and ten rollouts do not demonstrate statistical equivalence. If the immediate probe is below threshold, require two consecutive later qualifying shifted probes. Report confirmation as the second checkpoint's transition count minus 3,500, and also record the number of training episodes that ended since the shift.

The shift can occur within an episode; no reset, extra transition or artificial terminal target is inserted at the boundary. An episode spanning both regimes is labelled mixed. A budget cutoff within an episode retains its partial progress separately. All independent probes are excluded from the training-transition budget and CPU training time. The verifier checks the budget and checkpoint schedule, and paired comparisons reject incompatible episode/transition protocols.

**Reduced verification pilot.** Both arms completed exactly 1,100 live transitions with 550 nominal and 550 shifted transitions. The nominal/immediate-shifted means were 61.8/57.4 (fixed) and 43.8/50.5 (change-aware). Both immediate shifted means met their arm's 90% threshold. Later shifted means at 650, 850 and 1,100 were 36.2/103.2/397.1 and 16.7/65.4/122.6, respectively. The immediate classification is separate from sustained later performance. This test validates the measurement flow, not comparative research performance.

### 12. PoC 4 continuous control, nominal calibration, and recovery

- **Conceptual:** The SAC actor samples bounded motor commands, and two critics estimate their value. Entropy keeps exploration active while the learned temperature regulates its weight. The predictor monitors how much the next observation differs from its forecast. Change-aware scheduling selects whole SAC cycles, so an actor update is never deliberately scheduled without its critic and temperature updates.
- **Mathematical:** The target is reward plus discounted `min(Q1_target,Q2_target) - alpha × log π(next_action|next_state)` on non-terminated transitions. The actor minimises `alpha × log π(action|state) - min(Q1,Q2)`. The code uses a learned log temperature with target entropy −4, one unit per action dimension. A normalised predictor score is the mean across 24 coordinates of squared delta residual divided by squared nominal scale. The scale is held-out nominal residual RMS with a 0.01 floor; the threshold is the 95th percentile of held-out scores. Recovery requires two later qualifying shifted checkpoints after immediate degradation. At nominal mean −80, the threshold `B - max(10, 0.1 × abs(B))` is −90. A mean of −89 in the immediate shifted probe meets it before any adaptation.
- **Implementation:** `WalkerCommandScale` applies 70% scaling after the shared shift. `WalkerReplay` stores the original command, and separates genuine termination from time-limit truncation for bootstrapping. Both arms run the same seeded random warmup; matching warmup fingerprints check that their nominal interaction histories agree. In the change-aware arm, the first three quarters fit the predictor and the remaining quarter scores a held-out sequence with the predictor held fixed. Evaluation starts after calibration and never contributes samples. Subsequent predictor learning does not change the scales or threshold. The runner times CPU training and predictor inference/training calls, and it maintains distinct evaluation counts and clocks. Evaluation uses the deterministic squashed mean in fresh environments and equal reset seeds. `verify_walker_batch` checks saved pair identity, counts, calibration and aggregates.
- **Interpretation:** Commands reach Box2D with different magnitude after the shift. This can also change its action-related reward penalty, so the result combines changed actuation with a possible direct reward effect. The score is a change indicator and can also rise after exploration changes the visited states. The provisional nominal mean of +200 is a project screening criterion, not a guarantee of task solution. Recovery results from policies below it are descriptive and may reflect recovery to a weak baseline. See **SAC-EXT** for the learning objective and [Gymnasium's Walker source](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/box2d/bipedal_walker.py) for the simulator interface.

**PoC 4 reduced pilot.** One matched CPU pair used 1,600 transitions per arm, a boundary at 900, 400 random warmup transitions, and one PyTorch intra-op thread. Fixed-frequency returned 1,200 SAC cycles, and change-aware returned 331 cycles plus 1,500 predictor steps. Training throughput was 62.0 and 147.2 transitions/s. Predictor inference and training calls used 2.68 s of the change-aware arm's 10.87 s training segment. Nominal, immediate shifted, and final shifted means were −19.35/−14.14/−19.24 and −111.79/−112.19/−111.95, respectively. Neither nominal mean met the provisional +200 screen. The lower update count and shorter run cannot establish an efficiency gain at comparable policy quality. A longer nominal-learning and throughput pilot is needed before approving the planning budget.

### 13. PoC 5 fixed-data SAC and robustness evaluation

- **Conceptual:** A frozen dataset provides examples of walking, stumbling and random motion before training begins. The collector runs Gymnasium's bundled heuristic directly, with no preliminary model training. PoC 5 reuses the online SAC objectives and updates the policy entirely from that dataset.
- **Mathematical:** For nominal commands in the noisy subset, each component becomes `clip(a + ε, −1, 1)`, with independently drawn Gaussian noise of standard deviation 0.05 in command units. The budgets are 30,000 clean, 15,000 noisy and 5,000 random transitions. A cycle completes after the joint critic step, actor step, temperature step and target critic update. The Bellman target bootstraps for time-limit truncations and quota cutoffs. Actual terminations mask the continuation value.
- **Implementation:** `collect_walker_dataset` checks the controller on separate terrain seeds, records real end flags and publishes the checksummed nominal data. `load_walker_offline_replay` validates it before populating private replay. `pretrain_walker_sac` draws seeded minibatches with no simulator access. Its saved boundary contains actor, critics, target critics, temperature and Adam state. `walker_checkpoint` evaluates the frozen actor deterministically on the same ten terrain seeds before comparing nominal and 70%-scaled command conditions. For each condition the mean is the sum of ten undiscounted episode returns divided by ten.
- **Interpretation:** The difference between the two evaluations measures sensitivity of a frozen policy to command scaling, which can also affect the action penalty. It provides no measure of adaptation. Vanilla SAC can select actions poorly covered by the dataset and overestimate their value. CQL addresses this concern in the literature and is not part of PoC 5. The mixture, seeds, update budget and perturbation scale are project choices. [Kumar et al., NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/0d2b2061826a5df3221116a5085a6052-Abstract.html)
- **Official technical documentation:** Farama Foundation's environment documentation was accessed and reviewed for the observation and action spaces, bundled heuristic and episode/reward behaviour. Its relevance was checked against the installed Gymnasium 1.4.0 implementation through the collector and five disjoint-seed rollouts. This is technical documentation. [Gymnasium Bipedal Walker](https://gymnasium.farama.org/environments/box2d/bipedal_walker/)
- **Development evidence:** The verified 50,000-transition artifact contained nine complete clean heuristic rollouts scoring at least +200. None of the complete noisy or random rollouts reached +200. This documents mixed-quality data, with strong demonstrations concentrated in the clean subset. Three-cycle smoke tests checked execution and reproducibility. Final policy quality and budget adequacy remain open until longer approved pilots.


### 14. PoC 6 offline-to-online SAC

- **Conceptual:** PoC 6 starts online learning from the same state that PoC 5 evaluates. It keeps Adam's running statistics and the entropy temperature, so moving online continues optimisation from the pretraining boundary. A new, separately seeded set of streams controls online terrain, actor exploration, replay sampling and SAC updates.
- **Mathematical:** For `n` online insertions, the number of offline transitions resident in the 100,000-slot FIFO buffer is `max(0, min(50,000, 100,000 − n))`. The sampling probability for any one resident entry is `1 / min(100,000, 50,000 + n)` per draw. For example, after 50,001 insertions, 49,999 offline transitions remain. After 100,000 insertions, all resident experience is online. The ratio is determined by capacity and insertion order.
- **Implementation:** `load_walker_offline_replay` places the full verified dataset at the beginning of the buffer. `pretrain_walker_sac` or `restore_walker_pretraining` supplies the same learning state to `run_poc6_bipedalwalker`. The loader validates the PoC 5 attempt's dataset, configuration, seeds and checkpoint before copying its tensors and optimiser state. The online phase uses one SAC cycle per transition, keeps commanded actions in replay, and changes simulator commands beginning with the first transition after the shift boundary. Frozen evaluation uses separate environments and matched seeds.
- **Recovery and timing:** Apply the PoC 4 criterion at the online shift boundary using that policy's nominal mean. The earlier pretrained nominal and scaled evaluations measure the offline policy's robustness. They do not set the recovery threshold. Count inherited offline cycles as historical work when loading a checkpoint. Current measured training time then starts with online fine-tuning. Checkpoint loading and evaluation are reported separately.
- **Saved-result verification:** A single batch can pass individual consistency checks. When corresponding PoC 5 and PoC 6 batches are supplied together, the verifier separately checks compatible dataset checksums, run index, SAC settings and execution environment, then compares initialisation, seeds, model tensors and Adam state. A match supports offline pretraining equivalence. It does not establish equivalent subsequent learning or historical runtime.
- **Attribution and limitations:** SAC and uniform replay reuse established methods. The replay capacity, FIFO handover, shift boundary and evaluation schedule are project decisions. The archive gives a reproducible starting point, while fixed-data value overestimation can carry into fine-tuning. Replacing offline data can also remove useful demonstrations. This comparison measures the effect of adding online learning to the pretrained policy under the selected protocol. It cannot isolate computational benefits of a change-aware update schedule, which PoC 6 does not use. See **SAC-EXT** and **OFFLINE** for the underlying method and limitations.


## Evidence map and outstanding work

| Candidate report claim | Source and code | Evidence or limitation |
|---|---|---|
| The CartPole agent uses DQN with replay and a target network. | **DQN**, `ReplayBuffer`, `DQNAgent.update_policy`, `sync_target` | Reviewed source and code establish the method correspondence. |
| The scheduler changes update activity in dynamic CartPole. | `run_poc1_pure_online`; **PURE** and **HOLD** for comparison | Use matched recorded counts and interaction exposure. No claim of equal cost per step or novelty. |
| The protocol supports matched attempts and checking offline pretraining equivalence. | **REPRO**, `prepare_attempt`, `compare_runs` | Use seed, dataset and state fingerprints. Report device/software conditions. |
| Stage 3A records support verification after export. | `AttemptExecution`, `validate_measurements`, `verify_saved_results` | Reduced-budget comparisons and deliberately inconsistent records checked accounting. They are not final experiment evidence. |
| Change-aware scheduling reduces computation while preserving adaptation speed. | Research question; **PURE**, **HOLD**, **MIN-DELAY**, **FEW-RUN** as context | Pending approved cost and recovery definitions, research-budget data and uncertainty analysis. Stage 3A activity counts and training rewards cannot settle this claim. |

- Review Liu et al. and Gerogiannis et al. before citing their specific methods or findings.
- Complete reading of the relevant PURE, HOLD, LCPO, and change-detection sections. Record the exact assumptions and clarify actual design influence separately from similarities identified later.
- Obtain Page's original text and compare Padakandla's journal and manuscript versions before attributing detailed methods or results.
- Review the implications of replacing offline replay with online transitions and test nominal performance, dataset coverage and budgets during Phase 7 before approving final experiments.
- Before reporting novelty, compare the actual mechanism against related methods and document what was adopted, what was independently developed, and what the evidence supports.
- For Demo 2, practise explaining the Bellman target, why scheduled and returned steps differ, why online transitions are the ratio denominator, and why residual spikes and shorter runs do not independently prove adaptation. Record AI-assisted contributions and owner decisions for university disclosure.
