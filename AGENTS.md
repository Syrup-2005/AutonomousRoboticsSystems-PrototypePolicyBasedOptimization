# Project instructions for coding agents

## Research objective
Change-aware policy updates for computationally efficient reinforcement learning in dynamic environments. Investigate whether change-aware updates reduce computation while preserving adaptation speed.

## Scope and implementation
- Keep all six independently callable PoCs in Prototype.py. Do not split implementation into modules without user approval.
- Preserve existing CartPole PoCs 1–3, comments and Demo 1 results. Do not alter their experimental logic without explicit approval.
- PoC 1: CartPole online fixed-frequency versus change-aware DQN. PoC 2: offline DQN. PoC 3: hybrid offline-online DQN.
- PoC 4: BipedalWalker online fixed-frequency versus change-aware SAC. PoC 5: offline SAC. PoC 6: hybrid offline-online SAC.
- Implement a separate continuous-action SAC agent, replay handling and dynamics predictor for BipedalWalker. Do not reuse discrete-action DQN components unchanged.
- Plan to reuse the same saved BipedalWalker offline dataset for PoCs 5 and 6. Dataset collection strategy, shift mechanism and SAC hyperparameters require discussion and approval before implementation. Verify environment API compatibility.
- Prefer beginner-readable, targeted changes; avoid unnecessary refactoring. Explain algorithms, alternatives and trade-offs before substantial edits.

## Experimental methodology
- Minimum three runs per PoC; five recommended. Support fixed model initialization across repeated runs, including equivalent initial parameters for paired comparisons. Standardize starting and evaluation conditions. Separate initialization randomness from training, exploration, replay sampling and environment randomness; record all seeds. Discuss exact seed protocol before implementation.
- Keep other experimental settings controlled. Document dataset provenance and evaluation protocol.
- Record per-run reward, stable/shifted evaluation where applicable, update counts (distinguish actor, critic and predictor updates where relevant), training wall-clock duration, predictor overhead and adaptation metrics. Define adaptation metrics before testing.
- Report mean and standard deviation; do not describe reward as classification accuracy. Fewer policy updates alone do not establish total computational savings. Include detector cost and discuss limitations.
- Never fabricate results or claim unexecuted tests passed. Distinguish smoke tests from full experiments. Discuss fairness and limitations of offline SAC on fixed datasets.

## Execution and logging
- Proposed CLI: python Prototype.py --poc 1 --runs 5 (likewise 2–6; optional all). These commands are not assumed implemented. Inspect existing entry point before changing it.
- Provide terminal summaries and automatically export individual JSON logs and aggregate CSV summaries under results/cartpole/poc1 through poc3 and results/bipedalwalker/poc4 through poc6.
- Use unique batch identifiers or timestamps to prevent overwrites. Record configurations, seeds, metrics and failures; do not silently omit failed runs. Human-readable text logs are optional.
- Keep datasets and generated outputs separate from source code. Discuss repository inclusion of large generated files before committing them.

## Code comments
- Preserve original comments and experimental logic when adding documentation. Keep comment-only changes free of executable changes, including changes to defaults, training schedules and random number generation.
- Write beginner-readable comments that explain the purpose of each significant section or function, how its main steps work, and why a choice matters when that is not evident from the code. Use the project's terminology so the implementation can be explained during the academic demonstration.
- Document meaningful inputs, outputs, assumptions and edge cases where helpful. For experiment infrastructure, explain configuration and run selection, paired run indices, recorded metrics, output files, and how failures and interruptions are handled.
- Keep comments close to the code they describe. Avoid restating obvious statements. Distinguish current behavior from planned work, and avoid claims that exceed what the code records or what tests established.
- Verify comment accuracy against the implementation. For comment-only changes, compare executable code with the prior version and confirm the original experiments and their comments are preserved.

## Documentation and academic integrity
- README.md is maintained by the user. Do not edit it without explicit permission. Supply verified execution commands and output descriptions for the user to document.
- After implementation, testing and final report completion, prepare a separate Demo2_Guide.md with execution instructions, verified outputs, explanations and likely demonstration questions.
- Final report: maximum four main pages, two parallel columns, plus one additional page for references and appendix (including overflow figures). Confirm institutional formatting requirements.
- Explain what each significant change does, why it is needed, how it works, alternatives, testing and limitations. The user must be able to explain the work independently.
- Clearly identify AI contributions and user decisions; support the user's AI logbook and follow university disclosure requirements.

## Workflow and permissions
- Inspect current code and git status before edits. Propose architecture first and implement in small approved stages.
- Suggested order: agree initialization and evaluation protocol; add shared CLI and logging without changing existing CartPole logic; implement SAC and PoC 4; implement dataset collection and PoCs 5–6; verify all PoCs; run repeated experiments; analyze results; complete report; prepare Demo 2 guide.
- Do not commit, push, overwrite existing work, or launch expensive full experiment batches without user approval.
- GitHub integration is a personal development choice and an optional feature of the workflow. The academic project has no GitHub requirement. Keep Git optional at runtime and allow experiments, summaries and exports to work without Git installed, a Git repository, or GitHub access. Record local Git provenance when available. Do not assume shared conversation history or access to unsaved local edits.
- After each development phase is verified, report the results and request explicit approval for that phase's GitHub recovery checkpoint. Once approved, commit the verified changes and push the checkpoint to the agreed GitHub branch. Phase approval alone does not authorize the commit or push. The checkpoint is an optional personal development workflow, and local research execution remains independent of Git and GitHub.
