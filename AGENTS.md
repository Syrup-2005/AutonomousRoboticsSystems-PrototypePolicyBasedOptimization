# Project instructions for coding agents

## Research objective
Change-aware policy updates for computationally efficient reinforcement learning in dynamic environments. Investigate whether change-aware updates reduce computation while preserving adaptation speed.

## Coursework-first development priorities

- Prioritise completing the ARS undergraduate coursework and answering the research question across CartPole and BipedalWalker.
- Preserve existing implementations, documentation, experimental records and GitHub history. Retain working features even when they exceed the coursework requirements.
- Add functionality only where it directly supports experimental requirements, essential measurements, academic understanding or software correctness.
- Use the simplest academically defensible implementation. Avoid unnecessary abstractions, extensive architectural expansion, unrelated restructuring and excessive edge-case engineering.
- Maintain existing reproducibility, validation, documentation and research integrity safeguards. Extend them only as needed for the approved work.
- Keep implementation plans and completion reports concise. Maintain relevant academic references and beginner-readable methodology explanations.
- Defer optional software improvements until after coursework submission.
- With all six PoCs implemented, prioritise Phase 7 full-system testing, approved final experiments, result analysis, the conference paper and Demo 2 preparation.
- Continue the GitHub recovery checkpoint workflow after verified development phases. Obtain explicit approval before committing, tagging or pushing.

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

## Experimental measurement, verification and research integrity

- Treat performance metric accuracy, reproducibility, traceability and independent verification as core research requirements.
- Define each performance metric, its unit, calculation method, measurement boundaries and interpretation before implementing it.
- Preserve sufficient raw measurements to independently recalculate all derived metrics and aggregate statistics.
- Count actual executed optimizer steps rather than attempted policy updates.
- Record environment interaction counts to enable normalized computational comparisons.
- Distinguish DQN updates, SAC update cycles, actor updates, critic updates, entropy-temperature updates and dynamics predictor updates where applicable.
- Measure total training duration and dynamics predictor overhead. Account for asynchronous GPU execution where relevant and distinguish training, evaluation and dataset collection time.
- Keep training rewards and independent evaluation rewards clearly separated.
- Define environmental change detection, adaptation speed, recovery thresholds and acceptable performance degradation before final experimental testing.
- Record failed, interrupted and unrecovered attempts explicitly. Do not silently omit unfavourable results.
- Preserve experiment configurations, initial model parameter fingerprints, random seeds, dataset checksums, software versions and optional Git provenance.
- Ensure aggregate statistics can be independently recalculated from saved individual experimental records.
- Plan a lightweight result verification mechanism that can validate previously saved experimental outputs without retraining agents.
- Verify consistency between raw measurements, individual JSON records, aggregate CSV summaries and any generated research figures.
- Distinguish successful data consistency verification from evidence supporting the research hypothesis.
- Never modify experimental results to favour the proposed approach or selectively report successful attempts.
- Document measurement limitations, sources of uncertainty and potential confounding factors.
- Explain all measurement mechanisms in beginner-readable comments so the user can independently explain and verify them during the academic demonstration.

- Applicable reproducibility and performance metric validation must occur before experimental results are published as valid completed results. Preserve invalid or incomplete records and available raw evidence for investigation, clearly record validation failures and exclude invalid measurements from applicable aggregates. Distinguish individual-run verification from cross-run comparison verification. Independent post-export verification must remain available without modifying the original experimental records.

Introduce these mechanisms in their appropriate approved development phases. Do not implement new metrics or verification functionality without prior discussion and approval.

## Execution and logging
- Use `python Prototype.py --poc 1 --runs 5` (likewise for PoCs 2–6). The bare command runs the historical CartPole sequence. Use `--transition-protocol` with PoC 1 for the matched interaction-budget protocol and `--verify-results` with saved batch directories for read-only checks.
- Provide terminal summaries and automatically export individual JSON logs and aggregate CSV summaries under results/cartpole/poc1 through poc3 and results/bipedalwalker/poc4 through poc6.
- Use unique batch identifiers or timestamps to prevent overwrites. Record configurations, seeds, metrics and failures; do not silently omit failed runs. Human-readable text logs are optional.
- Keep datasets and generated outputs separate from source code. Discuss repository inclusion of large generated files before committing them.

## Experiment execution time limits

- Support an optional, configurable per-attempt time limit in seconds. Define and record the timing boundaries and use a monotonic elapsed-time clock.
- Document whether enforcement is cooperative or hard and explain its limitations. Apply the same fixed allowance to comparable approaches, including both arms of each pair. Establish final research limits through pilot testing before collecting final results. Prepare and validate the shared offline dataset before final timed comparisons so neither approach pays a one-off collection cost.
- Record timeouts as a distinct unsuccessful execution outcome. Preserve the configured limit, elapsed duration, termination reason, available raw measurements, completed episodes, environment transitions and executed optimizer updates. Use the existing export integrity mechanisms.
- Exclude timed-out attempts from completed-run performance aggregates and mark a pair incomplete when either arm times out. Report timeout counts, other failure counts and completion rates. Return an unsuccessful batch exit status when an attempt times out. Keep completion rates beside completed-run statistics in subsequent analysis. Those statistics describe completed attempts only when timeouts occur.
- Continue subsequent scheduled attempts after safe cleanup. Do not automatically retry a timed-out attempt, extend its allowance, or overwrite previous results.
- A run that completes its intended experimental budget remains eligible for validation regardless of learning performance or adaptation outcome.
- Verify timeout detection, partial evidence preservation, cleanup, subsequent attempt execution and aggregate exclusion with lightweight checks.

## Data retention and local storage

- Never automatically delete experimental results solely because of age, poor performance, failed validation or timeout.
- Protect final research evidence against accidental deletion. Plan a clear distinction between development, pilot and final research results as the workflow evolves.
- Future cleanup must preview affected files and require explicit user confirmation.
- Future archival must preserve raw measurements, metadata, dataset provenance and verification information. Verify archive integrity before offering deletion of original files.
- Limit temporary-file cleanup to files safely attributable to the operation that created them. Do not disturb active experiments or published results.
- Keep storage management local and independent of GitHub and internet access.
- Exclude generated results, datasets, temporary files and caches from Git by default. Ask before including generated data or removing previously tracked files.

## Code organisation and structural consistency

Maintain a single, well-organised, beginner-readable Python file that the user can navigate, understand, maintain and explain independently during the academic demonstration.

- Follow the user's existing organisation, formatting conventions, commenting style and section separators in Prototype.py.
- Keep all imports together at the beginning of the file. Group standard Python libraries and third-party libraries appropriately.
- Preserve the project overview, research objectives, PoC descriptions and limitations near the beginning of the file.
- Keep global configuration and experimental settings in their designated sections.
- Group related classes and function definitions according to their responsibilities.
- Place new functions within their appropriate existing sections rather than automatically appending them to the end of the file.
- Keep shared environment, replay buffer, dynamics predictor, neural network, agent, training and evaluation components clearly identifiable.
- Maintain separate, clearly labelled sections for CartPole and BipedalWalker components.
- Keep all six PoCs clearly labelled, individually identifiable and arranged in numerical order within their respective environment sections.
- Keep shared experiment execution, logging, export and statistical aggregation functions in their designated infrastructure section.
- Keep main() and the Python entry point at the bottom of Prototype.py.
- Follow the existing section separator style and use descriptive section headings to make navigation easier in VS Code.
- Explain the intended placement of significant new functions and classes during implementation planning.
- Avoid unnecessary code movement, duplicated functions, excessive abstraction and unrelated refactoring.
- Preserve the original experimental logic and comments unless changes have been explicitly approved.
- When structural changes are necessary, explain why they are required and verify that they do not unintentionally alter execution behaviour, initialisation order or random number generation.
- Review structural consistency alongside commenting quality and functional correctness at the end of every development phase.

## Code comments
- Preserve original comments and experimental logic when adding documentation. Keep comment-only changes free of executable changes, including changes to defaults, training schedules and random number generation.
- Write beginner-readable comments that explain the purpose of each significant section or function, how its main steps work, and why a choice matters when that is not evident from the code. Use the project's terminology so the implementation can be explained during the academic demonstration.
- Document meaningful inputs, outputs, assumptions and edge cases where helpful. For experiment infrastructure, explain configuration and run selection, paired run indices, recorded metrics, output files, and how failures and interruptions are handled.
- Keep comments close to the code they describe. Avoid restating obvious statements. Distinguish current behavior from planned work, and avoid claims that exceed what the code records or what tests established.
- Verify comment accuracy against the implementation. For comment-only changes, compare executable code with the prior version and confirm the original experiments and their comments are preserved.

## Research foundations, attribution and originality

- Ensure significant research algorithms, experimental mechanisms and methodological decisions are informed by relevant academic literature where applicable.
- Identify relevant research foundations before implementing substantial new research functionality.
- Distinguish established algorithms, literature-inspired adaptations, project-specific design decisions and the user's proposed research contributions.
- Prefer original research publications, peer-reviewed literature and authoritative academic sources.
- Verify bibliographic information and the relevance of a paper before citing it.
- Do not fabricate references, authors, publication dates, DOIs, findings or claims of novelty.
- Do not claim that a research paper supports a particular implementation decision unless the paper actually supports that claim.
- Include concise academic references in code comments for significant algorithms and literature-derived mechanisms where appropriate.
- Preserve independent implementation and beginner-readable explanations.
- Do not copy external source code without explicit approval, appropriate attribution and compliance with its licence.
- If external code is adapted, clearly document its source, licence and modifications.
- Recommend maintaining a separate research reference register that maps academic literature to implementation components and intended report sections.
- Explain how each significant research mechanism relates to existing literature and how the project's approach differs.
- Do not force citations onto ordinary programming infrastructure or independently developed design decisions.
- Avoid unsupported claims of originality or novelty.
- Clearly distinguish AI-assisted contributions and comply with applicable university academic integrity and disclosure requirements.
- Never alter experimental results to support a predetermined research conclusion.

During each relevant development phase, include a short literature and attribution assessment alongside the architecture proposal and implementation verification.

### Literature comparison and final report preparation

- Maintain a traceable record of research papers relevant to the prototype's algorithms, methodologies and experimental design.
- For each relevant publication, document its original methodology, similarities to the current prototype, differences from the current implementation and the project's independent contribution.
- Distinguish methodologies directly adapted from literature from independently developed ideas that resemble existing research.
- Record whether a publication influenced the original design or was identified during a subsequent literature review.
- Identify the specific sections, equations or findings within a publication that support methodological decisions where possible.
- Preserve sufficient reference information to support accurate academic citations in the final report.
- Investigate existing approaches before making claims of research novelty.
- Ensure the final report acknowledges relevant similar approaches and explains how the prototype adapts, combines or extends established methodologies.
- Do not misrepresent established research methodologies as original inventions.
- Do not retrospectively attribute independently developed ideas to publications that did not influence their development.
- Ensure that claims about the project's contribution remain proportionate to the verified literature and experimental evidence.

These requirements apply throughout all remaining development phases and must be considered when preparing the final academic report.

### Research reference register and methodology explanations

- Maintain a separate Research_References.md register after the project owner approves its proposed structure and initial contents. The register must let the owner understand, independently verify and academically justify significant research methods for the report and Demo 2.
- For each academic reference, record the full title, authors, year, venue, DOI or stable publication URL, publication and peer-review status, and whether the original paper was accessed and reviewed. Record the verification status and any access or review limitations. A title, abstract or URL alone does not establish full verification.
- Document the research question, original methodology, relevant mathematical definitions, principal findings and limitations. Record the specific sections, equations or findings reviewed when available. Leave unverified details explicitly pending.
- Explain each source's relationship to the project, what was directly adopted or adapted, what was found retrospectively, and how the prototype differs. Link it to relevant Prototype.py functions or sections and identify potential use in the final report.
- Distinguish established academic algorithms and methodologies, directly adopted or adapted research methodologies, independently developed project-specific implementations, related research discovered after implementation, official technical documentation, and supporting software engineering decisions. Keep the date and role of a reference clear when multiple categories apply.
- Never fabricate references, publication details, equations, findings or claims of originality. Attribute project-specific thresholds, seed values, experimental settings and implementation decisions to academic sources only where the source explicitly supports that attribution.
- For each significant implementation stage, provide a beginner-readable explanation of the underlying concepts, mathematical definitions, implementation logic, research justification and limitations. Keep these explanations traceable to the relevant code, evidence and approved project decisions.

- Track bibliographic status, original-paper access, scope reviewed and implementation relevance status separately. Relevance status must identify whether the source's method has been examined against the actual prototype.
- Explain each significant method at conceptual, mathematical and implementation levels. Include variables, units, assumptions, calculations, the relevant functions and outputs, and worked examples where helpful.
- Link references, code and experimental evidence to proposed report claims. Retain unresolved literature and attribution questions for Demo 2 and mark future methods as preparation until they are implemented.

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

## Full-system testing and debugging

- During Phases 4–6, perform targeted smoke tests, short pilots and essential correctness checks needed to verify each implementation before progressing.
- Once all six PoCs are implemented, conduct a dedicated full-system testing and debugging phase covering integration, regressions, reproducibility, measurement integrity and software reliability across the entire prototype.
- Prepare a consolidated testing checklist with each objective, reproducible execution command, expected behaviour, observed behaviour and pass/fail status. Include commands the project owner can independently run and verify, and leave unexecuted checks clearly marked.
- Resolve and retest identified defects before final research experiments. Keep development and testing artifacts separate from final research evidence. Distinguish compatibility with historical records from checks newly enforced on available evidence.
- Begin full research experiments only after full-system testing is complete and the project owner has explicitly approved the final experimental configurations.
- Continue the existing recovery checkpoint workflow and obtain explicit approval before committing, tagging or pushing.

## Commit documentation and versioning

- Treat each verified development checkpoint as a documented development patch.
- Provide a descriptive commit title and a detailed commit body.
- Document added features, changed functionality, fixes, preserved functionality, verification results, known limitations and the intended next development phase where applicable.
- Distinguish synthetic verification, smoke tests, source-code reviews and full experimental testing.
- Never claim unexecuted tests passed.
- Recommend annotated Git version tags for significant verified milestones.
- Maintain chronological development evidence without rewriting previous commit history.
- Request explicit user approval before committing, tagging or pushing.
- Do not modify README.md without explicit permission.
