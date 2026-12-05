# Reference results

This archive preserves reduced development tests for regression, sampling and reproducibility. These batches are not final research evidence and do not establish learning quality, computational savings or recovery. The original generated results and datasets remain in their Git-ignored directories.

## Inventory and provenance

Each group contains `pocN/<batch-id>/` folders with the original batch manifest, run JSON, summary CSV and, for PoC 1, paired timing CSV. `inventory.csv` maps each file to its original path and records original and archived SHA-256 hashes and sizes. `verification.txt` captures a read-only recheck using the Phase 7C verifier, with machine-specific path prefixes replaced for readability. The archived JSON replaces only the workspace prefix with `<PROJECT_ROOT>`. The original suffix, scientific measurements and Git provenance are retained. CSV files are byte-identical. Original bytes can be checked against the inventory.

| Group | PoC | Original batch identifier | Reduced configuration |
|---|---:|---|---|
| 7b-individual | 1 | 20261205T013639396035Z-a29123da5ccf | 760 training transitions, shift after 520, post-shift checks at 600, 680, 760 |
| 7b-individual | 2 | 20261205T013653592208Z-2743c4ca51a2 | 3 offline DQN steps |
| 7b-individual | 3 | 20261205T013702863441Z-243c450b505a | 3 offline DQN steps and 2 online episodes |
| 7b-individual | 4 | 20261205T013711872878Z-bf369b9dd1bb | 320 transitions, shift after 280, warmup 256, evaluation interval 20 |
| 7b-individual | 5 | 20261205T013753827287Z-6770bd28d1dc | 3 offline SAC cycles |
| 7b-individual | 6 | 20261205T013813048493Z-d539792c05a7 | Fresh pretraining, 3 offline cycles, 12 online transitions, shift after 6, evaluation interval 3 |
| 7b-individual | 6 | 20261205T014139922002Z-39569ecb2b31 | Same online configuration, restored from the individual PoC 5 batch |
| 7b-combined | 1 | 20261205T014452834025Z-6afb8bb97ed8 | 760 training transitions, shift after 520, post-shift checks at 580, 650, 760 |
| 7b-combined | 2 | 20261205T014500132300Z-2db70a8adae0 | 3 offline DQN steps |
| 7b-combined | 3 | 20261205T014500457041Z-b418142e78da | 3 offline DQN steps and 2 online episodes |
| 7b-combined | 4 | 20261205T014500810246Z-ba326be91710 | Same reduced PoC 4 configuration |
| 7b-combined | 5 | 20261205T014521066956Z-bbf41b3a31a6 | 3 offline SAC cycles |
| 7b-combined | 6 | 20261205T014530329530Z-9375d8f723d2 | Same fresh PoC 6 configuration |
| 7c-reliability | 4 | 20261205T015011564730Z-daa0f5f4e621 | Same reduced PoC 4 configuration, CPU training timing enabled |
| 7c-reliability | 4 | 20261205T015157349691Z-96d6f8909640 | Same configuration, two runs per arm, 0.001-second timeout |
| 7c-reliability | 4 | 20261205T015157697969Z-d0947f632b61 | Same reduced PoC 4 configuration, training timing disabled |

All batches report HEAD `bc8ef6f60f455f58299898b638ffa4fb3007994a` (Phase 6, tag `v0.6.0`). Phase 7B records list only the untracked editor directory. Phase 7C records were made with uncommitted corrections to the prototype and documentation. The HEAD field alone cannot identify that working tree. The `Prototype.py` SHA-256 at archive recheck was **9ff9d4cb54561f4d59a26860fa1f3169916b6477e7d6174141b6efb109526646**.

The JSON records contain the complete configuration, initial weight fingerprints, training and evaluation seeds, software versions, device, PyTorch thread counts and recorded thread environment variables. These batches used CPU. The recorded intra-op thread counts were eight for the individual 7B tests and one for the combined and 7C tests. Run index 1 uses root training seed 101. The second timeout run uses run index 2 and the corresponding seed schedule. Where applicable, deterministic evaluation uses seeds 2001–2010. Exact derived stream seeds are in each run record.

### Dataset identities

| Dataset | File SHA-256 | Content SHA-256 |
|---|---|---|
| CartPole nominal uniform-random, 10,000 transitions | `77191c42545b809716f6ee9086a096b818af2c7abfb6c4a27360ffec8a6c5ca2` | `0c65344c060c245b851db13566a088c17e9e2e63d80933d8cb2a67d085a17c9d` |
| Walker nominal mixture, 50,000 transitions | `1917097434064ab90bae20a0424763b880b1e9c5881d834ab05d7e92c06a16c8` | `4dc173f06121d7619c713533126323dfc90db209a29588ea23c24e536c6e823e` |

CartPole collection uses seed 1000 with separate derived reset and action seeds. Walker collection uses terrain seeds starting at 3001, perturbation seed 4001 and random action seed 4002. Walker quotas are 30,000 clean heuristic, 15,000 lightly perturbed heuristic and 5,000 random transitions. The manifest includes collection duration, so a fresh collection should not be expected to recreate the original file checksum.

## Reduced reproduction commands

Run from the project root. Use the approved reference working tree for Phase 7C behaviour and match the recorded software and thread settings for exact learning comparisons. The commands generate new batches under `results/`.

```powershell
@'
import Prototype as p

# True reproduces the combined configuration; False uses the individual test
# settings. To run one individual case, set selected to that PoC number.
combined = True
selected = None
p.torch.set_num_threads(1 if combined else 8)
p.POC1_TRANSITION_SETTINGS.update(
    transition_budget=760,
    shift_transition=520,
    evaluation_transitions=[580, 650, 760] if combined else [600, 680, 760],
)
p.POC_SETTINGS[2]["training_steps"] = 3
p.POC_SETTINGS[3].update(offline_training_steps=3, online_episodes=2)

commands = [
    ["--poc", "1", "--transition-protocol"],
    ["--poc", "2"],
    ["--poc", "3"],
    ["--poc", "4", "--walker-steps", "320", "--walker-shift", "280",
     "--walker-warmup", "256", "--walker-eval-interval", "20"],
    ["--poc", "5", "--offline-updates", "3"],
    ["--poc", "6", "--offline-updates", "3", "--walker-steps", "12",
     "--walker-shift", "6", "--walker-eval-interval", "3"],
]
for args in commands:
    if selected is None or int(args[1]) == selected:
        code = p.main(args)
        if code:
            raise SystemExit(code)
'@ | python -B -
```

For restoration, select PoC 6 alone in the same harness and append `["--pretraining-batch", path]` to its argument list, using the actual original or newly generated compatible PoC 5 batch directory. Match its recorded execution environment as well as its three-cycle budget.

```powershell
$env:OMP_NUM_THREADS = '1'
python -B Prototype.py --poc 4 --walker-steps 320 --walker-shift 280 --walker-warmup 256 --walker-eval-interval 20
python -B Prototype.py --poc 4 --walker-steps 320 --walker-shift 280 --walker-warmup 256 --walker-eval-interval 20 --training-timing off
python -B Prototype.py --poc 4 --walker-steps 320 --walker-shift 280 --walker-warmup 256 --walker-eval-interval 20 --runs 2 --timeout 0.001
```

The first two runs should have identical counters and deterministic evaluation evidence under matched conditions. Measured training clocks, startup, evaluation latency, total attempt time, batch time and timeout overrun vary. The timeout test expects an unsuccessful exit and completed-run exclusion. A cooperative deadline cannot preempt a blocked call. The exact timeout phase and partial progress can vary.

Phase 7C also injected overruns at both validation boundaries, interruption and export failure, and tested rejection of corrupted measurements and a changed Adam moment. Those disposable fixtures were not exported as historical batches. The archive contains the real timeout batch and a fresh cross-batch verification transcript.

## Verification and external files

The archived PoCs 1–4 can be checked directly for saved-result consistency. Supply both PoC 2 and PoC 3 folders for the CartPole cross-run check. The portable copies of PoCs 2 and 3 report the dataset file as `UNVERIFIED` until the original CartPole dataset is supplied and the path is restored in a temporary copy. An overall `UNVERIFIED` can still return exit code 0.

```powershell
$folders = 1..4 | ForEach-Object { Get-ChildItem "reference_results/7b-combined/poc$_" -Directory }
python -B Prototype.py --verify-results $folders.FullName
$reliability = Get-ChildItem reference_results/7c-reliability/poc4 -Directory
python -B Prototype.py --verify-results $reliability.FullName
```

For complete PoC 5/6 verification, use the **original** local batch paths below. The verifier needs the exact local Walker dataset and the matching `pretraining_001.pt` beside each run JSON. It checks both checkpoint and dataset hashes. Supplying a compatible PoC 5 and PoC 6 together also compares their pretraining state. The archive-only JSON and CSV remain available for inspection and aggregate recalculation without those binary files.

```powershell
python -B Prototype.py --verify-walker-dataset datasets/bipedalwalker/nominal-mixture-v1-50000.npz
$p5 = 'results/bipedalwalker/poc5/20261205T014521066956Z-bbf41b3a31a6'
$p6 = 'results/bipedalwalker/poc6/20261205T014530329530Z-9375d8f723d2'
python -B Prototype.py --verify-results $p5 $p6

$individual5 = 'results/bipedalwalker/poc5/20261205T013753827287Z-6770bd28d1dc'
$fresh6 = 'results/bipedalwalker/poc6/20261205T013813048493Z-d539792c05a7'
$restored6 = 'results/bipedalwalker/poc6/20261205T014139922002Z-39569ecb2b31'
python -B Prototype.py --verify-results $individual5 $fresh6 $restored6
```

To check the archived copies themselves with the binaries, use a temporary working copy of each affected archived batch. Restore `<PROJECT_ROOT>` to the JSON-escaped local workspace prefix in the batch and run JSON, or update just the path fields to point to the same exact local dataset and source batch. Put the checkpoint from the corresponding inventory row beside its run JSON for PoCs 5 and 6. Run `--verify-results` on the temporary directories. The archive recheck used this method for full verification of both 7B groups. The public archive alone cannot establish checkpoint-level equivalence.

Each of the five external checkpoints is 3,267,995 bytes. Keep them local for this lightweight archive. The inventory records each original SHA-256 so copies can be identified. A positive saved-result check establishes record consistency within the available evidence. Timing values cannot independently prove historical runtime, and Phase 7B and 7C Walker batch clocks use different start boundaries.
