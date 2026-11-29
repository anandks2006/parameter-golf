# DART artifact status and reproducibility notes

This file records what can and cannot currently be verified from the files committed in this submission folder.

## Recorded configuration

The committed `submission.json` identifies run `rlm_v1_t4` and records:

| Field | Recorded value |
|---|---:|
| Validation BPB | 1.85221128 |
| Validation loss | 3.09141515 |
| Model dimension | 512 |
| Recurrent loops | 4 |
| Memory tokens | 16 |
| Sequence length | 256 |
| Vocabulary size | 1,024 |
| Iterations | 2,000 |
| Hardware | Google Colab T4 (free tier) |
| Model bytes | 3,554,683 |
| Code bytes | 42,197 |
| Total bytes | 3,596,880 |
| Budget used | 22.5% |

These are the values recorded in the repository metadata; this note does not independently re-run or validate the training.

## Training log is empty

The committed `train_log.txt` exists but contains **zero bytes**. It is not a full training log and does not provide step-by-step evidence for the reported run. The README's earlier description of it as a full training log is inaccurate.

The README's step table and reported final score should therefore be understood as author-recorded results, not independently auditable from the committed log file. Do not fabricate or backfill a log from the README table.

## Script defaults versus submitted run

The training script is configurable through environment variables. Its defaults are not the same as the recorded submission:

- The script defaults to 16 loops and 32 memory tokens.
- The recorded submission metadata specifies 4 loops and 16 memory tokens.
- The README's reduced-run command overrides those values and is a starting point for reproducing the known configuration.

A command that reproduces the listed high-level settings is not automatically an exact reproduction. The repository does not currently preserve a complete environment snapshot and complete run log sufficient to prove that every optimizer, schedule, data, dependency, and runtime setting matches the original run.

## Reproduction status

**Status: configuration documented; exact reproduction not independently established.**

Before claiming exact reproducibility, preserve:

1. Exact source commit and script hash used for the run.
2. Full environment/dependency versions and hardware/runtime details.
3. Exact dataset and tokenizer artifact identifiers/checksums.
4. Every training and optimizer hyperparameter, including defaults that were not overridden.
5. Original unedited training and validation logs.
6. Final artifact and round-trip evaluation output, with checksums.

The current metadata is useful evidence of the reported run, but it is not a substitute for these artifacts.
