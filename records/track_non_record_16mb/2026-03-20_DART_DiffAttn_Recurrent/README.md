# DART: Differential Attention Recurrent Transformer

**Author:** Anand K S ([GitHub](https://github.com/anandks2006))  
**Track:** Non-record / unlimited-compute track  
**Experiment date:** 2026-03-20  
**Reported final score:** `val_bpb = 1.85221128`  
**Hardware reported:** Google Colab NVIDIA T4

> **Evidence note:** This is an experimental non-record submission, not an official leaderboard result. The score and run details below are transcribed from the committed `submission.json` and the original experiment notes. The committed `train_log.txt` is empty, so the training trace and reported intermediate validation values cannot currently be independently verified from this repository.

## Summary

DART explores a shared-weight recurrent language model: one transformer block is applied repeatedly, with loop-specific parameters and memory/skip mechanisms intended to make successive passes useful. The submitted run used **4 loops and 16 memory tokens**. The source-code defaults are **16 loops and 32 memory tokens**; those defaults describe the intended configuration, not the configuration recorded for the submitted score.

The experiment is useful as an architectural exploration. It does **not** establish that the recurrent design outperforms a one-pass baseline, nor does it establish the performance of the intended 16-loop configuration.

## Submitted run: recorded configuration

Values in this table come from `submission.json` and the original README. They are reported metadata, not independently re-measured here.

| Setting | Submitted value |
|---|---:|
| Run ID | `rlm_v1_t4` |
| Hardware | Google Colab T4 (free tier) |
| Model dimension | 512 |
| Recurrent loops | 4 |
| Memory tokens | 16 |
| Sequence length | 256 |
| Vocabulary size | 1,024 |
| Training iterations | 2,000 |
| Batch tokens per step | 32,768 (reported in README) |
| Training tokens | approximately 65.5 million (32,768 × 2,000; derived) |
| Model parameters | 3,918,888 (reported in README) |
| Compressed model bytes | 3,554,683 |
| Code bytes | 42,197 |
| Total artifact bytes | 3,596,880 |
| Reported artifact budget use | 22.5% |
| Reported final `val_bpb` | 1.85221128 |
| Reported final `val_loss` | 3.09141515 |

The recorded artifact total is 3,596,880 bytes, approximately 22.5% of the competition's 16,000,000-byte limit. The artifact-size metadata is not a claim that the run met the official leaderboard's time or reproducibility requirements.

## Architecture

The implementation in `train_gpt.py` contains the following elements:

- **Shared recurrent block:** one transformer block is reused for each loop.
- **Differential attention:** two attention paths are combined differentially.
- **Per-loop low-rank query deltas:** loop-indexed parameters specialize query projections.
- **Residual mixing:** learned per-loop mixing between the current hidden state and the original input.
- **Loop embeddings:** a learned loop-position signal.
- **Memory tokens:** learned tokens are prepended to the sequence and retained through recurrent processing.
- **U-Net-style skips:** early-loop states are added into later-loop states.
- **Deep supervision:** a weighted loss is calculated at each loop.
- **Quantization path:** the script quantizes the trained state dictionary and evaluates an int8/zlib roundtrip.

The script also includes components inherited from the competition baseline, including the Muon optimizer, RMS normalization, a squared-ReLU MLP, and tokenizer-aware BPB evaluation. This list describes code present in the submission; it is not a claim that each component independently improves the result.

## Reported results and limitations

The original experiment notes report the following validation trajectory:

| Step | Reported `val_bpb` |
|---:|---:|
| 0 | 4.1040 |
| 500 | 2.0876 |
| 1,000 | 1.9957 |
| 1,500 | 1.9294 |
| 2,000 | 1.8502 |
| Final int8 roundtrip | 1.85221128 |

These values are retained as **reported results**. Because `train_log.txt` is empty, they are not independently auditable from the committed run log.

The original notes also state:

- The final submitted run used 4 loops because the 16-loop configuration was too slow for the available T4 setup.
- The 16-loop configuration was not trained and evaluated at full scale.
- CPU ablations did not conclusively demonstrate that multiple loops outperform a one-loop model.
- Loop dropout was explored during CPU experiments but was not present in the final submitted training run.
- The claimed 0.02–0.05 BPB benefit from loop dropout is an estimate in the original notes, not a measured result for the submitted checkpoint.

Accordingly, the score should not be used to claim a demonstrated advantage over the competition baseline or a validated improvement from recurrence.

## Reproducing the recorded configuration

The following command reproduces the **configuration recorded in `submission.json`**, not a verified bit-for-bit recreation of the original run:

```bash
DATA_PATH=/path/to/fineweb10B_sp1024 \
TOKENIZER_PATH=/path/to/fineweb_1024_bpe.model \
RUN_ID=dart_repro \
N_LOOPS=4 N_MEMORY=16 MODEL_DIM=512 \
TRAIN_SEQ_LEN=256 TRAIN_BATCH_TOKENS=32768 \
ITERATIONS=2000 python train_gpt.py
```

The dataset shards, tokenizer, exact environment, checkpoint, random state, and original training log are not included here. A new run may therefore produce a different score.

### Compilation behavior

The original README said compilation was disabled for the T4 run, but the committed script unconditionally called `torch.compile` for both the optimizer's Newton–Schulz function and the model. That was a source/documentation mismatch.

In this revision, compilation is **opt-in** using `COMPILE=1`; the default is disabled to match the documented T4 execution path. This is a reproducibility-oriented code correction, not proof that the original run used this exact revised file. Enable compilation only in an environment where it has been tested.

## Intended larger configuration (not validated)

The original notes proposed this larger experiment:

```bash
DATA_PATH=/path/to/fineweb10B_sp1024 \
TOKENIZER_PATH=/path/to/fineweb_1024_bpe.model \
RUN_ID=dart_fullscale \
N_LOOPS=16 N_MEMORY=32 MODEL_DIM=512 \
TRAIN_SEQ_LEN=1024 TRAIN_BATCH_TOKENS=524288 \
ITERATIONS=20000 MAX_WALLCLOCK_SECONDS=600 \
python train_gpt.py
```

This is a proposed configuration only. It has not been established by the committed evidence that it completes, fits the available memory, or achieves a particular score. Do not compare its hypothetical performance with the submitted 4-loop result.

## Files and evidence status

| File | Status |
|---|---|
| `train_gpt.py` | Training implementation; compilation is now opt-in |
| `submission.json` | Recorded run metadata and reported score |
| `train_log.txt` | Present but empty; does not substantiate the reported step-by-step trace |
| `README.md` | Experiment description and limitations |

## CPU smoke ablations (new)

The repository includes `ablation_cpu.py`, a small, deterministic CPU experiment that instantiates the **actual DART `RLM` implementation** for 1, 4, 8, and 16 loops. It trains each variant for a few steps on the same seeded synthetic token sequences, measures initial/final held-out cross-entropy in **nats**, and checks the int8 quantize/dequantize roundtrip.

```bash
cd records/track_non_record_16mb/2026-03-20_DART_DiffAttn_Recurrent
python ablation_cpu.py --loops 1 4 8 16 --steps 3 --seeds 1337 --output dart_cpu_ablation.json
```

Requirements: Python, PyTorch, NumPy and SentencePiece. It does not require a GPU, FineWeb shards, or a tokenizer file. It uses AdamW for smoke-test simplicity rather than the original Muon training schedule.

**Interpretation:** This checks execution, gradients, finite loss, and serialization/quantization behavior for multiple loop counts. Synthetic random tokens have no natural-language structure; differences in their losses do **not** establish model quality, language-model BPB, superiority of recurrence, or the feasibility of full-scale training. Training time on CPU does not predict T4/H100 throughput. The output is intentionally written to a local JSON file rather than committed as a purported benchmark result.

## Next experiments

To make the architectural claims testable, run controlled comparisons with the same dataset, tokenizer, token budget, evaluation procedure, and seed policy:

1. One-loop baseline versus 4-loop DART.
2. 4-loop versus 8-loop versus 16-loop DART.
3. With and without loop dropout.
4. Pre-quantization versus int8/zlib roundtrip evaluation.

Record the full console output, environment versions, GPU model, exact command, seed, dataset/tokenizer identifiers, checkpoint hash, and final artifact hash for every run. Report multiple seeds where feasible. Until those experiments are completed, treat DART as an interesting, incomplete research experiment rather than a proven architecture improvement.
