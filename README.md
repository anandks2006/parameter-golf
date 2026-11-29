# Anand K S — Parameter Golf experiments

This repository is a working collection of experiments based on the [OpenAI Model Craft Challenge: Parameter Golf](https://github.com/openai/parameter-golf).

## Featured work: DART

**DART (Differential Attention Recurrent Transformer)** is my non-record, unlimited-compute-track experiment exploring a shared transformer block reused recurrently across multiple loops.

- [DART submission folder](records/track_non_record_16mb/2026-03-20_DART_DiffAttn_Recurrent/)
- [DART architecture and experiment notes](records/track_non_record_16mb/2026-03-20_DART_DiffAttn_Recurrent/README.md)
- [Recorded submission metadata](records/track_non_record_16mb/2026-03-20_DART_DiffAttn_Recurrent/submission.json)
- [Artifact and reproducibility audit](records/track_non_record_16mb/2026-03-20_DART_DiffAttn_Recurrent/ARTIFACT_STATUS.md)

The recorded metadata reports `val_bpb = 1.85221128` for a 4-loop, 16-memory-token configuration trained for 2,000 iterations on a Google Colab T4. This is a **non-record experiment**, not an official leaderboard placement or independently verified record.

## About this repository

The repository also contains upstream challenge materials and other participants' records. Those entries are not my work unless explicitly attributed to me. The upstream challenge rules, evaluation requirements, and attribution are maintained by [OpenAI's original repository](https://github.com/openai/parameter-golf).

## Research and attribution

DART was developed with AI-assisted coding and research support. The DART experiment notes describe the respective contributions and inspirations. The architecture decisions, experiment direction, and evaluation judgments should be read in that context.

For third-party code attribution, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
