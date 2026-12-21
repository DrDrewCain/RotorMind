# Changelog

## RotorMind v1 · Unreleased

- Allow noncommercial research and require written permission for commercial
  AI use under the [RotorMind license](LICENSE). Preserve earlier MIT grants.
- Run the local sparse model with reusable expert slots using `?edge=1`.
  The full-resident mode remains available for throughput comparisons.
- Learn trip estimates from completed deliveries and compare visual and
  nonvisual forecasts on the same orders. Add held-out motion, retrieval,
  delivery and weather evaluations.
- Add a locally trained audio encoder for ten simulator intents. Voice
  starts off, requires a tap and produces a draft for explicit confirmation.
  Device mute revokes capture. The local host also supports `--no-voice`.
- Allow self-hosted classification tuning with a low-rank task adapter and
  independent train, validation and test splits.
- Consolidate Python package metadata and include nested source packages.
  Keep existing checkpoint paths and Python imports compatible.
- Validate prompts, sampling arguments and context lengths in the original
  text example.

## Earlier text experiments

The original implementation introduced the dense transformer, BPE tokenizer,
LoRA adapters, experience replay, elastic weight consolidation and training
utilities. Its results belong to those checkpoints. See the
[model card](MODEL_CARD.md) for the current simulator evaluation.
