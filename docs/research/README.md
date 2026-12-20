# Research records

These notes preserve methods, negative results and decisions made during
development. Older names such as MiniMac and MiniMac-13 identify the builds
used in those runs. Use the [model card](../../MODEL_CARD.md) for current
metrics and the [guides](../README.md) for supported workflows.

## Reports

| Question | Record |
| --- | --- |
| How did the live latent experiments turn out? | [Summary](reports/live-latent-summary.md) · [Full run log](reports/live-latent.md) |
| Do latent features help when labels are scarce? | [Few-label comparison](reports/latent-few-labels.md) |
| Did the readouts collapse? | [Stability tests](reports/collapse-tests.md) |
| What happens when the fleet scores its own deliveries? | [Delivery learning](reports/live-learning.md) · [Decision comparison](reports/minimac-decides.md) |

## Designs and evaluation plans

Plans document hypotheses and intended tests. Read the corresponding
reports before treating a proposal as implemented.

- **Learning** — [Initial world model](proposals/minimac-learns-the-world.md),
  [decision design](proposals/thinking.md), [long run](proposals/live-long-plan.md),
  [encoder comparison](proposals/live-next-plan.md), [possible uses for R1](proposals/where-r1-could-act.md).
- **Deliveries** — [Visible orders](proposals/orders-in-sight.md),
  [deadlines](proposals/due-time.md), [shop waits](proposals/shop-wait-test.md),
  [closures](proposals/closures-test.md).
- **Simulation gaps** — [Unmodeled conditions](proposals/real-unknowns.md).

[Documentation](../README.md)
