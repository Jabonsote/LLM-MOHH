# LLaMEA create/refine strategies

Each proposal uses a deterministic 50/50 `create` or `refine` choice derived
from the experiment seed and iteration. The strategy seed is part of the search
checkpoint, so resuming with a different seed is rejected.

- `create` prompts include the operator contract but no incumbent source.
- `refine` prompts include the current incumbent source.
- Both proposals are compared with the same incumbent through the existing
  cohort evaluator and acceptance rule.
- Checkpoints and `llamea-result.json` record the strategy, prompt-source
  identity, compared-incumbent identity, and fingerprints.

The historical implementation did not seed its strategy selector. The new
schedule is reproducible, but does not claim to reproduce its exact historical
sequence.
