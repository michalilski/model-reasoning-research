# Efficient Memory for Small-Model Agents on ARC-AGI-3

Nov 19, 2026 · @Michał

## The pitch

Small open models can now play unseen puzzle games, but they spend most of their context on raw game boards and forget what they learned a few hundred steps ago. I want to measure which memory representation gives a small model the most score per token, then build a memory that compresses old experience instead of dropping it. Every published agent picks a memory format, and none has compared them on the same model.

**The ask:** a green light for phase 1, a controlled benchmark of memory representations that is publishable whatever the outcome.

## Why it matters

[ARC-AGI-3](https://arcprize.org/arc-agi/3) drops an agent into a turn-based game it has never seen, with no rules and no stated goal. The score is how few actions the agent needs compared with a first-time human. At launch in March 2026 the best frontier models [scored under 1%](https://arxiv.org/abs/2603.24621); eight months later a single-GPU open model reached [75.6% on the Kaggle public leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard).

Memory is the best-documented reason for that jump. In three independent experiments, changing only how the agent remembers moved the score by 12 to 37 points.

&#91;embedded content: Sources: ARC Prize leaderboard (hidden games); PRO-LONG, arXiv 2607.20064; NVIDIA NOOA, arXiv 2607.20709 (both on the 25 public games). Three separate experiments, not comparable to each other.\]

For a small model the cost is concrete. One 64×64 board written as text takes [about 4,000 tokens](https://arxiv.org/abs/2610.02200), a game runs for hundreds of steps, and the leading small-model harness holds 32k to 64k tokens. The agent sees a handful of boards and loses the rest.

## What exists

Each leading agent solves memory differently, and each stops short of a comparison.

| Method | Memory it has | What it leaves open |
| --- | --- | --- |
| [Duck harness](https://github.com/Tufalabs/duck-harness) (Tufa Labs), the base of most small-model entries | Sliding window of 32k to 64k tokens; the oldest messages are dropped | Early discoveries are lost |
| [Kaggle public-leaderboard leader](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755795) (Yi-Chia Chen) | Summarising compaction, a notes file, one file per solved level | Summaries are unverified; formats not compared |
| [PRO-LONG](https://arxiv.org/abs/2607.20064) | Complete log on disk, a full board per step, searched with code | Frontier models only; never tested against summaries |
| [VISTA](https://arxiv.org/abs/2610.02200) | Every frame kept as an image | Needs a strong multimodal model |
| Executable world models ([Rodionov](https://arxiv.org/abs/2607.15439), [Tycho](https://arxiv.org/abs/2607.28287)) | Game rules as Python code, checked by replaying the log | 1.8 to 3.3 times the tokens; frontier models only |
| [NVIDIA NOOA](https://arxiv.org/abs/2607.20709) | Structured memory plus a state encoder the agent writes itself | Tested on GPT-5.5 and above |
| [Tracing the Thoughts](https://arxiv.org/abs/2610.11450) | Measures what survives a level change: 74% of the agent's scripts are abandoned | A diagnosis without a fix |
| [Franzen](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md), Kaggle Milestone 2 winner | Reports that summaries did not help a small model | A negative result nobody has explained |

## The gap and what I want to test

Three things are missing. Nobody has compared memory formats on one model and one harness. Every memory study so far used frontier models, where context is cheap. And no one has shown that knowledge carries from one game to the next.

1. **RQ1, representation.** Which board format gives a small model the most score per token: full grid, frame-to-frame diff, object list, image, or a state encoding the agent writes itself?
2. **RQ2, compression.** At an equal token budget, does a memory that compresses old steps beat one that drops them?
3. **RQ3, transfer.** Do compressed game mechanics help on the next, unseen game?

&#91;embedded content: Proposed memory design · three tiers in context, one lossless log outside it\]

The design borrows the idea of a residual connection: the compressed path carries the summary, and the pointer keeps the original reachable. My working hypothesis is that the best format depends on model strength, because only a strong enough model can write its own state encoder.

## Plan and risks

Three phases, each useful on its own. Timeline and compute budget are open and to be agreed.

| Phase | What I do | What comes out |
| --- | --- | --- |
| 1. Benchmark | One small open model, one harness, a swappable memory module; compare five board formats at equal context budget | The first head-to-head table: score and tokens per frame for each format |
| 2. Build | Multi-resolution memory on the winning format, tested against a sliding window | A memory module that drops into the open Duck harness |
| 3. Transfer | Carry compressed mechanics from one game to the next; count the rules that survive unchanged | Evidence for or against cross-game memory |

**Needs:** one GPU that can serve an open model of about 27B parameters. The games run offline and free; the harness and models are open source.

**Risks and how I handle them**

- **Noise.** PRO-LONG reports about 3.5 points of spread between runs, so small effects need repeated, paired runs. This is the main compute cost.
- **Contaminated test set.** The 25 public games are on the internet. I add unseen games from an [open generator](https://github.com/Skyfall-Research/arc-agi-3-games).
- **Transfer may not work.** Games are designed to be novel. Phase 3 is an extension; phases 1 and 2 stand without it.
- **Compression loses the detail that matters later.** Every compressed item keeps a pointer to the raw log.
