# Cross-LLM Review Methodology

A methodology for using multiple LLMs as reviewers to improve technical proposals and unstick complex debug sessions.

## Why this exists

Reviewing a technical RFC or debugging a hard, multi-layer integration bug is hard. Single-reviewer feedback has known biases: a reviewer who hasn't seen your subsystem before will over-index on the surface; a reviewer who's deeply familiar will under-mention things "everyone knows." Multiple human reviewers from different angles is the textbook fix, but it's slow and expensive.

LLMs are cheap, fast, and have meaningfully different priors depending on which family they come from. Treating them as a panel of reviewers — with structured agreement-counting across reviewers — produces useful signal that a single LLM consult does not. A second round of LLM review when a project gets stuck on an unexpected bug can be more valuable than the initial pre-launch review.

This repo documents the methodology, with worked examples from the Universal Translator RFC pilot for vLLM.

## The methodology in summary

### Round 1: Initial proposal review

1. **Send the same artifact (RFC, design doc, etc.) to ≥2 reviewers from different model families** — e.g., Anthropic, Google, xAI, OpenAI, locally-served. Different families have different priors and produce different review angles.
2. **Receive reviews independently.** Don't show one reviewer the other's review. You want independent priors.
3. **Categorize feedback by reviewer-agreement count:**
   - **3-way agreement (where you have 3 reviewers): treat as must-fix.** If reviewers from genuinely different priors converge on the same point, that point is high-confidence.
   - **2-way agreement: strong signal.** Worth addressing.
   - **1-way only: judgment call.** May be valuable, may be the reviewer's quirk. Apply your own filter.
4. **Don't just count — read why each reviewer raised the point.** Different reasons converging on the same fix is *stronger* evidence than the same reason. Sometimes one reviewer hits the right answer for the wrong reason.

### Round 2: Mid-project debug review (the high-leverage pattern)

When a project hits a stuck bug — multiple obvious hypotheses already disproved, fresh ideas drying up — write a self-contained debug report and run it through cross-LLM review.

The report needs to be exhaustive enough that the reviewer can reason without code execution:

1. **Problem statement** — what works, what fails, the bug pattern
2. **Architecture context** — what the reviewer needs to understand the system
3. **Hypotheses already tested with evidence** — explicitly say what's been ruled out
4. **All relevant code** — pasted in, not just referenced
5. **Specific questions** — what would discriminate between remaining hypotheses

Done well, round 2 reviewers can identify *the discriminating experiment* — the one test that pins the bug. In our worked example below, this resolved a multi-hour stuck bug on the first try.

### Combining rounds

The output of running both rounds on the same project is:
- A proposal whose v2 is shaped by 3-way reviewer-converged must-fixes
- A debugging session that isn't bottlenecked on solo grinding
- An empirical artifact (the pilot or implementation) that backs up the claims with measured data
- A documented review history that future reviewers can read alongside the v2 proposal

This combined methodology produces measurably better artifacts than either round in isolation.

## Worked example: Universal Translator RFC for vLLM (2026-04 → 2026-05)

The first end-to-end application of this methodology was the Universal Translator RFC — a proposal to add a TP-topology-flexibility framework to vLLM. Full materials at https://github.com/MidasMining/universal-translator (or wherever the umbrella repo lives).

### Round 1 (RFC v1 review, 2026-04-29)

Reviewers: Gemini (Google), Grok (xAI), Nemotron (NVIDIA, locally served on the user's hardware — interesting variant since Nemotron is itself a vLLM-served model in the user's production setup).

3-way must-fix items:

- Lift `register_constraints()` to a first-class peer of the `@translate` decorator (post-hoc registration is the path for HF-imported models)
- Add `HardwareContext` to `estimate_cost` (interconnect, batch size — cost is hardware-dependent)
- Narrow Phase 1 scope to one validated constraint instead of five

2-way agreement:

- Subgroup-cache factory keyed on `(tp_group, ranks_tuple)` — current code calls `dist.new_group` per layer instance, hits NCCL backend group limits (Gemini + Grok)
- Composability needs a defined algebra, not just an "open question" (Grok + Nemotron)

Single-reviewer items worth keeping:

- Gemini: kernel fusion loss in pure-Python wrapping; OOM-budget pre-check; `force_fp32_reduce` flag; startup telemetry line
- Grok: subgroup contiguous-rank assumption; `tp_size % group_size != 0` not handled; quantization × translator interaction
- Nemotron: CUDA graph + paged attn + spec-decode interactions; heterogeneous topology design tension; observability hooks

The Nemotron review's tone was harsher than the others (largely a function of the prompt framing — "stress-test the proposal"), but two genuine new concerns surfaced from it that wouldn't have come from softer reviews. Lesson: vary the reviewer prompts as well as the reviewer models.

### Round 2 (mid-pilot debug review, 2026-05-01)

By round 2, the pilot had:
- Successfully patched the framework's first constraint (`ConstraintGroupedNorm`) and validated it end-to-end
- Discovered three separable bonus contributions during pilot (kernel SMEM fix, FlashInfer-MLA adapter, FlashInfer upstream bug)
- Got stuck on the FlashInfer-MLA adapter producing gibberish for specific prompts despite three obvious hypotheses already disproved (multi-page boundary, wrapper state leakage, prefill cache write incompatibility)

A 12-section debug report was written and sent to Grok and Gemini.

Round 2 result:

- **Gemini named the specific kernel-side hypothesis** ("the fa2 MLA kernel on Ampere is failing to correctly calculate offsets when `kv_indices` contain non-contiguous values") and proposed *the discriminating experiment*: the Compaction Test (gather active pages into a contiguous tensor, remap kv_indices to `[0..N-1]`, see if gibberish disappears).
- **Grok independently narrowed the fault domain** to scheduler-page-allocation interactions, with related but different instrumentation suggestions.
- **The Compaction Test was run.** The kernel produced all zeros for scattered indices and correct output for contiguous indices on the same logical data. The bug was localized in one focused experiment.

What this demonstrates:

- Round 2 is high-leverage. A 30-minute stuck debug session that had already burned multiple GPU windows was unstuck in one experiment.
- Different model families produce different angles even on the same exhaustive report. Both reviewers' framings were useful; the combination was decisive.
- The exhaustive-debug-report effort is itself the contribution. If the report is good enough that reviewers can reason without code execution, you've done a lot of the localization work yourself.

### Outcomes

Round 1 reshaped the RFC v2 design (3-way must-fixes are now in v2's API). Round 2 unstuck the pilot debug, which produced a minimal upstream bug repro (filed at flashinfer-ai/flashinfer) and a working workaround. Combined effect: the RFC v2 is grounded in measured pilot data, the framework has a working artifact, three separable upstream contributions fell out, and the methodology itself became a documentable contribution.

## When this methodology is and isn't useful

**Useful:**
- Technical proposals at the RFC stage (architecture decisions, API surfaces, framework designs)
- Stuck debug sessions where the fault domain is unclear and obvious hypotheses are exhausted
- Cross-discipline work where you need expertise you don't have (the LLMs partially compensate)

**Less useful:**
- Single-step decisions where the right answer is obvious to one reviewer (don't burden them with structure for trivial calls)
- Pure code review where the diff is straightforward (humans are still better here)
- Anything time-critical where the round-trip cost of "write report → wait for reviews → digest" exceeds the cost of just trying experiments

## Practical tips

1. **Different model families, not different prompts to the same model.** The point is independent priors. Three reviews from Claude won't give you three independent priors.
2. **Send the same artifact to all reviewers.** Don't tweak the framing per reviewer; you want apples-to-apples comparison of their feedback.
3. **Read carefully where they disagree.** Disagreement is sometimes more informative than agreement — it surfaces tradeoffs.
4. **In round 2, name your already-disproved hypotheses explicitly.** Otherwise reviewers will rediscover them and waste their bandwidth.
5. **Treat single-reviewer suggestions as judgment calls, not gospel.** The reviewer might be right but it's lower-confidence than convergent feedback.
6. **Document the review process itself.** Which reviewer said what, when, and how it shaped the work. Future reviewers can read this alongside the artifact and not waste time re-debating settled points.

## License

CC0 (public domain). Use this methodology freely, cite if useful. The worked example artifacts (RFC, pilot patches, etc.) live in their own repos.

## Contributing

If you've used this methodology on your own project and have refinements or additional worked examples, PRs welcome. The methodology benefits from cumulative experience across projects.
