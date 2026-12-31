# Lecture Note 9 · What should an agent change after a failure?

Stanford CS329Z · Optimizing AI Agents · Fall 2026

[Recording](https://www.youtube.com/watch?v=e_m99aR7_3Q) · [Official slides](https://web.stanford.edu/class/cs329z/slides/lecture09.pdf) · [Course readings](https://cs329z.stanford.edu/)

A research assistant gets the right answer about JEPA, but its search retrieved the wrong paper. Should the next version imitate that run?

That question connects three decisions in agent optimization. What counts as success? Which part of the system deserves credit? What should change before the next attempt?

## Part I · Lecture notes

### 01 · Decide what success means

[00:00](https://www.youtube.com/watch?v=e_m99aR7_3Q&t=0s) · [Slides 1–11](https://web.stanford.edu/class/cs329z/slides/lecture09.pdf#page=1)

Optimization needs examples, an executable program, and a way to evaluate its behavior. In a research assistant, a correct answer and a well-supported answer can receive different scores. If the grader checks only the final sentence, an optimizer can improve its score while retrieval gets worse.

**Running example.** A user asks, “How is the target encoder updated in I-JEPA?” The answer is an exponential moving average of the context encoder’s parameters. Require a supporting passage from the [I-JEPA paper](https://arxiv.org/abs/2301.08243). Log the query, retrieved passages, selected evidence, answer, and cost. Now a failure has a location.

### 02 · Bootstrap demonstrations from a successful run

[10:21](https://www.youtube.com/watch?v=e_m99aR7_3Q&t=621s) · [Slides 12–22](https://web.stanford.edu/class/cs329z/slides/lecture09.pdf#page=12)

In [DSPy](https://arxiv.org/abs/2310.03714), a demonstration is an example input and output included in a module’s prompt. Run the program on training questions and keep traces that pass the metric. Each successful trace can supply examples for several modules even when only the final answer was labeled.

**Query writer.** The user’s question becomes the search query “I-JEPA target encoder exponential moving average.”

**Evidence selector.** From a list of retrieved passages, select the one describing the target update. Store the candidate passages together with the selection so the example remains interpretable.

**Answer writer.** Given the question and selected passage, explain the update and cite the source.

**What does N × K mean?** Four candidate sets with three examples each give 12 example slots per module. Sets can overlap, so there may be fewer than 12 distinct examples. The optimizer can compare different choices and orderings. [STaR](https://arxiv.org/abs/2203.14465) also reuses successful reasoning, but trains on rationales. Here, the examples stay in the prompt.

**Credit assignment.** A reader might recall the answer from its weights despite irrelevant evidence. Saving the entire trace would then reward poor retrieval. A useful safeguard is to check support before accepting the trace and inspect a sample of each module’s examples.

### 03 · MIPRO searches over complete programs

[21:50](https://www.youtube.com/watch?v=e_m99aR7_3Q&t=1310s) · [Slides 23–69 · Context optimization](https://web.stanford.edu/class/cs329z/slides/lecture09.pdf#page=23)

[MIPRO](https://arxiv.org/abs/2406.11695) separates proposing instructions from deciding which combinations work. [MIPROv2](https://dspy.ai/current/api/optimizers/MIPROv2/) implements this approach in DSPy.

**First, collect examples.** Build several candidate demonstration sets per module from accepted traces.

**Then, propose instructions.** A proposal model uses the program, examples, and dataset description to write alternatives. For the query writer, one instruction might preserve the exact model name. Another might expand the question with synonyms for the mechanism.

**Finally, search jointly.** Each of three modules chooses one of three instructions and one of three demonstration sets. That gives (3 × 3)³ = 729 possible programs. An instruction that broadens retrieval may help a strong evidence selector and overwhelm a weaker one. Optimizing modules in isolation can miss that interaction.

**How TPE chooses the next trial.** A trial is a complete configuration plus its score. The Tree-structured Parzen Estimator models which configurations occur among high-scoring trials and which occur among the rest. It favors candidates that look more typical of the first group. A high frequency in successful trials is a search clue, not proof that a particular instruction caused the gain.

**Why minibatches?** Score many combinations cheaply on small samples, periodically evaluate promising ones on the full development set, and return the best fully evaluated configuration. Keep the final test set outside this process.

### 04 · GEPA can write a new instruction after seeing a failure

[Context optimization chapter](https://www.youtube.com/watch?v=e_m99aR7_3Q&t=1310s) · [GEPA, Algorithms 1–2](https://arxiv.org/pdf/2507.19457#page=6)

[OPRO](https://arxiv.org/abs/2309.03409) gives an LLM prior solutions and scores to propose a new candidate. [TextGrad](https://arxiv.org/abs/2406.07496) sends textual criticism back through a system’s components. [GEPA](https://arxiv.org/abs/2507.19457) uses execution traces and feedback to revise instructions while keeping candidates with different strengths.

**Reflective mutation.** Suppose the search repeatedly returns papers about other JEPA variants. The optimizer could propose “Keep the exact architecture name in every query and verify that the selected passage refers to that variant.” An improvement on a small batch earns a broader evaluation.

**Why keep a lower-scoring parent?** In the slide’s three-example illustration, P₁ solves only example 2, P₂ solves examples 2 and 3, and P₃ solves only example 1. P₂ dominates P₁. P₃ is the only candidate that solves example 1, so it remains eligible despite scoring just one out of three.

After pruning, P₂ leads on two examples and P₃ on one. Their mutation sampling probabilities are 2/3 and 1/3. This rule preserves useful alternatives during search. The final choice uses aggregate performance.

**System-aware merge.** If two branches changed different modules, a child can inherit the query writer from one and the evidence selector from the other. Evaluate the combined program because the inherited modules may interact poorly.

### 05 · When should the model weights change?

[51:28](https://www.youtube.com/watch?v=e_m99aR7_3Q&t=3088s) · [Slides 70–104](https://web.stanford.edu/class/cs329z/slides/lecture09.pdf#page=70)

Ask who generated the trajectory and who supplies the learning signal.

**Supervised fine-tuning (SFT).** Train the student to predict the next token in curated trajectories. This works with offline examples. The student may still struggle to recover from mistakes absent from those examples.

**Reinforcement learning.** The policy samples actions and receives rewards. [PPO](https://arxiv.org/abs/1707.06347) commonly uses a learned value function to estimate advantages. [GRPO](https://arxiv.org/abs/2402.03300) compares several responses to the same prompt, removing the need for a separate learned critic in this formulation.

**On-policy distillation.** The student generates the prefixes, including its own mistakes. A teacher supplies token-level guidance at those prefixes. This lets the student learn what the teacher would do in states the student actually visits.

#### Reading the GRPO equation

**q ∼ P(Q).** Sample a question from the training distribution. The data sampler determines how often each question appears. Sampling uniformly is one choice.

**o₁, …, o_G ∼ π_old(· | q).** Hold the question fixed and sample G responses from the rollout policy. A batch of 32 questions with G = 8 contains 256 responses in 32 comparison groups.

**Group advantage.** Suppose four responses score 1, 0, 1, 0. The mean is 0.5. Using population standard deviation 0.5, the normalized advantages are +1, −1, +1, −1. If every response receives the same reward, the group supplies no relative preference under this normalization.

**Token probability ratio.** For the same prefix and sampled token, divide its current probability by its rollout probability. A change from 0.20 to 0.30 gives a ratio of 1.5. With positive advantage and ε = 0.2, the clipped objective stops rewarding increases past 1.2 for that token. Clipping does not force the probability ratio to stay inside the interval.

**Old policy versus reference.** The rollout policy generated the data. The reference policy anchors the KL penalty. The first tells us how the probability changed since sampling. The second limits drift from a chosen baseline.

### 06 · What if the missing capability requires code?

[1:15:45](https://www.youtube.com/watch?v=e_m99aR7_3Q&t=4545s) · [Slides 105–116](https://web.stanford.edu/class/cs329z/slides/lecture09.pdf#page=105)

The [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954) uses two different code changes. A parent edits its own repository to create a child, for example by adding a test-and-repair loop. The child then edits external repositories to solve benchmark problems. The first change defines the new agent. The second measures its ability.

**Why keep a weaker child?** A working version can enter the archive even if it scores below its parent. It may introduce a tool that becomes useful after a later edit. The original implementation uses a separate model to help diagnose failures and keeps the archive and parent-selection procedure fixed.

**Parent sampling.** For eligible agents below perfect accuracy, the paper uses a weight proportional to sigmoid(10 × (accuracy − 0.5)) / (1 + number of functional children). Normalize these weights over the eligible archive. A parent at 80% with nine children gets weight 0.095. A parent at 60% with no children gets 0.731. The second is about 7.7 times as likely to be sampled. The child count measures prior exploration, not the quality of a future edit.

[Autoresearch](https://github.com/karpathy/autoresearch) illustrates a related loop in which an agent edits training code and checks the result under a fixed experiment budget. In either setting, protect the evaluation code and keep an independent record of failures.

### 07 · Which intervention would I try first?

[1:18:56](https://www.youtube.com/watch?v=e_m99aR7_3Q&t=4736s) · [Slides 117–125](https://web.stanford.edu/class/cs329z/slides/lecture09.pdf#page=117)

If the JEPA assistant forgets the model name, try a demonstration or a clearer instruction. If it cannot inspect a source passage, give it a tool and verify the call. If the same failure persists across many examples and the model is trainable, compare weight updates against the best prompt baseline. Track accuracy, evidence support, latency, and cost on the same cases.

## Part II · Weimin’s Notes

### 08 · Can an AI scientist learn which experiments to run?

In a cfDNA feature search, imagine an agent proposing 12 candidate features with enough budget to validate three. The scientific question I want to ask is whether the agent can use past experiments to make better choices on a fresh set of proposals.

**A failure worth remembering.** A feature ranks highly in internal cross-validation and then performs poorly in another cohort. Sequencing depth is one possible explanation. Before encoding that explanation as a permanent rule, I would test it against alternatives such as sampling variation and changes in case mix.

**A demonstration for the selector needs the choice set.** I would store all 12 candidate descriptions, the information available before selection, the three choices, and their observed outcomes. Storing only a successful feature hides the alternatives. An untested feature has an unknown outcome and must never be labeled a failure.

### 09 · Two ways to learn from that failure

**Inner loop · Update the predictor.** Keep the acquisition rule fixed. Estimate likely cross-cohort utility using training-only summaries and permitted historical feedback. Select three experiments, observe their outcomes, and update the predictor. MIPRO motivates the idea of learning from trial scores. Here the object being selected is a scientific experiment.

**Outer loop · Revise the selection rule.** A reflective agent reviews recurring errors and proposes an executable change. For example, it could penalize features that are unstable across training subsets or reserve one slot for uncertain candidates. Log the code diff, rationale, cost, and a condition under which the change should be reversed.

**A test for recursion.** Does a revised selector collect experience that makes the next selector better? Give one frozen learner equally sized histories collected by random, greedy, and self-modifying policies. Evaluate it on the same unseen candidate sets. This separates the value of the collected experience from the quality of the code that collected it.

### 10 · How I would evaluate the claim

**Replay with hidden outcomes.** Precompute outcomes for a development bank where feasible. Each policy sees identical proposals, but the environment reveals only the outcomes it purchased. Keep the remaining outcomes available only to the evaluator. Use new proposal families for the final comparison.

**Separate memory from code.** Compare four conditions by crossing a fixed or editable selector with a fixed or growing history. Include a one-shot generated selector and a human-written surrogate. If a fixed algorithm with growing memory performs equally well, the evidence supports learning from experience but leaves the value of self-modification unresolved.

**Count the screening cost.** A selector that computes expensive features for all 12 proposals before choosing three may save validation queries while spending more total compute. Report both budgets, including failed runs. Measure standalone quality and incremental value over a frozen baseline separately.

**Keep the evaluation boundary fixed.** No patient-level target-cohort scores enter the selector. Freeze the scoring code, split rules, proposal bank, and budget outside the editable agent. Distinguish uncertainty over new proposals from uncertainty over patients. A new batch of proposals cannot substitute for an independent cohort.

The result I would find most convincing is a selector that learns from a failed experiment, changes how it spends the next three slots, and transfers that improvement to a feature family it has never seen.

## Assigned readings

[MIPRO · Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs](https://arxiv.org/abs/2406.11695) · Figure 4 and Appendix F.1 explain candidate construction and the search loop.

[GEPA · Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457) · Compare the mutation procedure with the parent-selection rule in Algorithms 1 and 2.

[DeepSeekMath · Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) · Read the GRPO objective alongside the four-response example in §5.

**Source note.** The [course schedule](https://cs329z.stanford.edu/) and linked papers provide the technical references. Approximate chapter times and PDF page ranges follow this [chapter guide](https://quidproquo.cc/posts/ai/2026-09-10-stanford-cs329z-lecture-09-optimization-en/). The JEPA walkthrough and numerical examples illustrate the methods. Part II describes proposed experiments.

[Course index](README.md) · [Related reading · Lecture Note 3](Lecture%20Note%203.md)
