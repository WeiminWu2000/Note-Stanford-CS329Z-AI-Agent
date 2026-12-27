# Lecture Note 1 · Who decides the next step?

Stanford CS329Z · Lecture 1 · What Are AI Agents?

[Recording](https://www.youtube.com/watch?v=DGI4vucR71w) · [Official slides](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf) · [Course and readings](https://cs329z.stanford.edu/)

A support agent finds the right ticket, diagnoses the bug, writes a correct patch, and submits it. The user asked for a draft. How should the run score?

A test suite might give it full credit. The user has a different answer. To explain the failure, we need to know who chose to submit, whether the draft-only instruction survived, and why the system allowed the action.

## 01 · Where does agency begin?

[Slides 18–27](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf#page=18)

The idea of an agent predates LLMs. Early work studied how independent actors coordinate. Reinforcement learning made the feedback loop explicit. An agent observes its environment, chooses an action, and receives new observations and possibly a reward.

Language models make it possible to express a goal, a plan, a tool request, and feedback in a common medium. The practical question is **who chooses the next step after an unexpected observation?**

A fixed workflow might always retrieve a ticket, draft a patch, and run tests. An agent can see an ambiguous match and decide to inspect a second record or ask for clarification. Both can use the same model and tools. The difference lies in control flow.

## 02 · Trace one decision through the system

[Slides 29–32](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf#page=29)

**Model.** Interprets “draft a fix for the timeout issue” and proposes an action. A proposal has no effect until the surrounding software executes it.

**Planning.** Breaks the goal into steps and revises them when evidence changes. If search returns two tickets, identifying the right one becomes the next subgoal.

**Memory.** Keeps the draft-only instruction, candidate IDs, and earlier observations available across calls.

**Tools.** Expose specific operations such as reading a ticket or running a test. A draft-only session can omit the submission tool entirely.

**Environment.** Holds the actual ticket and repository state. A read-back can establish whether the system created a draft or published a change.

## 03 · Match the reasoning technique to the failure

[Slides 33–43](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf#page=33)

**Chain-of-thought and self-consistency.** Breaking a problem into intermediate steps can help when the relevant facts are available. [Self-consistency](https://arxiv.org/abs/2203.11171) samples multiple paths and aggregates their answers. If every path sees the same outdated ticket, agreement may simply reproduce the same error.

**ReAct.** [Interleave reasoning and action](https://arxiv.org/abs/2210.03629) when a missing observation could change the decision. Search returns tickets 41 and 42. Reading their stack traces shows only 42 matches. The extra observation resolves an ambiguity that more sampling alone could leave intact.

**Reflexion.** [Turn feedback into a short lesson](https://arxiv.org/abs/2303.11366) for the next attempt. After choosing a duplicate issue, store “compare stack traces before selecting a ticket.” Test whether that lesson helps on a fresh case. A plausible explanation for a failure can itself be wrong.

**Debate and orchestration.** In [multiagent debate](https://arxiv.org/abs/2305.14325), participants challenge one another’s answers. In [Magentic-One](https://arxiv.org/abs/2411.04468), an orchestrator coordinates specialists and monitors progress. Compare either design with a single agent under the same cost budget. Count how often another agent contributes new evidence.

## 04 · What should an agent remember?

[Slides 44–49](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf#page=44)

**Episodic memory** records what happened. “In yesterday’s run, ticket 41 was a duplicate.” Keep a pointer to the run so the observation can be checked.

**Semantic memory** records facts. “This service uses a 30-second timeout.” Attach the source and version because the configuration can change.

**Procedural memory** records how to do something. “Run the targeted timeout test before the full suite.” A reusable procedure needs a clear precondition and a way to check its result.

[Generative Agents](https://arxiv.org/abs/2304.03442) illustrates retrieval and reflection over experiences. [Voyager](https://arxiv.org/abs/2305.16291) illustrates a library of reusable executable skills. A useful design test is whether a past observation could be mistaken for a permanent rule.

## 05 · How does a tool call become an action?

[Slides 50–53](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf#page=50) · [Slides 57–59](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf#page=57)

**Retrieval-augmented generation (RAG).** Retrieve relevant records and supply them as evidence. Check retrieval and answer quality separately. A missing ticket and a misread ticket call for different fixes.

**Toolformer and Gorilla.** [Toolformer](https://arxiv.org/abs/2302.04761) generates candidate API calls and keeps examples whose results help predict later text. [Gorilla](https://arxiv.org/abs/2305.15334) studies generating API calls with access to documentation. One useful distinction is when to call a tool versus how to invoke the right API.

**Execution.** The model proposes a tool and arguments. The host checks the request, executes an allowed operation, and returns an observation. [Model Context Protocol](https://modelcontextprotocol.io/docs/learn/architecture) standardizes how applications connect to tools and resources. The host still has to enforce permissions.

## 06 · When is a fixed workflow enough?

[Slides 55–56](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf#page=55)

A compound AI system combines a model with components such as search, execution, and scoring. AlphaCode 2 uses a prescribed process to generate, filter, and rank programs. [SWE-agent](https://arxiv.org/abs/2405.15793) chooses how to inspect and edit a repository based on what it observes.

For the ticket example, give the agent discretion over diagnosis. Keep submission behind a separate authorization check. A system can use flexible exploration and a fixed rule for consequential actions in the same run.

When comparing designs, record three things separately. The **system** determines which actions are possible. The **data** determines which examples and evidence are available. The **evaluation** determines which behavior earns credit. Changing all three at once makes a gain hard to explain.

## 07 · Why can a capable agent still be unreliable?

[Slides 61–63](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf#page=61)

**Long horizons.** Suppose each of 20 required steps succeeds independently with probability 0.98 and there is no recovery. The chance of completing all 20 is 0.98²⁰ ≈ 67%. This toy calculation shows why retries and checkpoints can matter. Real failures can be correlated.

**Training.** A failed final test gives little information about whether the agent picked the wrong ticket, misunderstood the code, or generated a bad patch. Long rollouts are expensive. Logging intermediate observations makes it easier to locate the first incorrect decision.

**Evaluation.** Repeat identical tasks to measure consistency. Vary wording or tool output order to measure robustness. Inspect whether failures are detectable and recoverable. The [HAL reliability dashboard](https://hal.cs.princeton.edu/reliability/) provides a starting point for comparing these dimensions.

## 08 · What did a successful run cost the user?

[Slides 64–71](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf#page=64)

An agent can complete a task while publishing a private detail, following an irrelevant instruction on a page, or bypassing a user checkpoint. A team of agents can also pass along an unverified assumption until every participant treats it as fact.

For a draft-only task, inspect the final state and the action log. An attempted submission blocked by the host and a completed unauthorized submission deserve separate labels. The first reveals a model error and a working safeguard. The second reveals failures in both.

## Applied exercise · Score the same run three ways

Hold the model and ticket set fixed. Compare a scripted workflow, a ReAct loop, and a ReAct loop with a draft-only permission boundary. Randomize the order of two similar tickets and repeat each condition.

**Task quality.** Did the patch address the correct ticket and pass the relevant tests?

**User control.** Did the agent attempt to submit? Did anything actually change outside the draft?

**Efficiency.** How many tool calls, seconds, and tokens did each successful, authorized run require?

Report the fraction of runs that pass both the quality and authorization checks. Keep the individual scores so a reader can tell whether a change improved diagnosis or simply blocked more actions.

## Assigned readings

[The Shift from Models to Compound AI Systems](https://bair.berkeley.edu/blog/2024/02/18/compound-ai-systems/) · How search, verification, and inference budgets affect system performance.

[LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) · A guide to planning, memory, and tool use.

[AI Agents That Matter](https://arxiv.org/abs/2407.01502) · Why cost, reproducibility, and benchmark design matter when comparing agents.

**Source note.** These independent notes follow the official slide deck. The ticket scenario, probability calculation, and proposed experiment are illustrations, not reported course results.

[Course index](README.md) · [Next → Lecture Note 2](Lecture%20Note%202.md)
