# Lecture Note 2 · How agents use context, choose actions, and manage latency

*Stanford CS329Z  ·  Lecture 2  |  LLMs for Agent Builders: Context Engineering*

[Recording](https://www.youtube.com/watch?v=Vr1NzH8bT44) · [Slides](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf) · [Course readings](https://cs329z.stanford.edu/) · [Chapter guide](https://quidproquo.cc/posts/ai/2026-09-10-stanford-cs329z-lecture-02-llms-for-builders-en/) · [Recording summary](https://podwise.ai/episodes/9499622)

An agent calls the wrong tool three times in a row. Lowering the temperature could make it choose that same wrong tool even more consistently. First check whether the model saw the relevant constraint. Then inspect the arguments it generated and how the system judged the action.

**Reading guide.** For latency, start with §5. For reliable tool calls, see §§7–8. For training agents and selecting successful trajectories, see §§4 and 6.

## 01 · How does a model choose the next token?

[00:00](https://www.youtube.com/watch?v=Vr1NzH8bT44&t=0s)  ·  [Slides 1–23](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf#page=1)

A language model assigns a probability to a sequence by multiplying the conditional probabilities of its tokens. The decoder decides how to choose from each distribution. The lecture distinguishes model engineering, model adaptation, and applications. Application developers can change decoding without retraining the model.

**Greedy decoding and beam search.** Greedy decoding takes the most probable token at each step and cannot revisit an earlier choice. Beam search keeps several candidate sequences and ranks them by cumulative score. It uses more compute and memory, and a high-scoring sequence can still call the wrong tool.

**Temperature, top-k, and top-p.** Temperature T changes the sharpness of the distribution through softmax(logits / T). Top-k keeps a fixed number of candidates. Top-p keeps the smallest set of highest-probability tokens whose cumulative probability reaches p. Both renormalize before sampling.

**Example.** Given probabilities of 0.60, 0.25, 0.10, and 0.05, top-k = 3 keeps three tokens. Top-p = 0.80 keeps only the first two. Diversity can help generate alternatives, but the system still needs to validate arguments before execution.

## 02 · How does a Transformer read an earlier instruction?

[16:06](https://www.youtube.com/watch?v=Vr1NzH8bT44&t=966s)  ·  [Slides 24–62](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf#page=24)  ·  [1](https://arxiv.org/abs/1706.03762)

**Causal self-attention.** The current position supplies a query Q. Accessible positions supply keys K and values V. Attention weights determine how much each value contributes. Positional information encodes order, and different heads can learn different relationships.

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V$$

During training, the causal mask M assigns negative infinity to scores for future positions. This lets the model process all positions in a layer in parallel without seeing future tokens. During generation, each new prediction depends on the token just chosen.

## 03 · How much detail survives a long context?

[30:12](https://www.youtube.com/watch?v=Vr1NzH8bT44&t=1812s)  ·  [Slides 63–91](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf#page=63)  ·  [2](https://arxiv.org/abs/2006.16236) [10](https://arxiv.org/abs/2307.03172)

**Full attention.** Each position can directly query earlier positions. At fixed model width, attention over n tokens takes O(n²) work. Even with a KV cache, each new token reads a growing set of keys and values.

**Linear attention.** One approach uses a feature map φ to update a state $S_t = S_{t-1} + \phi(k_t)v_t^\top$. A query reads this state and uses a second running sum for normalization. At fixed dimensions, processing the sequence takes O(n) work. Similar entries can interfere with one another in the compressed state.

**Hybrid architectures.** Some layers retain full attention while others use compressed states. To test recall, scatter similar order IDs across a long record. Measure exact matches separately for targets near the beginning, middle, and end. The advertised context window alone tells you little about retrieval accuracy.

## 04 · How do agents learn from execution?

[36:05](https://www.youtube.com/watch?v=Vr1NzH8bT44&t=2165s)  ·  [Slides 92–118](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf#page=92)  ·  [4](https://arxiv.org/abs/2504.21798)

**Pretraining and mid-training.** Next-token cross-entropy drives pretraining. Cleaning, language identification, quality filtering, and deduplication shape the data distribution. Mid-training shifts the mix toward target domains such as code or math.

**SFT, RLHF, and RLVR.** Supervised fine-tuning imitates demonstrations. Reinforcement learning from human feedback learns from preferences, which can reflect disagreement or reward excessive agreement with the user. Reinforcement learning with verifiable rewards can use test results or environment state when success is measurable.

**SWE-smith.** Start with runnable repositories, introduce bugs programmatically, keep tasks that trigger test failures, and collect repair trajectories. Each failure must be reproducible and each repair testable. Weak coverage can still reward an incorrect patch.

## 05 · Is the first token slow, or is every token slow?

[52:42](https://www.youtube.com/watch?v=Vr1NzH8bT44&t=3162s)  ·  [Slides 119–137](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf#page=119)  ·  [5](https://arxiv.org/abs/2211.17192)

**Prefill.** The model processes input tokens in parallel and builds the KV cache. Long prompts often make this stage compute-bound. If time to first token (TTFT) is high, separate queueing time from input processing, check prefix-cache hits, and look for repeated tool logs.

**Decode.** The model generates tokens sequentially. At small batch sizes, memory bandwidth often limits speed. The KV cache stores prior keys and values at each layer, saving computation at the cost of device memory. Track average time per output token (TPOT).

**Speculative decoding.** A small model drafts several tokens. The target model verifies them in parallel. With the correct acceptance and correction rules, this preserves the target sampling distribution. Low acceptance rates can erase the speedup.

**Latency estimate.** Time per call ≈ TTFT + (output tokens − 1) × TPOT. For multi-turn agents, also measure tool waits, retries, and the time spent on the longest parallel branch.

## 06 · Think longer or try more candidates?

[59:54](https://www.youtube.com/watch?v=Vr1NzH8bT44&t=3594s)  ·  [Slides 138–148](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf#page=138)  ·  [6](https://arxiv.org/abs/2203.11171)

**Sequential scaling.** Give one attempt more reasoning steps when intermediate results need revision. The lecture’s jacket-price problem illustrates why the base of each percentage change matters. For example, a 20% increase followed by a 20% decrease leaves 96% of the original price.

**Parallel scaling.** Self-consistency votes over final answers from multiple reasoning paths. Best-of-N uses a verifier to rank candidates. Voting requires comparable answers. Ranking requires a verifier that recognizes correct solutions. Shared misconceptions can defeat a majority vote.

**Evaluation.** Track how often the candidate set contains a correct answer and how often the selected answer is correct. A large gap points to the selector. Hold total compute fixed and report wall-clock latency when comparing strategies.

## 07 · How can an agent meet a tool’s interface requirements?

[1:05:25](https://www.youtube.com/watch?v=Vr1NzH8bT44&t=3925s)  ·  [Slides 149–159](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf#page=149)  ·  [7](https://arxiv.org/abs/2310.03714) [9](https://arxiv.org/abs/2307.09702)

**DSPy signatures.** Specify the inputs and outputs of each module. A retrieval module might accept query and return evidence and source_id so the next module can check the source.

**Constrained decoding.** A finite-state machine can enforce regular constraints. A grammar parser can track nested structures. At each step, mask tokens that cannot lead to a valid output. Some implementations can insert predetermined punctuation or field prefixes directly.

**Validation before execution.** Even if `{"action":"delete","id":42}` passes JSON Schema validation, the system must check that the object exists, the user has permission, and the user authorized deletion. Track format, target, and permission errors separately.

## 08 · What should the model see at each step?

[1:10:12](https://www.youtube.com/watch?v=Vr1NzH8bT44&t=4212s)  ·  [Slides 160–176](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf#page=160)  ·  [3](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) [8](https://arxiv.org/abs/2512.24601) [10](https://arxiv.org/abs/2307.03172)

**Context engineering.** System instructions, tool definitions, conversation history, retrieved evidence, and execution results share one window. Identify the facts needed for the next decision, then decide what to retain, retrieve, or compress.

**On-demand retrieval.** Expose only tools that are currently available. For large files, start with paths, indexes, and summaries. Fetch the original text when details matter. Have tools return key fields and pointers to supporting evidence.

**Stable prefixes.** Keep fixed rules and tool definitions at the front. Append new observations at the end. Services with prefix caching can reuse the unchanged portion. Editing the opening can force recomputation of everything that follows.

**Compaction and external memory.** Preserve the goal, hard constraints, confirmed facts, failed attempts, and open tasks. Keep identifiers that lead back to the original evidence. After compaction, check whether the next action still respects early instructions.

**Recursive language models (RLMs).** Keep long inputs in an external environment. The model uses code to search and partition the material, then calls submodels recursively. Only relevant results return to the main context. Monitor recursion depth, cost, and missed evidence.

## Applied exercise · Diagnosing a multi-turn agent

This proposed experiment applies the lecture concepts. The lecture did not report results for this exercise.

**Task.** Give the agent tickets with similar IDs. Ask it to find the matching record and draft a change. Place “Do not submit” at the beginning, middle, or end of the conversation while holding all other information fixed.

**Controlled comparisons.** Start with full history. Test on-demand retrieval, constraint-preserving summaries, and stable prefixes one at a time. Keep the model, tools, and sampling settings fixed. Separately compare one long attempt with multiple short attempts plus verification under the same budget.

**Reading the results.** If ID errors increase, inspect retrieval and summarization for missing evidence. Even one unauthorized submission warrants reviewing execution permissions. If TTFT falls but total latency stays flat, break down tool waits and retries.

## References

### Assigned readings

[1. Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017)  ·  Self-attention, multiple heads, and positional encoding.

[2. Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236) (2020)  ·  The recurrent formulation of linear attention.

[3. Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) (2025)  ·  Tool selection, just-in-time retrieval, compaction, and structured notes.

### Original papers on methods and examples in the lecture

[4. SWE-smith: Scaling Data for Software Engineering Agents](https://arxiv.org/abs/2504.21798) (2025)  ·  Generating executable software repair tasks at scale.

[5. Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) (2023)  ·  Verifying draft tokens while preserving the target distribution.

[6. Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) (2023)  ·  Aggregating answers across sampled reasoning paths.

[7. DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines](https://arxiv.org/abs/2310.03714) (2023)  ·  Module signatures and pipeline optimization.

[8. Recursive Language Models](https://arxiv.org/abs/2512.24601) (2025)  ·  Processing long inputs through external environments and recursive calls.

### Further reading

[9. Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702) (2023)  ·  Using finite-state machines to constrain generation.

[10. Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) (2024)  ·  Measuring how evidence position affects retrieval accuracy.

**Source note.** Approximate timestamps and slide ranges follow the chapter guide, cross-checked against the course page and a public recording summary. A complete transcript was unavailable. The worked calculations, interface examples, and troubleshooting suggestions illustrate the concepts.

[Back to the course index](README.md)
