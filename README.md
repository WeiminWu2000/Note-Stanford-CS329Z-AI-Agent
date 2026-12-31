# Engineering AI Agents · Stanford CS329Z

English study notes by [Weimin Wu](https://github.com/WeiminWu2000) for [Stanford CS329Z, Fall 2026](https://cs329z.stanford.edu/).

An agent finds the right ticket, writes a correct patch, and submits it. You asked for a draft. Where did the system fail?

**[Lecture Note 1 · Who decides the next step?](Lecture%20Note%201.md)**  
Trace the decision through planning, memory, tools, and permissions. Compare ReAct, Reflexion, and multi-agent coordination. Score task success and user control separately.

**[Lecture Note 2 · How agents use context, choose actions, and manage latency](Lecture%20Note%202.md)**  
Follow an instruction from attention through decoding to a tool call. Diagnose slow responses, compare inference budgets, and test what survives context compaction.

**[Lecture Note 3 · What should a RAG system retrieve?](Lecture%20Note%203.md)**  
Compare chunking, hybrid retrieval, reranking, and agentic search. In **Weimin’s Notes**, I use a JEPA example to explore whether an agent should embed past questions, answers, or both.

**[Lecture Note 9 · What should an agent change after a failure?](Lecture%20Note%209.md)**  
Follow one research question through MIPRO, GEPA, GRPO, and the Darwin Gödel Machine. In **Weimin’s Notes**, I ask how an AI scientist could learn which three of twelve experiments to run.

## Reading paths

| If you are trying to… | Start here |
| --- | --- |
| Choose between a workflow and an agent | Lecture Note 1 · §§1, 6 |
| Decide whether another agent would help | Lecture Note 1 · §3 |
| Test reliability and permissions | Lecture Note 1 · §§7–8 |
| Reduce inference latency | Lecture Note 2 · §5 |
| Improve tool calls in long conversations | Lecture Note 2 · §§7–8 |
| Design a retrieval pipeline | Lecture Note 3 · §§1–6 |
| Build a memory of past solutions | Lecture Note 3 · §§7–10 |
| Decide whether to change prompts, weights, or code | Lecture Note 9 · §§1–7 |
| Test whether a scientist agent learns from past experiments | Lecture Note 9 · §§8–10 |

Each note links to the lecture, slide sections, and papers. The exercises are my own study examples. These notes are independent of Stanford and the course staff.
