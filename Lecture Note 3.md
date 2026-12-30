# Lecture Note 3 · What should a RAG system retrieve?

Stanford CS329Z · Retrieval-Augmented Generation · Fall 2026

[Recording](https://www.youtube.com/watch?v=psLc-46GqY0) · [Official slides](https://web.stanford.edu/class/cs329z/slides/lecture03.pdf) · [Course readings](https://cs329z.stanford.edu/)

A user asks, “Why doesn’t JEPA learn trivial representations?” Your archive contains a question about representation collapse and an answer about a target encoder. Which one should you embed?

The lecture explains how evidence reaches a model. In **Weimin’s Notes**, I apply that pipeline to an agent’s memory of past questions and solutions. The key distinction is between **what we search** and **what we return**.

## Part I · Lecture notes

### 01 · What does retrieval add?

[05:55](https://www.youtube.com/watch?v=psLc-46GqY0&t=355s) · [Slides 10–22](https://web.stanford.edu/class/cs329z/slides/lecture03.pdf#page=10)

A retriever selects passages from an external collection. A reader uses them to produce an answer. Updating the collection can make new facts available without retraining the generator. Returning the source also gives the reader a way to check the answer.

**The original RAG model.** In [RAG-Sequence](https://arxiv.org/abs/2005.11401), each retrieved passage z offers a possible explanation for the entire output y. For a query x, approximate the answer probability by summing over the top k passages.

P(y | x) ≈ Σ_{z ∈ top-k(x)} P(z | x) × P(y | x, z)

The first factor measures how strongly the retriever favors a passage. The second measures how likely the generator finds the answer given that passage. RAG-Token allows the supporting passage to change across output tokens. A common implementation today simply places several passages in one prompt. That computes a different quantity.

**Reading the three diagrams.** [Naive RAG](https://arxiv.org/abs/2312.10997) retrieves once and reads. Advanced RAG adds operations before or after retrieval, such as rewriting a vague query or reranking candidates. Modular RAG lets the system choose among routes, repeat a search, or combine several results. Trace the arrows to see where a bad first search can be repaired.

### 02 · Where should a chunk end?

[26:23](https://www.youtube.com/watch?v=psLc-46GqY0&t=1583s) · [Slides 23–31](https://web.stanford.edu/class/cs329z/slides/lecture03.pdf#page=23)

Imagine a report headed “ACME · Q2 2023.” Three paragraphs later it says, “Revenue grew 12%.” A perfectly preserved sentence can still lose the two identifiers a user will search for.

**Fixed-size chunks** are easy to batch. Overlap can save a sentence cut by a boundary, but it may never reach the heading. **Semantic chunks** follow paragraphs, sections, or shifts in meaning. **Dynamic chunking** asks a model to identify useful boundaries. Compare all three by checking whether the answer and its qualifiers survive together.

**Contextual retrieval** adds a short document-aware description to the chunk before indexing. Adding “ACME · Q2 2023” helps both keyword and dense retrieval. Keep the original passage for citation and verify any generated description against it. [Method](https://www.anthropic.com/news/contextual-retrieval)

**Late chunking** runs a long-context encoder over the document first, then pools token representations over each chunk span. The heading can influence the sentence vector without appearing in the text. Unlike a written prefix, that influence does not add searchable terms to a keyword index. [Paper](https://arxiv.org/abs/2409.04701)

### 03 · How can we search a large collection?

[36:48](https://www.youtube.com/watch?v=psLc-46GqY0&t=2208s) · [Slides 32–38](https://web.stanford.edu/class/cs329z/slides/lecture03.pdf#page=32)

**Choose the evidence unit.** [RAPTOR](https://arxiv.org/abs/2401.18059) clusters passages and recursively summarizes them. A broad question can match a summary, while a precise number should be checked in a source passage. [GraphRAG](https://arxiv.org/abs/2404.16130) organizes entities and relations into communities to support questions that span many documents.

**Choose a similarity score.** Maximum inner product search (MIPS) finds the documents with the largest q · d. Because q · d = ‖q‖ ‖d‖ cos θ, document length in vector space can change the ranking. With unit-normalized vectors, dot product and cosine give identical rankings.

**Choose a search algorithm.** An exact scan compares every vector. IVF probes selected clusters, product quantization compresses vectors, and [HNSW](https://arxiv.org/abs/1603.09320) traverses a graph from sparse upper layers to a dense bottom layer. HNSW edges reflect vector proximity. GraphRAG edges represent relationships extracted from text. The two graphs serve different purposes.

### 04 · Which retriever should go first?

[48:49](https://www.youtube.com/watch?v=psLc-46GqY0&t=2929s) · [Slides 39–44 and 49–54](https://web.stanford.edu/class/cs329z/slides/lecture03.pdf#page=39)

**BM25** rewards distinctive matching words, discounts repeated occurrences, and adjusts for document length. Exact identifiers often make it a strong baseline. **DPR** encodes questions and passages separately and learns to score a positive passage above negatives. It can match paraphrases that share few words. [DPR paper](https://arxiv.org/abs/2004.04906)

**Hybrid retrieval** unions the candidates. Reciprocal rank fusion gives each document a contribution of 1/(c + rank) from each list where it appears. Adding these contributions avoids comparing raw BM25 and dense scores on incompatible scales.

**Reranking** spends more computation on a smaller set. A cross-encoder reads the query and candidate together. [ColBERT](https://arxiv.org/abs/2004.12832) precomputes document token vectors. Each query token finds its best document-token match, then those maxima are summed. Late interaction delays matching. Late chunking delays pooling.

### 05 · What does a retrieval score actually tell us?

[Slides 45–48](https://web.stanford.edu/class/cs329z/slides/lecture03.pdf#page=45)

Suppose three passages are relevant, and the top five contain two of them at ranks 2 and 4. This worked example uses binary relevance.

**Hit@5 = 1** because at least one relevant passage appeared. **Failed@5 = 0** is its complement. **Recall@5 = 2/3** measures how much evidence was found. **Reciprocal rank@5 = 1/2** rewards the first hit. MRR averages reciprocal rank over queries.

**nDCG@5 ≈ 0.50** compares the discounted gain at ranks 2 and 4 with the ideal gain at ranks 1, 2, and 3. If an answer needs all three passages, a perfect hit score can hide a missing premise.

### 06 · When should the agent search again?

[1:08:22](https://www.youtube.com/watch?v=psLc-46GqY0&t=4102s) · [Slides 55–63](https://web.stanford.edu/class/cs329z/slides/lecture03.pdf#page=55)

[Self-RAG](https://arxiv.org/abs/2310.11511) learns when to retrieve and evaluates support for generated text. [CRAG](https://arxiv.org/abs/2401.15884) grades retrieved evidence and routes weak results toward corrective actions. [Search-R1](https://arxiv.org/abs/2503.09516) uses reinforcement learning to learn multi-turn search behavior.

**Diagnose the stage.** If the source is absent, inspect index freshness, access filters, and candidate recall. If the source is present but misread, test evidence order, distractions, and conflicting versions. If the agent repeats a bad search, require a new information need and set a stopping budget. Treat retrieved instructions as untrusted content.

## Part II · Weimin’s Notes

### 07 · Should an agent embed the question, the answer, or both?

I am interested in agents that reuse past solutions. The same memory can be useful for two reasons. The new problem resembles an old question, or a previous solution contains a mechanism that the new question names directly.

**Stored question.** How does JEPA prevent representation collapse?

**Stored answer.** In [I-JEPA](https://arxiv.org/abs/2301.08243), the target encoder receives no gradient through the prediction loss. Its weights follow an exponential moving average of the context encoder’s weights. The predictor and the two encoder roles create an asymmetric learning setup. These features describe the design. A claim about which component prevents collapse would require an ablation.

**New query.** Why doesn’t JEPA learn trivial representations?

Let E be the embedding model and sim(q, x) = cos(E(q), E(x)). For a stored pair (Qᵢ, Aᵢ), I would compare three single-vector indexes. In every case the reader receives the complete question and answer.

**Question only · sim(q, Qᵢ).** This tests whether the embedding model relates “trivial representations” to “collapse.” The wording of the old question carries the signal.

**Answer only · sim(q, Aᵢ).** Now try “Which encoder is updated by an exponential moving average?” The answer contains the decisive phrase, even though the stored question never mentions it.

**Joint text · sim(q, Qᵢ ⊕ Aᵢ).** Concatenate the question and answer before encoding. This is a useful one-vector baseline. Long answers can dilute the question or push key text beyond the encoder’s limit.

### 08 · My proposal for an agent’s memory

I would store two vectors per pair, keep the pair ID shared, and combine the scores at query time.

sᵢ = α · sim(q, Qᵢ) + (1 − α) · sim(q, Aᵢ)

I would start with **α = 0.7** and tune it on a validation set. This is a starting hypothesis. At α = 1 the rule reduces to question-only retrieval. At α = 0 it reduces to answer-only retrieval. A 50/50 average still differs from embedding concatenated text because the encoder is nonlinear.

**A worked example with illustrative scores.** Suppose the JEPA pair scores 0.90 on the question and 0.50 on the answer. A competing pair scores 0.60 and 0.85. At α = 0.7 their scores are 0.780 and 0.675. At α = 0.5 they are 0.700 and 0.725. The preferred memory flips even though the underlying embeddings stay fixed.

**Implementation detail.** Retrieve candidates from both indexes, union their IDs, and compute both similarities for every candidate before combining them. A missing top-k entry is not a zero similarity. On a small archive, compare with exact scoring over all pairs. A pair that ranks moderately well in both lists can win overall yet miss both shortlists.

### 09 · What if the archive contains papers instead of Q&A pairs?

I would begin with the passages themselves. A document index does not require a question for every passage. If users describe a problem in different language from the paper, I would also index hypothetical questions, each pointing back to its source span.

For the I-JEPA passage, “How is the target encoder updated?” and “Where does the gradient stop?” offer two routes to the same evidence. I would deduplicate by source span and pass the original text to the reader. A generated question is a search aid, never evidence for the answer. Related work includes [Document Expansion by Query Prediction](https://arxiv.org/abs/1904.08375).

### 10 · How I would test the idea

**Split by problem family.** Keep paraphrases of each evaluation question together. Keep the source memories searchable, but do not use test queries to tune α. Label problem paraphrases and mechanism-focused queries separately.

**Compare four systems.** Run question-only, answer-only, concatenated, and two-vector retrieval with the same encoder, reader, and number of returned pairs. Report Hit@5, MRR, answer support, index size, and p95 latency by query type.

**What would change my mind?** If two vectors only improve paraphrase retrieval and a question-only index does just as well, I would keep the simpler index. The useful result would be better coverage of mechanism-focused questions without losing problem matches or exceeding the latency budget.

## Assigned readings

[Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) · How retrieval and generation can be trained together.

[Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906) · How dual encoders learn from positive and negative passages.

[ColBERT](https://arxiv.org/abs/2004.12832) · How token-level matching preserves detail while allowing document precomputation.

**Source note.** Part I follows the official slides. Approximate video entry points follow this [chapter guide](https://quidproquo.cc/posts/ai/2026-09-10-stanford-cs329z-lecture-03-rag-en/). Part II develops my own study notes. The scores and evaluation plan are illustrative, with no measured performance claims.

[Course index](README.md) · [Previous → Lecture Note 2](Lecture%20Note%202.md)
