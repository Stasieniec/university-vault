---
type: concept
aliases: [Search-R1, SEARCH-R1]
course: [IR, AGAI]
tags: [rag, agentic-search, reinforcement-learning, llm]
status: complete
---

# SEARCH-R1

> [!definition] SEARCH-R1
> A retrieval-augmented reasoning system that uses [[Reinforcement Learning]] to train LLMs to **interleave reasoning and search**. The model learns when to search and what to search for through outcome-based rewards, without requiring demonstration data.

## Core Innovation

Extends [[DeepSeek-R1]]'s pure RL approach to retrieval-augmented generation:
- Model generates reasoning traces with **search queries** embedded
- Search engine retrieves documents at each query
- Retrieved content is inserted into the generation
- Only final answer correctness provides reward

## Trajectory Format

```
<think>
[Reasoning about the problem]
</think>
<search>query to search engine</search>
<information>
[Retrieved documents inserted by system]
</information>
<think>
[Further reasoning with retrieved info]
</think>
<answer>
[Final answer]
</answer>
```

## Training Objective

> [!formula] **Masked RL Loss**
> $$\mathcal{L}(\theta) = -\sum_{t \in \mathcal{T}_{\text{model}}} \hat{A}_t \log \pi_\theta(y_t | y_{<t}, x)$$
>
> where $\mathcal{T}_{\text{model}}$ **excludes** tokens inside `<information>` tags (retrieved content).

**Why masking matters**:
- Retrieved content is not model-generated
- Prevents memorization of corpus
- Ensures gradients reflect reasoning quality, not retrieval

## Key Design Choices

| Choice | Recommendation | Rationale |
|--------|----------------|-----------|
| **Algorithm** | [[PPO]] over [[GRPO]] | GRPO converges faster but its reward collapses in long runs; PPO is stable with comparable final reward (Kanoulas' hypothesis: PPO's value model sees the retrieved evidence) |
| **Starting model** | Base | Base came out ahead on the 7B test results and often writes better queries; instruct starts faster, but RL closes the gap in training reward |
| **Documents per search** | 3 | Balance coverage vs noise |
| **Reward** | Outcome only (exact match) | Sparse but clean signal; a follow-up study (Jin et al., 2025) finds an added format reward helps and intermediate retrieval rewards hurt |
| **Loss masking** | Mask retrieved content | Training stability; the largest single gain in the ablations (about 9 points of average exact match) |

## Comparison with Static RAG

| Aspect | Static [[Retrieval-Augmented Generation|RAG]] | SEARCH-R1 |
|--------|------------|-----------|
| **Retrieval timing** | Before generation | During reasoning |
| **Query source** | User query | Model-generated |
| **Number of retrievals** | Fixed | Adaptive |
| **Training** | None in retrieve-and-prepend RAG (model unchanged) | RL |
| **Multi-hop** | Limited | Natural |

## Results

SEARCH-R1 significantly outperforms static RAG on multi-hop reasoning benchmarks (HotpotQA, 2WikiMultiHop, MuSiQue), showing the value of iterative search.

## Connections

- Builds on [[DeepSeek-R1]] (pure RL for reasoning)
- Improves upon [[Retrieval-Augmented Generation]]
- Optimised with [[PPO]] or [[GRPO]] (PPO preferred for stability)
- Related to ReAct and Self-RAG approaches

## Appears In

- [[IR-L13 - RL for Reasoning and Search]]
- [[AGAI-L09 - Agentic Retrieval]]
- Jin et al., "Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning" (2025)
