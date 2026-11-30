---
type: lecture
course: 5204AGAI6Y
week: 5
lecture: 9
date: 2026-11-24
book_sections: []
topics:
  - "[[Retrieval-Augmented Generation]]"
  - "[[Agentic Search]]"
  - "[[SEARCH-R1]]"
  - "[[DeepSeek-R1]]"
  - "[[PPO]]"
  - "[[GRPO]]"
  - "[[ReAct]]"
  - "[[Self-RAG]]"
  - "[[Supervised Fine-Tuning (SFT)]]"
  - "[[Dense Retrieval]]"
  - "[[BM25]]"
status: draft
---

# AGAI-L09: Agentic Retrieval

> [!abstract] In short
> A guest lecture by Evangelos Kanoulas (UvA) on retrieval as an agent's tool. Retrieval-augmented generation (RAG) gives a language model facts it lacks, but it retrieves once, at a moment a designer fixed, so it fails on questions that need several facts combined. The fix is an agent that decides itself when to search and what to ask.
>
> SEARCH-R1 learns this loop by reinforcement learning from one reward, a correct final answer: the DeepSeek-R1 recipe with a search engine inside the environment, plus masking retrieved tokens out of the loss. Experiments show PPO trains more stably than GRPO, a format reward helps and a reward for retrieving the answer hurts, general-purpose base models beat reasoning models as a starting point, the search engine shapes how the agent searches, and about 100 training questions are needed. The lecture ends with agents that rank other agents. It feeds the final exam; there is no mock exam for it yet.

## Why a language model needs retrieval

A [[Large Language Models (LLM)|large language model]] answering from its parameters alone has four problems: it cannot memorise all **long-tail** (rare) knowledge, its knowledge goes **stale**, its output is hard to **verify** and it hallucinates (states false things fluently), and it is expensive to train and run (**cost**). An external datastore can be updated without retraining, and answers can cite the retrieved text so they can be checked.

> [!definition] Retrieval-augmented generation (RAG)
> A language model that uses an external datastore at test time. In its simplest form $y \sim p_\theta\big(\cdot \mid x, \mathcal{R}(x)\big)$.

Here $x$ is the question, $\mathcal{R}(x)$ the passages retrieved for it and $p_\theta$ the language model. In Lecture 8's terms the datastore is an external long-term memory ([[Agent Memory]]) queried at answer time. See [[Retrieval-Augmented Generation]].

Today's RAG is **retrieve, prepend, generate**: retrieval and generation are decoupled, the passages go in the prompt, and the model is unchanged, which is simple, cheap and usually good enough. Retrieval is **hybrid, then rerank**. [[Dense Retrieval]] (matching embedding vectors) captures meaning but misses exact terms such as names, codes and acronyms; [[BM25]] (term matching) handles those. Combine both, then rerank with a [[Cross-Encoder]], a model that reads query and passage together (see [[Neural Reranking]]).

Two things go wrong inside the context. **Lost in the middle** (Liu et al.): models use the start and end of the context well and largely ignore the middle; with the answer passage in the middle of 20 documents, accuracy falls to about the level of using no documents at all. **Distractors**: passages similar to the question that do not answer it hurt more than unrelated filler. So with large context windows the bottleneck moves from *fitting* passages in to *filtering* them.

## Static retrieval fails on multi-hop questions

Standard RAG assumes the answer is contained in the retrieved documents. "Which EU neighbours of Germany don't use the euro?" breaks that: you must retrieve two lists and intersect them in working memory with [[Chain-of-Thought Prompting|chain-of-thought]] reasoning. One retrieval step fails whenever the answer combines several facts, and on multi-hop benchmarks (HotpotQA, MultiHop-RAG) performance drops markedly. The underlying gap: **who decides when to search?** In RAG a prompt engineer does; Kanoulas wants the model to learn it. Two families of fixes exist: **adaptive retrieval** classifies how complex a question is and routes complex ones through several retrieval steps (Adaptive-RAG, [[Self-RAG]]); **iterative or agentic retrieval** interleaves retrieval and reasoning and lets the model decide when to retrieve again ([[SEARCH-R1]]).

Retrieving more often helps. In-context RALM (Ram et al.) retrieves again every few tokens. Completing "World Cup 2022 was the last with...", the first retrieval finds the 2022 tournament's 32 teams, so the model writes "32 teams before the increase"; retrieving on that longer text finds that 2026 expands to 48 teams, so it can continue "to 48 in the 2026 tournament". Passages retrieved for the text so far explain what comes next.

But every round costs. Retrieval itself is cheap and reranking is often the best quality gain per unit of compute; generation dominates the cost and grows with input tokens, and agentic loops multiply it with several LLM calls per query. Better retrieval cuts that cost: five precise passages instead of twenty mediocre ones save tokens and improve the answer.

| Approach | When it retrieves | How that is set |
|---|---|---|
| Standard RAG | once, before generating | fixed by design |
| In-context RALM | every few tokens | fixed schedule |
| Self-RAG | when it emits a retrieve token | supervised, critic-model labels |
| SEARCH-R1 | when it writes `<search>` | RL, outcome reward only |

Self-RAG already masks retrieved passages out of its loss; SEARCH-R1 reuses the idea.

## Three ways to get a searching agent

The goal ([[Agentic Search]]): reason about what is unknown, search for missing facts, synthesise the evidence, repeat until confident, answer, all learned end to end with no hand-coded orchestration. Three ways to get this loop:

1. **Prompt it** ([[ReAct]], Lecture 8): no training, the model follows the loop because the prompt says so.
2. **Imitate it** ([[Supervised Fine-Tuning (SFT)|SFT]]): train on demonstrated reasoning-and-search trajectories, minimising $-\log \pi_\theta(y^* \mid x)$ for a demonstration $y^*$. Performance is capped by the demonstrations, and labelled search paths are expensive and hard to scale.
3. **Learn it from outcomes** ([[Reinforcement Learning|RL]]): maximise $\mathbb{E}_{y \sim \pi_\theta}[R(x, y)]$ by trial and error. It needs only a **verifiable outcome reward** (exact match of the final answer) and can discover strategies nobody annotates, such as backtracking, self-verification and re-querying.

> [!definition] Why RL for search
> SFT teaches the **syntax** of calling a search engine. RL teaches its **utility**: when a search is worth the cost, when to reformulate, when the retrieved text is relevant.

## The search agent as an MDP

> [!definition] The reasoning-search [[Markov Decision Process|MDP]]
> - **State:** the prompt + all previous reasoning tokens + all passages retrieved so far.
> - **Action:** the next token: a reasoning token, a `<search>` invocation or an `<answer>`.
> - **Transition:** appending a token is deterministic; after a search the *environment* appends passages the model does not control.
> - **Reward:** sparse, $+1$ for a correct final answer, $0$ otherwise.
> - **Discount $\gamma$:** typically 1 (episodic).

This is text generation as RL from [[AGAI-L06a - From Deep MARL to Reasoning|Lecture 6]]; what is new is that retrieved passages enter the state and part of the transition belongs to the search engine.

**Policy gradient recap.** With $s_t = (x, y_{<t})$ and $a_t = y_t$, [[REINFORCE]] makes rewarded outputs more likely:

$$\nabla_\theta J(\theta) = \mathbb{E}_{y \sim \pi_\theta}\Big[\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t}) \cdot R\Big]$$

$\nabla_\theta \log \pi_\theta(y_t \mid \dots)$ is the direction that makes token $y_t$ more probable, scaled by the reward $R$ of the whole output, so every token shares the credit. This is high-variance; a [[Baseline]] fixes it by using the advantage $A = R - b$ (better or worse than expected), which reduces variance without bias. In [[Advantage Actor-Critic (A2C)|A2C]] a learned critic $V_\phi$ supplies $b$; [[PPO]] also clips the ratio $\pi_\theta/\pi_{\text{old}}$ so one update cannot move the policy too far.

## DeepSeek-R1: pure RL can teach reasoning

**R1-Zero** applied [[GRPO]] to a base LLM with no SFT, on tasks with verifiable answers (competition maths, code). Without explicit supervision, **chain-of-thought** reasoning, **self-correction** ("Wait, let me rethink that") and **length scaling** (accuracy and response length growing together) emerged, and it became competitive with OpenAI's o1-preview. Its outputs were hard to read, so **[[DeepSeek-R1]]** wraps RL in four stages: cold-start SFT on a few thousand examples (readable format, prevents early divergence); reasoning RL with GRPO (where the "aha moment" emerges); rejection-sampling SFT (distil the RL policy's best rollouts back by supervised training); alignment RL (helpfulness and safety). The full R1 matched o1-mini and o1-preview: an open, reproducible RL recipe can match closed "thinking" models.

But R1 reasons only from **parametric memory** (its weights): it cannot reach anything after its training cutoff and hallucinates when its knowledge is incomplete. Can the same recipe teach a model *when and how to search*?

## SEARCH-R1: training the ReAct loop

ReAct runs Thought → Action → Observation, driven by a prompt. SEARCH-R1 (Jin et al., 2025) keeps the loop and **trains** it: the search engine is part of the RL environment, the reward is outcome-only with no labelled trajectories, and retrieved tokens are masked so gradients see only the policy's decisions. The tags are `<think>` (Thought), `<search>` (Action) and `<information>` (Observation):

```
<think> I need to find who founded company X </think>
<search> founder company X </search>
<information> [top-3 retrieved passages] </information>
<think> Passage 2 says Alice. But I also need the founding year... </think>
<search> company X founding year </search>
<information> [retrieved passages] </information>
<think> Both facts confirmed. Ready to answer. </think>
<answer> Alice, in 1998. </answer>
```

A rollout is built token by token from two sources:

$$y_t \sim \begin{cases} p_\theta(\cdot \mid x, y_{<t}) & \text{if the model writes } y_t \\ \mathcal{R}(\text{last query}) & \text{if } y_t \text{ is inside } \texttt{<information>} \end{cases}$$

$p_\theta$ is the policy being trained, $\mathcal{R}$ the search engine, and $y_{<t}$ includes retrieved passages, so what the model writes next depends on what the search returned. The model never assigns a probability to a retrieved token; it only reads it. The paper writes this as $y \sim p_\theta(\cdot \mid x; \mathcal{R}) = p_\theta(\cdot \mid x) \otimes \mathcal{R}$.

> [!formula] SEARCH-R1 objective
> $$\max_{p_\theta}\; \mathbb{E}_{x \sim \mathcal{D},\, y \sim p_\theta(\cdot \mid x; \mathcal{R})}\big[r_\phi(x, y)\big] - \beta\, \mathbb{D}_{\text{KL}}\big[p_\theta(y \mid x; \mathcal{R}) \,\|\, p_{\text{ref}}(y \mid x; \mathcal{R})\big]$$

- $x \sim \mathcal{D}$: a training question; $y$: a rollout by the current policy, searching as it goes.
- $r_\phi(x, y)$: 1 if the final answer exactly matches the gold answer, else 0.
- $p_{\text{ref}}$: a frozen copy of the model from before RL; the KL term measures how far the policy has moved from it, at price $\beta$.

In words: make rollouts ending in a correct answer more likely, without drifting so far that the model forgets how to write. It is DeepSeek-R1's objective with $\mathcal{R}$ in the rollout, optimised with PPO or GRPO.

### Retrieved-token loss masking

If gradients flowed through retrieved tokens, the model would be rewarded or punished for text it did not write: it would waste capacity trying to predict Wikipedia, which is useless and destabilises training. An indicator drops those tokens from the loss (shown schematically; the PPO and GRPO losses below use the same indicator):

$$\mathcal{L}_{\text{RL}} = -\sum_{t=1}^{T} \underbrace{\mathbb{I}(y_t \in \mathcal{Y}_{\text{model}})}_{1 \text{ if generated, } 0 \text{ if retrieved}} \cdot \log \pi_\theta(y_t \mid x, y_{<t})$$

The mask also applies to the KL term. Gradients then flow only through the model's decisions: when and what to search, and how to use what came back. Masking was the largest single gain in the ablations, strongest on multi-hop questions; without it a 3B model's training reward collapsed.

### Rollout, template and reward

```pseudo
Algorithm: SEARCH-R1 rollout (budget B = 4 searches, top-3 passages each)
──────────────────────────────────────────────────────────────────────────
y ← ∅ ; b ← 0
while b < B:
    generate from p_θ until </search>, </answer> or <eos>
    if a <search> query was written:  append <information> R(query) </information>
    else if an <answer> was written:  return y
    else:                             append "Let me rethink."   // malformed output
    b ← b + 1
```

The budget stops endless search loops while allowing multi-hop reasoning; this is the [[Tool Calling|tool-calling]] flow of Lecture 8 with one tool. The system prompt prescribes only structure: reason inside `<think>`, call `<search> query </search>` when external knowledge is needed (results appear in `<information>`, as often as needed), answer in `<answer>`. Reasoning content and search strategy are left for RL. The reward is binary exact match, $r_\phi = \text{EM}(a_{\text{pred}}, a_{\text{gold}}) \in \{0, 1\}$, with no process rewards on individual queries and no format penalty. From this alone the model learns the tag structure, **query reformulation** when a search fails (rewriting its query, a relative of [[Query Expansion]]), and **self-verification** with an extra retrieval.

## PPO and GRPO with a search engine

On a 7B model a batch of rollouts takes minutes and a gradient step seconds, but REINFORCE is on-policy and must discard the batch after one step. PPO reuses it with an [[Importance Sampling|importance-sampling]] ratio and keeps steps safe by clipping:

> [!formula] PPO in SEARCH-R1
> $$\mathcal{J}_{\text{PPO}}(\theta) = \mathbb{E}\Bigg[\frac{1}{\sum_t \mathbb{I}(y_t)} \sum_{t:\, \mathbb{I}(y_t)=1} \min\Big(r_t(\theta)\, A_t,\; \text{clip}\big(r_t(\theta), 1-\epsilon, 1+\epsilon\big)\, A_t\Big)\Bigg], \qquad r_t(\theta) = \frac{p_\theta(y_t \mid x, y_{<t}; \mathcal{R})}{p_{\text{old}}(y_t \mid x, y_{<t}; \mathcal{R})}$$

- **Ratio $r_t$:** how much more or less likely token $y_t$ is now than under $p_{\text{old}}$, the snapshot that generated the rollout.
- **Advantage $A_t$:** a second LLM, the value model $V_\phi(s_t)$, predicts the final reward from the context so far. With the reward only at the end ($\gamma = \lambda = 1$ in [[Generalized Advantage Estimation]]), $A_t = R - V_\phi(s_t)$, with $R$ the exact-match score combined with the KL penalty. Because $s_t$ contains the retrieved passages, $V_\phi$ knows whether the search went well.
- **Clip and min:** with $\epsilon = 0.2$, once a good token is 20% more likely (or a bad one 20% less) there is no gain in pushing further, so one batch moves the policy only a small, safe distance.
- **Mask:** average only over tokens the model wrote.

PPO holds four model copies: policy, value model, frozen reference and rollout snapshot.

[[GRPO]] is PPO without the value model. It samples a group of $G$ rollouts of the same question ($G = 5$ here) and uses the group as the baseline:

$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{r_j\})}{\text{std}(\{r_j\})}$$

Every token of rollout $i$ gets the same advantage; the loss has the same clipped, masked form, with the KL term written explicitly in the loss. GRPO needs three copies (about a quarter less memory) and has no critic warm-up, which let DeepSeek train at 671B scale. But its baseline is one number per question, the same for every token, and blind to what was retrieved.

## What the experiments show

**Main results.** On seven question-answering datasets, in- and out-of-domain, with Qwen2.5 at 7B and 3B, SEARCH-R1 beats every baseline by a wide margin on average: direct answering, plain RAG, IRCoT, SFT, R1-style RL without search, and rejection sampling (outside the lecture: IRCoT interleaves retrieval with prompted chain-of-thought; rejection sampling fine-tunes on the model's own successful trajectories). Rejection sampling is the strongest baseline; SFT and R1 without search both do worse than plain RAG. The gains hold out of domain, so it is not overfitting.

**Base against instruct.** Instruct models start with higher training reward (they already follow instructions) and converge faster, but after full RL the final reward is virtually the same: RL closes the gap. In the 7B results the base model came out ahead, and base models often write better queries, which Kanoulas puts down to broader, less filtered world knowledge.

**PPO against GRPO.** GRPO converges faster everywhere, since PPO's value model needs warm-up, but GRPO's reward collapses in long runs and PPO's does not. Final rewards are comparable, so PPO is preferred; the follow-up study credits its "lower variance and more stable policy updates". Kanoulas adds a hypothesis, labelled as his own interpretation: rollouts of one question write different queries and get very different evidence, so a higher reward may mean better reasoning or just luckier evidence, and GRPO's group mean, which never sees the passages, cannot tell them apart. PPO's $V_\phi(s_t)$ reads the passages. Group size shows the same trade-off: 5 rollouts converge fastest and then collapse, 1 (plain REINFORCE) is slowest but stable and generalises best out of domain.

**Training dynamics.** For the first ~100 steps response length drops sharply as the model sheds filler and adapts to the tags; after that, length grows with reward and the model searches more often. It discovers that more search means more reward and, left unconstrained, over-searches simple questions (the "search explosion"), which the budget $B$, the KL penalty and the format reward cap.

**Passages per search.** Top-1 trains stably but has low recall. Top-5 converges fastest, then reward declines: too much noisy context, the distractor problem again. Top-3 balances precision and recall and tests best.

> [!example] "Curious is a women's fragrance by a singer born in what city and state?" (McComb, Mississippi)
> R1 without search reasons that the singer is Beyoncé, born in Houston, and answers wrongly from parametric memory. SEARCH-R1 searches "Curious fragrance" (Britney Spears), then "Britney Spears birthplace" (McComb, Mississippi), then verifies the location with a third search and answers correctly.

## The design study: what moves the needle

A follow-up empirical study (Jin et al., 2025) varies the reward, the backbone LLM (Qwen2.5 from 3B to 32B), the search engine and the amount of data.

**Format reward.** Partial credit for following the tag structure:

$$r_\phi(x, y) = \begin{cases} 1 & \text{correct answer, correct format} \\ 1 - \lambda_f & \text{correct answer, wrong format} \\ \lambda_f & \text{wrong answer, correct format} \\ 0 & \text{wrong answer, wrong format} \end{cases}$$

A larger $\lambda_f$ speeds convergence by steering the model to well-formed `<search>` tags early. The final score peaks at a middle value (about 0.2 to 0.4 depending on model size): too large and the model fits format over content, a mild case of [[Reward Hacking]]. It helps base models most, since they lack instruction-following habits: a large gain at 3B, almost none at 7B.

**Intermediate retrieval reward.** For a wrong answer in the correct format, give $\lambda_f + \lambda_r$ instead of $\lambda_f$ if the retrieved documents contain the gold answer. A larger $\lambda_r$ raises *training* reward but lowers the *final* score, in almost all settings. The outcome reward already gives enough signal, and rewarding retrieval over-constrains the trajectory, pushing forced retrievals over flexible multi-step reasoning. Rule: outcome plus format, no intermediate rewards.

**Backbone.** A reasoning-specialised model (DeepSeek-R1-Distill) trains worse than a general-purpose one (Qwen2.5). Its weak instruction following means it barely learns the `<search>` format early. With GRPO it collapses completely: without early correct answers every rollout in a group scores 0, each equals the group mean, every advantage is zero and the policy spirals. With PPO the value function keeps it stable and it recovers slowly. Bottom line: start from a general-purpose base model. Larger models help with diminishing returns, because a search agent leans on external knowledge and depends less on parametric capacity.

**Search engine.** The training retriever shapes the agent's habits. With **random noise** it learns search is useless and answers from memory. With **BM25** it becomes a *verbose searcher*, issuing many queries to compensate for poor precision. With dense **E5** it becomes an *efficient searcher*, with few precise queries and the best results; exact dense search beats [[Approximate Nearest Neighbor|approximate]] (HNSW) search. On "Which Hells Angel member stabbed an attendant at the 1969 Altamont concert?", the noise-trained agent does not search and says "Manson"; the BM25 agent searches three times, keeps getting Rolling Stones pages and gives up wrong; the E5 agent finds the article on Meredith Hunter's death with one query and answers Alan Passaro. Kanoulas: the retriever is part of the agent's cognitive loop, and a weak one can neutralise a well-trained policy. At inference, though, the learned *strategy* transfers: a BM25-trained agent works well with E5 or Google Search, so a stronger retriever at deployment is a free gain. Recipe: train with exact dense retrieval, deploy with the strongest retriever available.

**Data.** With one training question there is no search behaviour (PPO) or total collapse (GRPO); ten give unstable training; about **100** give stable search behaviour, good on simple questions; 1,000 add strong multi-hop and out-of-domain performance; 10,000 is best, with diminishing returns on simple questions. RL for pure reasoning can work with tiny datasets, but a search agent must learn to reason *and* use a tool, interleaved, which takes more data.

## When to use RAG and when agentic search

| | Traditional RAG | Agentic search (RL) |
|---|---|---|
| Retrieval logic | fixed hops, by prompt | learned policy |
| Query | input verbatim | reasoned, dynamic |
| Multi-hop | hard-coded loops | emergent, adaptive |
| Error correction | none or hard-coded | emergent self-correction |
| Retriever coupling | tight, tuned together | robust across retrievers |
| Training data | large labelled corpus | about 100+ QA pairs |

RAG is the fast, cheap "System 1" for low-latency factoid lookups and single-hop questions; agentic search is the slow, deliberate "System 2" for multi-hop questions and technical domains where accuracy matters more than latency. A lightweight router can send each question to one or the other. Behind this is a scaling shift: before R1, performance scaled with training compute and data; now it also scales with inference compute, more thinking tokens and more search calls ([[Test-Time Compute Scaling]]).

## From ranking documents to ranking agents

So far: one agent, one search engine, one corpus. Kanoulas expects an ecosystem of many **knowledge agents**, each with its own knowledge base, retriever and LLM, and a **user agent** that answers questions by consulting them. The retrieval question changes from which documents to read to **which agents to ask**.

```mermaid
flowchart LR
  U((user)) <-->|question, answer, feedback| UA["user agent: belief about each agent's expertise"]
  UA <-->|query, cost, latency| K1[knowledge agent 1] <--> KB1[(KB 1)]
  UA <--> K2[knowledge agent 2] <--> KB2[(KB 2)]
  UA <--> KM[knowledge agent M] <--> KBM[(KB M)]
```

The user agent keeps a belief about each agent's expertise and decides whom to consult, at what cost and latency. **Knowledge agent ranking**: given a question and $M$ knowledge agents, rank the agents by how well each would answer. The **TREC Million LLM track** (2025, 2026) studies this. In 2026 it has 150 experts, each with its own index and retriever over one domain of English Wikipedia, and one shared generator that answers only from retrieved evidence and otherwise says "I don't know". Systems get a discovery set of questions with every expert's answer but no gold answers, and a small development set with graded labels (0, 1, 2) per expert answer; they rank the experts for new questions, scored by [[NDCG|nDCG@10]] against NIST assessors' judgements.

Proposed for 2027 (not final): experts with different generators, experts with published costs (submit a ranking plus a cutoff), and judging experts as a complementary set. With costs the question becomes whom to consult, in what order and when to stop. Every expert above the cutoff is paid for, and the individually best experts need not form the best set: collective coverage is rewarded and redundancy penalised (outside the lecture: the same concern as diversity in document ranking, compare [[Maximal Marginal Relevance (MMR)]]).

## Where search agents and retrievers go next

Search agents are heading towards deep-research agents with longer horizons (plan, search, verify, refine), policies that know when to search and when to stop, tools besides search, distilling and structuring evidence instead of retrieving more, multimodal search, and more stable training for long-horizon agent RL.

For retrieval (after N. Rahimi): in SEARCH-R1 the agent learns but the retriever does not. It matches a single query to passages and never sees the agent's reasoning state, uncertainty or history. One direction makes the **retriever a reasoning collaborator**: conditioning on the whole trajectory (task, earlier queries, evidence, failed attempts), retrieving prior strategies, failures and preferences from long-term memory, and proactively flagging weak or repeated queries; reasoning-aware dense retrievers (RaDeR) are a first step. The other makes **retrieval a capability of the agent**: using evidence already in context, which reasoning models can lose after many intermediate steps ("lost in thought"); checking that queries follow from the reasoning and the reasoning from the evidence; and **source-aware routing**, deciding from where to retrieve (context, private memory, shared memory, external source). Routing is the ecosystem's question again: whom to ask.

Kanoulas closes on an open question. SEARCH-R1 learns when to search and what to ask under a budget; in the ecosystem the user agent must also decide whom to ask and when to stop paying. Can that selection policy be learned from outcome rewards, the way SEARCH-R1 learned to search?

## What to be able to answer

- Why parametric-only LLMs need retrieval, and why static RAG fails on multi-hop questions.
- Who decides when to retrieve in RAG, in-context RALM, Self-RAG and SEARCH-R1.
- Prompting, SFT and RL for search agents; syntax against utility.
- The search-agent MDP, the SEARCH-R1 objective, loss masking, rollout and reward.
- PPO against GRPO with search, and why GRPO can collapse.
- The design study: rewards, backbone, search engine, data.
- Knowledge agent ranking and the TREC Million LLM track.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- (10 points) (a) Give the four problems of an LLM that answers from its parameters alone and what an external datastore offers. (b) Why does standard RAG fail on "Which EU neighbours of Germany don't use the euro?" (c) Compare how standard RAG, in-context RALM, Self-RAG and SEARCH-R1 decide when to retrieve.
> **Key points:** long tail, staleness, verification and hallucination, cost; datastore updatable without retraining and citable; RAG assumes the answer is in the retrieved documents, but this needs two lists intersected (multi-hop); a prompt engineer decides when to search; RAG once by design, in-context RALM every few tokens on a fixed schedule, Self-RAG via a retrieve token learned from critic labels, SEARCH-R1 via `<search>` learned by RL from outcome reward.
>
> (a) A parametric-only LLM cannot memorise all long-tail knowledge; its knowledge goes stale and is hard to update; its output is hard to verify and it hallucinates; and it is expensive to train and run. A datastore can be updated and expanded without retraining, and answers can cite the retrieved text so they can be checked.
>
> (b) Standard RAG retrieves once and assumes the answer is contained in the retrieved documents. No single passage answers this question: the system must retrieve the list of Germany's EU neighbours and the list of euro countries and intersect them in working memory. A single retrieval step on the original question rarely brings back both, so single-hop RAG fails, as multi-hop benchmarks such as HotpotQA show. The deeper problem is that a prompt engineer, and not the model, decides when to search.
>
> (c) Standard RAG retrieves once before generating, fixed by design. In-context RALM retrieves every few tokens on a fixed schedule, which helps because new passages explain what comes next. Self-RAG retrieves when the model emits a special retrieve token, which it learned by supervised training on labels from a critic model. SEARCH-R1 retrieves whenever the model writes a `<search>` query, a behaviour learned by reinforcement learning from an outcome reward alone.

> [!exam]- (10 points) (a) Describe the search agent of SEARCH-R1 as an MDP. (b) Write down its training objective and explain each term. (c) Explain retrieved-token loss masking and why it is needed.
> **Key points:** state = prompt + reasoning tokens + retrieved passages; action = next token (reasoning, search, answer); deterministic append, search engine appends passages; sparse reward 1 for correct answer; $\gamma = 1$; objective = expected exact-match reward minus $\beta$ KL to frozen reference; rollouts mix written and retrieved tokens; indicator drops retrieved tokens from the loss (and KL); gradients only on the model's decisions; largest single gain, prevents collapse.
>
> (a) The state is the prompt plus all previous reasoning tokens plus all passages retrieved so far. An action is the next token: a reasoning token, a `<search>` invocation or an `<answer>`. Transitions are deterministic when a token is appended, but after a search the environment, the search engine, appends passages the model does not control. The reward is sparse and outcome-based: 1 for a correct final answer, 0 otherwise. The discount is 1, since episodes are short and finite.
>
> (b) $\max_{p_\theta} \mathbb{E}_{x \sim \mathcal{D}, y \sim p_\theta(\cdot \mid x; \mathcal{R})}[r_\phi(x, y)] - \beta\, \mathbb{D}_{\text{KL}}[p_\theta(y \mid x; \mathcal{R}) \,\|\, p_{\text{ref}}(y \mid x; \mathcal{R})]$. A question $x$ is drawn from the training set; the policy produces a rollout $y$, searching with engine $\mathcal{R}$ as it goes; $r_\phi$ is 1 if the final answer exactly matches the gold answer. The KL term measures how far the policy has moved from a frozen pre-RL copy $p_{\text{ref}}$, and $\beta$ sets the price of moving, so the model chases reward without forgetting how to write.
>
> (c) A rollout contains tokens the model wrote and retrieved tokens it only read. If the loss included retrieved tokens, the gradient would reward or punish the model for text it did not write, wasting capacity on predicting Wikipedia and destabilising training. Masking multiplies each token's loss term by an indicator that is 1 for model-generated tokens and 0 for retrieved ones (also in the KL term), so gradients flow only through the model's decisions: when and what to search and how to use the results. It was the largest single gain in the ablations, and without it training reward collapsed.

> [!exam]- (10 points) (a) Name three ways to obtain a reason-search-answer loop. (b) Why does SEARCH-R1 use RL instead of SFT? (c) What did R1-Zero show, and what does SEARCH-R1 add to the DeepSeek-R1 recipe?
> **Key points:** prompt (ReAct), imitate (SFT), learn from outcomes (RL); SFT capped by demonstrations and needs costly labelled search paths; SFT teaches syntax, RL teaches utility (when to search, reformulate, what is relevant); RL needs only a verifiable reward and can discover unannotated strategies; R1-Zero: base model + GRPO on verifiable tasks gave emergent CoT, self-correction, length scaling; R1 reasons from parametric memory only; SEARCH-R1 puts the search engine in the environment.
>
> (a) Prompt it, as in ReAct, with no training; imitate it by supervised fine-tuning on demonstrated reasoning-and-search trajectories; or learn it from outcomes with reinforcement learning, rewarding correct final answers.
>
> (b) SFT minimises $-\log \pi_\theta(y^* \mid x)$ on demonstrations, so it is capped by their quality and needs large numbers of labelled reasoning-and-search paths, which are expensive and hard to scale. It teaches the syntax of calling a search engine. RL maximises expected reward from the model's own attempts; it only needs a verifiable outcome such as exact match, and it teaches the utility of search: when a search is worth its cost, when to reformulate, when the retrieved text is relevant. It can also discover strategies nobody annotates, such as self-verification.
>
> (c) R1-Zero applied GRPO to a base model with no SFT on tasks with verifiable answers, and chain-of-thought reasoning, self-correction and growing response length emerged from outcome rewards alone. DeepSeek-R1 adds cold-start SFT, rejection-sampling SFT and alignment RL for readability. But R1 reasons only from parametric memory, so it hallucinates when its knowledge is missing or outdated. SEARCH-R1 applies the same objective with the search engine as part of the environment, so rollouts interleave reasoning with live retrieval, and adds retrieved-token masking.

> [!exam]- (10 points) (a) How do PPO and GRPO compute the advantage in SEARCH-R1? (b) How do they compare in training? (c) Why does a reasoning-specialised backbone collapse with GRPO?
> **Key points:** PPO: value LLM $V_\phi(s_t)$, $A_t = R - V_\phi(s_t)$, per token, sees retrieved passages, 4 model copies; GRPO: G rollouts per question, $(r_i - \text{mean})/\text{std}$, same for every token, 3 copies; GRPO faster early (no critic warm-up), collapses in long runs; PPO stable, similar final reward; hypothesis: group mean cannot separate good reasoning from lucky evidence; R1-Distill rarely searches early, all rewards 0, zero advantages, no signal.
>
> (a) PPO trains a value model $V_\phi$, a second LLM that reads the context so far, including the retrieved passages, and predicts the final reward. With reward only at the end and $\gamma = \lambda = 1$, the advantage of token $t$ is $A_t = R - V_\phi(s_t)$. GRPO drops the value model: it samples a group of rollouts of the same question (5 in SEARCH-R1) and gives every token of rollout $i$ the normalised advantage $(r_i - \text{mean}(r))/\text{std}(r)$. Both use the clipped ratio and average only over model-written tokens.
>
> (b) GRPO converges faster in every setting because PPO's critic needs warm-up, and it saves memory (three model copies instead of four). But GRPO's reward collapses in long runs, while PPO stays stable; final rewards are comparable, so PPO is the safer choice. Kanoulas' hypothesis: rollouts of one question retrieve different evidence, and GRPO's single group mean cannot tell whether a higher reward came from better reasoning or luckier evidence, while PPO's value model sees the passages. Smaller groups are more stable and generalise better.
>
> (c) A reasoning-specialised model such as DeepSeek-R1-Distill follows instructions poorly, so early in training it does not produce well-formed `<search>` calls and gets no correct answers. If every rollout in a group scores 0, each equals the group mean, all advantages are zero and there is no learning signal, so the policy spirals. PPO's value function still gives a baseline and lets it recover slowly. Hence: start from a general-purpose base model.

> [!exam]- (10 points) (a) Define the format reward and the intermediate retrieval reward. (b) What did each do to performance, and why? (c) How does the search engine used in training shape the agent, and what happens if you swap retrievers at inference?
> **Key points:** format: 1, $1-\lambda_f$, $\lambda_f$, 0 by answer and format; retrieval: extra $\lambda_r$ when the wrong answer's retrieval contains the gold answer; format helps, faster convergence, mostly for base models, too large fits format over content; retrieval reward raises training reward but lowers test score, over-constrains, forces retrievals; random: stops searching; BM25: verbose searcher; dense E5: efficient searcher, best; strategy transfers across retrievers, stronger retriever at inference is a free gain.
>
> (a) The format reward gives 1 for a correct answer in the correct format, $1 - \lambda_f$ for a correct answer in the wrong format, $\lambda_f$ for a wrong answer in the correct format, and 0 otherwise. The intermediate retrieval reward additionally gives $\lambda_f + \lambda_r$ instead of $\lambda_f$ when the answer is wrong, the format correct and the retrieved documents contain the gold answer.
>
> (b) The format reward improves results and speeds up convergence by guiding the model to emit well-formed search tags early; it helps base models most, which lack instruction-following habits. The best weight is moderate, since too large a $\lambda_f$ makes the model fit the format over the content. The retrieval reward raises training reward but lowers the final score in almost all settings: the outcome reward already gives enough signal, and rewarding retrieval pushes the agent towards forced retrievals instead of flexible multi-step reasoning.
>
> (c) Trained with random noise as its search engine, the agent learns that search is useless and answers from parametric memory. With BM25 it becomes a verbose searcher, issuing many queries to make up for low precision. With a dense retriever (E5) it becomes an efficient searcher with few precise queries and the best results. At inference the learned strategy transfers: a model trained with BM25 still works with E5 or Google Search, and a stronger retriever gives a large improvement without retraining.

> [!exam]- (10 points) Kanoulas describes a future where a user agent consults many knowledge agents. (a) What ranking problem does this create? (b) How does the TREC Million LLM track set it up and evaluate it? (c) What changes once consulting an expert has a cost?
> **Key points:** knowledge agent ranking: question + M agents, rank agents by how well each would answer; user agent keeps beliefs about expertise, trades off cost and latency; 150 experts, each retriever + index over a Wikipedia domain, one shared generator that says "I don't know" without evidence; discovery set without gold answers, development set with graded labels; nDCG@10 with NIST judgements; costs: ranking plus cutoff, everything above it paid, complementary set, coverage rewarded and redundancy penalised; open question: learn the selection policy from outcome rewards.
>
> (a) Instead of one agent searching one corpus, each knowledge agent has its own knowledge base, retriever and LLM, and the user agent must decide whom to ask. Given a question and $M$ knowledge agents, the task is to rank the agents by how well each would answer. The user agent keeps a belief about each agent's expertise and weighs cost and latency.
>
> (b) In 2026 the track has 150 experts, each with its own index and retriever over one domain of English Wikipedia, and one shared generator that answers only from retrieved evidence and otherwise says "I don't know". Participants get a discovery set of questions with every expert's answer but no gold answers, and a development set with graded labels (0, 1, 2) for each expert's answer. For a new question they rank the 150 experts; rankings are scored with nDCG@10 against NIST assessors' judgements.
>
> (c) With published costs, a system returns an ordered list plus a cutoff, and every expert above the cutoff is paid for. The best individual experts need not form the best set: collective coverage is rewarded and redundancy penalised, so experts must be chosen as a complementary set. This is the SEARCH-R1 problem one level up (whom to ask and when to stop paying), and whether this policy can be learned from outcome rewards is open.

> [!exam]- Multiple choice (one answer): In SEARCH-R1, why are the tokens inside `<information>` masked from the loss?
> **Key points:** (c); the model did not write them, so gradients on them push it to predict external text and destabilise training.
>
> (a) To save GPU memory during rollouts. (b) Because the exact-match reward cannot be computed on retrieved text. (c) Because the model did not generate them, so including them would reward or punish it for content it did not write. (d) To stop the model from copying retrieved passages into its answer.
>
> **Answer: (c).** The policy never assigns probabilities to retrieved tokens when generating; training on them wastes capacity on predicting external text and destabilises training. Masking leaves gradients only on the model's own decisions.

> [!exam]- Multiple choice (select all that apply): Which findings about training search agents with RL were reported?
> **Key points:** (a), (c), (e).
>
> (a) GRPO converges faster than PPO but its reward can collapse in long runs. (b) A reasoning-specialised backbone trains better than a general-purpose one. (c) Adding a format reward helps, especially for base models. (d) Rewarding retrieval of the gold answer improves test performance. (e) A model trained with BM25 still works well with a stronger retriever at inference.
>
> **Answer: (a), (c), (e).** (b) is reversed: the reasoning model barely learns to search and collapses with GRPO. (d) is reversed: the intermediate retrieval reward raises training reward but lowers test performance.

> [!exam]- Multiple choice (one answer): A search agent is trained with BM25 as its search engine. Compared with one trained with a dense retriever, what behaviour is expected?
> **Key points:** (b); BM25's poorer precision makes the agent a verbose searcher.
>
> (a) It stops searching and answers from parametric memory. (b) It issues more queries per question to make up for low precision. (c) It issues fewer, more precise queries. (d) It cannot be used with any other retriever at inference.
>
> **Answer: (b).** (a) describes training with random noise, (c) the dense retriever, and (d) is false because search strategies transfer across retrievers.

> [!exam]- Multiple choice (one answer): In the data-size experiments, roughly how many training questions are needed before stable search behaviour emerges?
> **Key points:** (c); 1 gives none or collapse, 10 is unstable, about 100 is stable.
>
> (a) 1. (b) 10. (c) About 100. (d) At least 10,000.
>
> **Answer: (c).** With one question there is no search behaviour (PPO) or collapse (GRPO); with ten, training is unstable for lack of diversity; from about 100 search behaviour is stable, with more data mainly helping multi-hop and out-of-domain questions. Pure reasoning RL can work with far less data, because a search agent must also learn to use a tool.

## Flashcards

> [!card]- Name the four problems of an LLM that answers from its parameters alone.
> Long tail, staleness, verification (hallucination), cost.

> [!card]- What two things does an external datastore offer a language model?
> Updates without retraining, and answers that cite checkable text.

> [!card]- Define retrieval-augmented generation in one line.
> A language model that uses an external datastore at test time: $y \sim p_\theta(\cdot \mid x, \mathcal{R}(x))$.

> [!card]- Why does modern RAG combine dense and sparse retrieval?
> Dense captures meaning but misses exact terms; BM25 handles exact matches.

> [!card]- What step follows hybrid retrieval in a modern RAG pipeline?
> Reranking the candidates with a cross-encoder.

> [!card]- What is the "lost in the middle" effect?
> Models use the start and end of the context well and largely ignore the middle.

> [!card]- Which hurts an LLM more in its context: unrelated filler or passages similar to the question that don't answer it?
> Similar but non-answering passages (distractors).

> [!card]- With large context windows, where does the RAG bottleneck move?
> From fitting passages into the context to filtering them.

> [!card]- What assumption of standard RAG breaks on multi-hop questions?
> That the answer is contained in the retrieved documents.

> [!card]- Who decides when to search in standard RAG?
> A prompt engineer, by design.

> [!card]- What are the two families of fixes for multi-hop questions?
> Adaptive retrieval (route by complexity) and iterative or agentic retrieval.

> [!card]- Why does retrieving again as the text grows help (in-context RALM)?
> New passages, retrieved for the text so far, explain what comes next.

> [!card]- Which stage dominates the cost of a RAG system per query?
> Generation, the LLM call; agentic loops multiply it.

> [!card]- How does Self-RAG learn when to retrieve?
> By supervised training on labels from a critic model, emitting a retrieve token.

> [!card]- How does SEARCH-R1 learn when to retrieve?
> By RL from an outcome reward only, writing `<search>` when useful.

> [!card]- What are three ways to get a reason-search-answer loop?
> Prompt it (ReAct), imitate it (SFT), learn it from outcomes (RL).

> [!card]- Why is SFT a poor fit for training search agents?
> It needs costly labelled search trajectories and is capped by their quality.

> [!card]- SFT teaches the syntax of calling a search engine. What does RL teach?
> Its utility: when to search, when to reformulate, what is relevant.

> [!card]- In the search-agent MDP, what is the state?
> The prompt, all previous reasoning tokens and all retrieved passages.

> [!card]- In the search-agent MDP, which part of the transition does the model not control?
> The passages the search engine appends after a search.

> [!card]- What reward does SEARCH-R1 use?
> Binary exact match of the final answer with the gold answer.

> [!card]- What does adding a baseline do to a policy gradient?
> Reduces variance without biasing it.

> [!card]- What emerged in R1-Zero from outcome rewards alone?
> Chain-of-thought reasoning, self-correction and longer responses with higher accuracy.

> [!card]- Why does DeepSeek-R1 start with cold-start SFT before RL?
> R1-Zero's outputs were badly formatted; it teaches a readable format and prevents early divergence.

> [!card]- What does rejection-sampling SFT do in the DeepSeek-R1 pipeline?
> Collects good RL rollouts and distils them back by supervised training.

> [!card]- What limitation of DeepSeek-R1 motivates SEARCH-R1?
> It reasons only from parametric memory, so it hallucinates missing or outdated facts.

> [!card]- Which ReAct parts do SEARCH-R1's `<think>`, `<search>` and `<information>` tags correspond to?
> Thought, Action, Observation.

> [!card]- What does the KL term in the SEARCH-R1 objective prevent?
> The policy drifting so far from the frozen reference that it forgets how to write.

> [!card]- Why does SEARCH-R1 mask retrieved tokens from the loss?
> The model did not write them; training on them wastes capacity and destabilises learning.

> [!card]- Besides the policy loss, where else is retrieved-token masking applied in SEARCH-R1?
> In the KL divergence term.

> [!card]- What does SEARCH-R1's rollout do with malformed output?
> Appends "Let me rethink." and continues.

> [!card]- Why does SEARCH-R1 cap searches with a budget B?
> To prevent endless search loops while still allowing multi-hop reasoning.

> [!card]- What does SEARCH-R1's training template prescribe, and what does it leave to RL?
> Only the tag structure; reasoning content and search strategy are learned.

> [!card]- In PPO for SEARCH-R1, why can the value model judge how a search went?
> Its state input includes the retrieved passages.

> [!card]- How does GRPO compute the advantage of a rollout?
> Its reward minus the group mean, divided by the group standard deviation.

> [!card]- Why does GRPO need less memory than PPO?
> It has no value model: three model copies instead of four.

> [!card]- PPO or GRPO: which converges faster in SEARCH-R1, and which is more stable?
> GRPO converges faster; PPO is more stable.

> [!card]- Kanoulas' hypothesis for why GRPO collapses with search?
> The group mean cannot tell better reasoning from luckier evidence; it never sees the passages.

> [!card]- How does GRPO group size trade off speed and stability in SEARCH-R1?
> Larger groups converge faster but collapse; smaller are stabler and generalise better.

> [!card]- After full RL, how do base and instruct models compare in SEARCH-R1?
> Instruct starts higher, but final performance is virtually the same.

> [!card]- What happens to response length in the first phase of SEARCH-R1 training, and why?
> It drops sharply as the model sheds filler and adapts to the tag format.

> [!card]- What is the search explosion?
> The model learns more search means more reward and over-searches simple questions.

> [!card]- What caps the search explosion?
> The search budget, the KL penalty and the format reward.

> [!card]- Why does top-5 retrieval per search do worse than top-3 in SEARCH-R1 training?
> Too much noisy context; reward declines later in training.

> [!card]- Why does top-1 retrieval per search underperform in SEARCH-R1?
> Low recall: the relevant passage is often not retrieved.

> [!card]- Why does a too-large format reward weight hurt?
> The model fits the format over the content.

> [!card]- Which models gain most from a format reward?
> Base models, which lack instruction-following habits.

> [!card]- What does an intermediate retrieval reward do to training reward and test score?
> Raises training reward, lowers test score.

> [!card]- Why does the intermediate retrieval reward hurt search agents?
> It over-constrains trajectories, forcing retrievals over flexible multi-step reasoning.

> [!card]- Why does DeepSeek-R1-Distill struggle as a search-agent backbone?
> Weak instruction following: it fails to learn the `<search>` format early.

> [!card]- Why does larger backbone scale give diminishing returns for search agents?
> Search agents rely on external knowledge, so parametric capacity matters less.

> [!card]- What does a search agent trained with random-noise retrieval learn?
> To stop searching and answer from parametric memory.

> [!card]- Reverse: an agent issues many queries to make up for poor retrieval precision. Which training retriever produces this?
> BM25, the verbose searcher.

> [!card]- What practical recipe follows from cross-retriever generalisation?
> Train with exact dense retrieval; deploy with the strongest retriever available.

> [!card]- Why do search agents need more RL training data than pure reasoning?
> They must learn reasoning and tool use, interleaved.

> [!card]- In the System 1 and System 2 framing, which is RAG and which SEARCH-R1?
> RAG is fast System 1; SEARCH-R1 is slow, deliberate System 2.

> [!card]- What does the post-R1 scaling shift say performance scales with?
> Inference compute: more thinking tokens and more search calls.

> [!card]- Reverse: given a question and M knowledge agents, rank the agents by how well each would answer. What is this task called?
> Knowledge agent ranking.

> [!card]- In the knowledge-agent ecosystem, what does the user agent keep about each knowledge agent?
> A belief about its expertise.

> [!card]- How are runs in the TREC Million LLM track evaluated?
> nDCG@10 against NIST assessors' judgements.

> [!card]- When consulting experts has a cost, why isn't the best set just the individually best experts?
> Collective coverage is rewarded and redundancy penalised.

> [!card]- What is "lost in thought"?
> A reasoning model failing to use evidence already in its context after intermediate steps.

> [!card]- What does source-aware routing decide?
> From where to retrieve: context, private memory, shared memory or an external source.

> [!card]- What does trajectory-aware retrieval condition on?
> The whole trajectory: task, earlier queries, evidence, failed attempts.

> [!card]- True or false: SEARCH-R1 trains with process rewards on each search query.
> **False.** Its baseline reward is outcome-only exact match on the final answer.

> [!card]- True or false: in SEARCH-R1, PPO and GRPO reach comparable final rewards.
> **True.** GRPO is faster but can collapse; final rewards are comparable.

> [!card]- True or false: SFT on search trajectories outperformed plain RAG in the SEARCH-R1 experiments.
> **False.** SFT scored below plain RAG on average.

> [!card]- True or false: a stronger retriever at inference improves a trained search agent without retraining.
> **True.** The learned search strategy transfers across retrievers.

> [!card]- True or false: one training question is enough to induce search behaviour with RL.
> **False.** About 100 questions are needed for stable search behaviour.

> [!card]- True or false: in SEARCH-R1, the retriever learns along with the agent.
> **False.** Only the agent learns; the retriever stays fixed.

> [!card]- Multiple selection: which cap the search explosion in SEARCH-R1? (a) budget B (b) KL penalty (c) loss masking (d) format reward
> (a), (b), (d).

> [!card]- Multiple selection: which emerge in SEARCH-R1 from the outcome reward alone? (a) correct tag structure (b) query reformulation (c) self-verification (d) a learned retriever
> (a), (b), (c).

> [!card]- Multiple selection: what does GRPO give up compared with PPO in SEARCH-R1? (a) a per-token baseline (b) seeing retrieved evidence in the baseline (c) clipping (d) loss masking
> (a), (b).

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Earlier lectures:** [[AGAI-L04 - Deep RL and Intro to Deep MARL]] (REINFORCE, A2C, PPO), [[AGAI-L06a - From Deep MARL to Reasoning]] (LLM generation as RL, GRPO); Lecture 7 (reasoning, DeepSeek-R1) and Lecture 8 (memory, tools, ReAct)
- **Concepts:** [[Retrieval-Augmented Generation]], [[Agentic Search]], [[Self-RAG]], [[SEARCH-R1]], [[DeepSeek-R1]], [[ReAct]], [[Chain-of-Thought Prompting]], [[Supervised Fine-Tuning (SFT)]], [[Reinforcement Learning]], [[Markov Decision Process]], [[REINFORCE]], [[Baseline]], [[Advantage Actor-Critic (A2C)]], [[PPO]], [[GRPO]], [[Importance Sampling]], [[Generalized Advantage Estimation]], [[Reward Hacking]], [[Dense Retrieval]], [[BM25]], [[Cross-Encoder]], [[Neural Reranking]], [[Approximate Nearest Neighbor]], [[Query Expansion]], [[NDCG]], [[Maximal Marginal Relevance (MMR)]], [[Agent Memory]], [[Tool Calling]], [[Test-Time Compute Scaling]], [[Scaling Laws]], [[Large Language Models (LLM)]]
- **Source:** Agentic Artificial Intelligence, Lecture 9, Evangelos Kanoulas (UvA), "Agentic Information Retrieval: Reinforcement Learning for Reasoning and Search: DeepSeek-R1 and SEARCH-R1", guest lecture, 24 November 2026 (RAG part adapted from M. Heuss, IR1 lecture on retrieval-augmented generation, UvA, 2026)
- **Works cited:** Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", NeurIPS 2020. Liu et al., "Lost in the Middle: How Language Models Use Long Contexts" (2024). Ram et al., "In-Context Retrieval-Augmented Language Models" (2023). DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" (2025). Jin et al., "SEARCH-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning", COLM 2025. Jin et al., "An Empirical Study on Reinforcement Learning for Reasoning-Search Interleaved LLM Agents" (2025). TREC Million LLM Track (2025, 2026), trec-mllm.github.io. Das et al., "RaDeR: Reasoning-aware Dense Retrieval Models", EMNLP 2025. Whitecross and Rahimi, "RecaLLM: Addressing the Lost-in-Thought Phenomenon with Explicit In-Context Retrieval", CoLM 2026. ACL 2023 tutorial on retrieval-based language models, acl2023-retrieval-lm.github.io.
