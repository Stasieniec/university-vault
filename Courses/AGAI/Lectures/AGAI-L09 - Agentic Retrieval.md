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
> A guest lecture by Evangelos Kanoulas (UvA) on retrieval as an agent's tool. A language model that answers from its parameters misses long-tail facts, goes stale and hallucinates. Retrieval-augmented generation (RAG) helps by putting retrieved passages in the prompt, but it retrieves once, at a moment a designer fixed, so it fails on questions that need several facts combined.
>
> The fix is an agent that decides for itself when to search and what to ask. SEARCH-R1 gets this loop by reinforcement learning from one reward, a correct final answer: the DeepSeek-R1 recipe with a search engine inside the environment, plus one key trick, masking retrieved tokens out of the loss. The experiments show what matters: PPO trains more stably than GRPO, a format reward helps and a reward for retrieving the answer hurts, general-purpose base models train better than reasoning models, the search engine shapes how the agent searches, and about 100 training questions are needed. The lecture ends with agents that must rank other agents instead of documents.
>
> It feeds the final exam, whose format is not announced; there is no mock exam for it yet.

## Why a language model needs retrieval

A [[Large Language Models (LLM)|large language model]] that answers from its parameters alone has four problems:

- **Long tail:** it cannot memorise all rare (long-tail) knowledge in its parameters.
- **Staleness:** its knowledge goes out of date and is hard to update.
- **Verification:** its output is hard to interpret and check; it tends to hallucinate (state false things fluently).
- **Cost:** it is large and expensive to train and run.

An external datastore helps: it can be updated and expanded without retraining the model, and an answer can cite the retrieved text, so it can be checked.

> [!definition] Retrieval-augmented generation (RAG)
> A language model that uses an external datastore at test time. In its simplest form:
> $$y \sim p_\theta\big(\cdot \mid x, \mathcal{R}(x)\big)$$

where $x$ is the question, $\mathcal{R}(x)$ the passages a retriever returns for it, $p_\theta$ the language model and $y$ the generated answer. In Lecture 8's terms the datastore is an external long-term memory ([[Agent Memory]]) queried at answer time. Building a RAG system means answering three questions: what is the query and when do we retrieve, what do we retrieve, and how does the model use it. See [[Retrieval-Augmented Generation]].

### RAG as it is built today: retrieve, prepend, generate

Retrieval and generation are decoupled: retrieve documents, put them in the prompt, let the LLM generate. Context windows are now large enough to hold many passages, and nothing about the model changes, so this is simple, cheap, works with any model and is usually good enough.

The retrieval side is **hybrid, then rerank**. [[Dense Retrieval]] (embedding query and passages as vectors and matching by similarity) captures meaning but misses exact terms such as names, codes and acronyms. Sparse retrieval with [[BM25]] (term-matching scores) handles exact matches. So you combine both, then rerank the candidates with a [[Cross-Encoder]], a model that reads query and passage together and scores their relevance (see [[Neural Reranking]]).

### What goes wrong inside the context

**Lost in the middle** (Liu et al., 2024). Models use the beginning and end of their context well and largely ignore the middle. With 20 retrieved documents, accuracy is highest when the answer passage comes first, still high when it comes last, and when it sits in the middle it falls to about the level of answering with no documents at all.

**Distractors.** Passages that look similar to the question but do not answer it hurt more than unrelated filler. So with large windows the bottleneck moves from *fitting* passages into the context to *filtering* them.

## Static retrieval fails on multi-hop questions

Standard RAG assumes the answer is contained in the retrieved documents. Take "Which EU neighbours of Germany don't use the euro?" No single passage says this. You have to retrieve two lists (Germany's EU neighbours, the euro countries) and intersect them in working memory, with [[Chain-of-Thought Prompting|chain-of-thought]] reasoning. Single-hop RAG, one retrieval step, fails whenever the answer requires combining several facts, and on multi-hop benchmarks (HotpotQA, MultiHop-RAG) performance drops markedly compared with single-hop questions.

The underlying gap: **who decides when to search?** In RAG, a prompt engineer does. Kanoulas wants the model itself to learn it. There are two families of fixes:

1. **Adaptive retrieval:** classify how complex the question is and route simple ones through one retrieval step, complex ones through several (Adaptive-RAG, [[Self-RAG]]).
2. **Iterative or agentic retrieval:** interleave retrieval and reasoning, and let the model decide when to retrieve again ([[SEARCH-R1]], the subject of this lecture).

### Retrieving more often helps

Ram et al. (in-context retrieval-augmented language models, "in-context RALM") retrieve again every few tokens while generating. Say the model is completing "World Cup 2022 was the last with...". Retrieval on this prefix brings back a passage about the 32 teams in the 2022 tournament, and the model continues "32 teams before the increase". Retrieving again on the longer text brings back a new passage, that the 2026 World Cup expands to 48 teams, and the model can continue "to 48 in the 2026 tournament". Passages retrieved for the question match the question; passages retrieved for the text so far explain what comes next.

### But every round costs

| Stage | Cost | Note |
|---|---|---|
| Indexing (embed the corpus) | medium to high, offline | paid again on every corpus update |
| Retrieval (ANN + BM25) | low, per query | rarely the bottleneck |
| Reranking (cross-encoder) | medium, per query | often the best quality gain per unit of compute |
| Generation (LLM call) | high, per query | dominates; grows with input tokens |
| Agentic loops | highest, per query | multiply generation cost (several LLM calls) |

(ANN is [[Approximate Nearest Neighbor]] search over the dense vectors.) Better retrieval also reduces generation cost: five precise passages instead of twenty mediocre ones save input tokens and give a better answer.

### Who decides when to retrieve

| Approach | When it retrieves | How that is set |
|---|---|---|
| Standard RAG | once, before generating | fixed by design |
| In-context RALM | every few tokens | fixed schedule |
| Self-RAG | when it emits a retrieve token | supervised, labels from a critic model |
| SEARCH-R1 | when it writes `<search>` | RL, outcome reward only |

Self-RAG already masks the retrieved passages out of its training loss; SEARCH-R1 uses the same idea.

## Three ways to get a searching agent

The goal is an agent that loops: **reason** about what is unknown, **search** for the missing facts, **synthesise** the evidence, **repeat** until confident, then **answer**, with every step learned end to end by RL and no hand-coded orchestration ([[Agentic Search]]). There are three ways to get this loop:

1. **Prompt it** ([[ReAct]], Lecture 8). No training: the model follows the loop because the prompt says so.
2. **Imitate it** ([[Supervised Fine-Tuning (SFT)|supervised fine-tuning]]). Train on demonstrated reasoning-and-search trajectories.
3. **Learn it from outcomes** ([[Reinforcement Learning|reinforcement learning]]). Let the model try, and reward correct final answers.

**SFT** minimises $\mathcal{L}_{\text{SFT}} = -\log \pi_\theta(y^* \mid x)$, the negative log-probability of a teacher's demonstration $y^*$ for input $x$. It mimics the demonstrations, so its performance is capped by their quality, and for search it needs a large set of labelled "reasoning + search" paths, which is expensive and hard to scale.

**RL** maximises $\mathbb{E}_{y \sim \pi_\theta}[R(x, y)]$, the expected reward of the model's own outputs. It explores by trial and error and optimises for outcomes, so it can discover strategies nobody would think to annotate (backtracking, self-verification, re-querying). For search it only needs a **verifiable outcome reward**, such as an exact match between the final answer and the gold answer.

> [!definition] Why RL for search
> SFT teaches the **syntax** of calling a search engine. RL teaches its **utility**: when a search is worth the cost, when to reformulate, when the retrieved text is relevant. This distinction is the foundation of SEARCH-R1.

## The search agent as an MDP

To apply RL, the reasoning-search agent is described as a [[Markov Decision Process]] $(S, A, P, R, \gamma)$:

> [!definition] The reasoning-search MDP
> - **State $S$:** the prompt + all previous reasoning tokens + all passages retrieved so far.
> - **Action $A$:** the next token: a reasoning token, a `<search>` invocation, or an `<answer>`.
> - **Transition $P$:** appending a token is deterministic. After a search, the *environment* appends passages the model does not control.
> - **Reward $R$:** sparse and outcome-based: $+1$ for a correct final answer, $0$ otherwise.
> - **Discount $\gamma$:** typically 1 (episodic tasks).

This is the framing of text generation as RL from [[AGAI-L06a - From Deep MARL to Reasoning|Lecture 6]] and Lecture 7. What is new: retrieved passages enter the state, and part of the transition belongs to the search engine.

### Recap: policy gradients

Write $s_t = (x, y_{<t})$ for the question plus everything generated so far and $a_t = y_t$ for the next token. [[REINFORCE]] generates a whole output, observes its reward $R$, and makes the rewarded tokens more likely:

$$\nabla_\theta J(\theta) = \mathbb{E}_{y \sim \pi_\theta}\Big[\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t}) \cdot R\Big]$$

- $\nabla_\theta \log \pi_\theta(y_t \mid \dots)$: the direction in weight space that makes token $y_t$ more probable.
- $\cdot R$: scale it by how good the complete output was. Every token shares the credit: high $R$ pushes all tokens up, low $R$ pushes all down.

Monte Carlo returns make this high-variance. The fix is a [[Baseline]]: reinforce by the advantage $A = R - b$, how much better the output was than expected ($A > 0$: make it more likely; $A < 0$: less likely). A baseline does not bias the gradient; it only reduces variance. The question is how to get a good $b$. In [[Advantage Actor-Critic (A2C)|actor-critic (A2C)]] a learned critic $V_\phi$ supplies it. [[PPO]] also clips the ratio $\pi_\theta / \pi_{\text{old}}$ so that one update cannot move the policy too far (details below).

## DeepSeek-R1: pure RL can teach reasoning

**R1-Zero** started from a base LLM with no SFT and applied [[GRPO]] on tasks with verifiable answers (competition maths, code). Without any explicit supervision, three things emerged:

- **Chain-of-thought reasoning:** the model learned to write extended thinking before answering.
- **Self-correction:** phrases like "Wait, let me rethink that" appeared spontaneously.
- **Length scaling:** accuracy and response length grew together; the model discovered that spending more tokens yields more reward.

R1-Zero became competitive with OpenAI's o1-preview using only outcome rewards and no labelled chain-of-thought. Its outputs, though, were badly formatted and hard to read, so **[[DeepSeek-R1]]** wraps the RL in a four-stage pipeline:

1. **Cold-start SFT** on a few thousand examples: teaches a readable reasoning format before RL and prevents early divergence.
2. **Reasoning RL** (GRPO): maximise reward on maths and logic. This is where the "aha moment" emerges.
3. **Rejection-sampling SFT:** collect high-quality rollouts from the RL policy and distil them back by supervised training.
4. **Alignment RL:** tune for helpfulness and safety without degrading reasoning.

The full R1 reached parity with o1-mini and o1-preview on maths, code and reasoning benchmarks. Kanoulas' message: an open RL recipe can match closed "thinking" models, and it is reproducible.

But R1 reasons entirely from **parametric memory** (what is stored in its weights). It cannot reach anything after its training cutoff, struggles with factual precision, and hallucinates when its knowledge is incomplete. The question that leads to SEARCH-R1: can the same RL recipe teach a model *when and how to search*, as well as how to reason?

## SEARCH-R1: training the ReAct loop

ReAct runs a Thought → Action → Observation loop driven by a prompt. SEARCH-R1 (Jin et al., 2025) keeps the loop and **trains** it. Its answer has three parts: model the search engine as part of the RL environment; train with outcome-only rewards and no labelled trajectories; mask retrieved tokens so the gradients only see the policy's own decisions.

The loop is written with explicit tags: `<think>` is the Thought, `<search>` the Action, `<information>` the Observation.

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

`<think>` tokens are free reasoning and gradients flow through them. `<search>` tokens trigger live retrieval, and the model chooses when. `<information>` tokens are external content and are masked from the loss.

### Generation with a search engine

A rollout $y = (y_1, \dots, y_T)$ is built token by token from two sources:

$$y_t \sim \begin{cases} p_\theta(\cdot \mid x, y_{<t}) & \text{if the model writes } y_t \\ \mathcal{R}(\text{last query}) & \text{if } y_t \text{ is inside } \texttt{<information>} \end{cases}$$

where $x$ is the question, $p_\theta$ the LLM being trained (the policy), $\mathcal{R}$ the search engine, and $y_{<t}$ everything so far, *including retrieved passages*, so what the model writes next depends on what the search returned. The model never assigns a probability to a retrieved token; it only reads it. The paper's shorthand is $y \sim p_\theta(\cdot \mid x; \mathcal{R}) = p_\theta(\cdot \mid x) \otimes \mathcal{R}$, with $\otimes$ standing for this interleaving. So $y$ contains tokens the model wrote and tokens it did not write, which matters for the loss.

### The objective

> [!formula] SEARCH-R1 objective
> $$\max_{p_\theta}\; \mathbb{E}_{x \sim \mathcal{D},\, y \sim p_\theta(\cdot \mid x; \mathcal{R})}\big[r_\phi(x, y)\big] \;-\; \beta\, \mathbb{D}_{\text{KL}}\big[p_\theta(y \mid x; \mathcal{R}) \,\|\, p_{\text{ref}}(y \mid x; \mathcal{R})\big]$$

- $x \sim \mathcal{D}$: draw a question from the training set.
- $y \sim p_\theta(\cdot \mid x; \mathcal{R})$: let the current policy produce a rollout, searching as it goes.
- $r_\phi(x, y)$: score the rollout, 1 if the final answer exactly matches the gold answer, else 0.
- $p_{\text{ref}}$: a frozen copy of the LLM from before RL; $\mathbb{D}_{\text{KL}}$ measures how far the policy's token distributions have moved from it; $\beta$ is the price of moving.

In words: make rollouts that end in a correct answer more likely, but do not drift so far that the model forgets how to write. It is the same objective as DeepSeek-R1; only the rollout now includes $\mathcal{R}$. It can be optimised with PPO or GRPO.

### Retrieved-token loss masking

The rollout mixes model-generated tokens with retrieved passages. If gradients flow through the retrieved tokens, the model is pushed to make Wikipedia text more or less probable: it wastes capacity trying to predict content it did not write, which is useless and destabilises training. The fix is a binary indicator that drops retrieved tokens from the loss:

$$\mathcal{L}_{\text{RL}} = -\sum_{t=1}^{T} \underbrace{\mathbb{I}(y_t \in \mathcal{Y}_{\text{model}})}_{1 \text{ if model-generated, } 0 \text{ if retrieved}} \cdot \log \pi_\theta(y_t \mid x, y_{<t})$$

(Shown schematically; in the PPO and GRPO losses below the same indicator selects which tokens' terms are averaged.) The mask is also applied to the KL term. With masking, gradients flow only through the model's decisions: when and what to search, and how to synthesise what came back. In the ablation masking was the largest single gain, strongest on multi-hop questions; without it, a 3B model's training reward rose and then collapsed.

### The rollout loop

Training uses a search budget $B = 4$ calls per question and the top 3 passages per call.

```pseudo
Algorithm: SEARCH-R1 rollout with a search engine
──────────────────────────────────────────────────
Input: question x, policy p_θ, search engine R, budget B
y ← ∅ ; b ← 0                          // trajectory, action count
while b < B:
    generate tokens from p_θ until a terminator: </search>, </answer> or <eos>
    if a <search> query was written:
        append <information> R(query) </information> to y
    else if an <answer> was written:
        return y
    else:                               // malformed output
        append "Let me rethink." to y
    b ← b + 1
```

The budget prevents endless search loops while still allowing multi-hop reasoning. This is the [[Tool Calling|tool-calling]] flow of Lecture 8 with a single tool, search.

### Template and reward

The system prompt prescribes only the structure:

> Answer the question. Reason inside `<think>` first. If you need external knowledge, call `<search> query </search>`; results appear in `<information>`. You can search as many times as needed. Give the final answer in `<answer>`.

The reasoning content and the search strategy are left for RL to discover. The reward is a binary exact match on the final answer, $r_\phi(x, y) = \text{EM}(a_{\text{pred}}, a_{\text{gold}}) \in \{0, 1\}$, with no process rewards on individual queries and, in the baseline version, no format penalty.

From this outcome reward alone the model learns the correct tag structure, **query reformulation** when the first search fails (rewriting the query, a relative of [[Query Expansion]] in IR), and **self-verification** through an extra retrieval step.

## PPO and GRPO with a search engine

### PPO

Training a 7B model, one batch of rollouts takes minutes on 8 GPUs while one gradient step takes seconds. REINFORCE is strictly on-policy: after one step the policy has changed, so the batch no longer represents it and must be thrown away. PPO reuses the batch with [[Importance Sampling|importance sampling]] and keeps the steps safe by clipping:

> [!formula] PPO in SEARCH-R1
> $$\mathcal{J}_{\text{PPO}}(\theta) = \mathbb{E}\Bigg[\frac{1}{\sum_t \mathbb{I}(y_t)} \sum_{t:\, \mathbb{I}(y_t)=1} \min\Big(r_t(\theta)\, A_t,\; \text{clip}\big(r_t(\theta), 1-\epsilon, 1+\epsilon\big)\, A_t\Big)\Bigg], \quad r_t(\theta) = \frac{p_\theta(y_t \mid x, y_{<t}; \mathcal{R})}{p_{\text{old}}(y_t \mid x, y_{<t}; \mathcal{R})}$$

- **The ratio $r_t$:** has the policy changed its mind about token $y_t$ since $p_{\text{old}}$, the snapshot that generated the rollout? $r_t > 1$: now more likely; $r_t < 1$: less likely.
- **The advantage $A_t$:** was this token better or worse than expected? A second LLM, the value model $V_\phi(s_t)$, reads the context so far and predicts the final reward. With the reward only at the end (and $\gamma = \lambda = 1$ in [[Generalized Advantage Estimation]]), $A_t = R - V_\phi(s_t)$, where $R$ is the exact-match score combined with the KL penalty. Because $s_t$ contains the retrieved passages, $V_\phi$ already knows whether the search went well.
- **Clip and min:** with $\epsilon = 0.2$ the ratio is held in $[0.8, 1.2]$, and the min keeps the more pessimistic term. Once a good token is 20% more likely, or a bad one 20% less likely, there is no further gain from pushing, so one batch moves the policy only a small, safe distance.
- **The mask:** average only over the tokens the model wrote.

PPO keeps four model copies in memory: the policy $\pi_\theta$, the critic $V_\phi$, the frozen reference $\pi_{\text{ref}}$ for the KL penalty, and the rollout snapshot $\pi_{\text{old}}$.

### GRPO

[[GRPO]] is PPO without the value model. For a task with a single scalar reward at the end, the group of outputs itself can serve as the baseline: sample $G$ rollouts of the same question ($G = 5$ in SEARCH-R1), score them, and normalise:

$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\{r_j\})}{\text{std}(\{r_j\})}$$

Every token of rollout $i$ gets the same advantage. The loss has the same clipped, masked form, averaged over the group, with the KL term to $p_{\text{ref}}$ written explicitly in the loss instead of folded into the reward.

**What GRPO gains:** no critic, so three model copies (about a quarter less memory), and faster early progress because there is no critic warm-up. This is what let DeepSeek train at 671B scale. **What it gives up:** the group mean is one number per question, the same for every token of a rollout, and it cannot see what was retrieved.

## What the experiments show

**Main results.** On seven question-answering datasets, in-domain and out-of-domain, with Qwen2.5 models at 7B and 3B, SEARCH-R1 beats every baseline by a wide margin on average: direct answering without retrieval, plain RAG, IRCoT, SFT, R1-style RL without search, and rejection sampling. (Outside the lecture: IRCoT interleaves retrieval with prompted chain-of-thought; the rejection-sampling baseline fine-tunes on the model's own successful trajectories.) Rejection sampling is the strongest baseline, plain RAG next; SFT and R1 without search both do worse than plain RAG. The gains hold on out-of-domain datasets too, so the method is not overfitting.

**Base against instruct.** Instruction-tuned models start with higher training reward (they already follow instructions) and converge faster, but after full RL their final training reward is virtually the same as the base models'. RL closes the gap. In the main 7B results the base model came out ahead, and base models often write better search queries, which Kanoulas attributes to their broader, less filtered world knowledge.

**PPO against GRPO.** GRPO converges faster in all four settings, since PPO's value model needs warm-up steps. But GRPO's reward collapses after many steps and PPO's does not. Final rewards are comparable, so PPO is preferred for stability; the follow-up study credits PPO's "lower variance and more stable policy updates". Kanoulas adds a hypothesis, explicitly his own interpretation: rollouts of the same question write different queries and get back very different evidence. GRPO compares them only by final reward, so a higher reward may mean better reasoning or just luckier evidence, and the group mean, which never sees the passages, cannot tell the two apart. PPO's $V_\phi(s_t)$ reads the retrieved passages, so its baseline already accounts for how the search went.

**GRPO group size.** With 5 rollouts per group training converges fastest and reaches the highest training reward, then collapses; with 3 it is in between; with 1 (plain REINFORCE) it is slowest but stable and generalises best out of domain. Larger groups converge faster but risk collapse; smaller ones are stabler and generalise better.

**Two training phases.** In the first ~100 steps response length drops sharply: the model sheds filler tokens and adapts to the tag format, and reward rises a little. After that, length grows with reward and the model calls the search engine more often: more evidence, higher accuracy.

**Search explosion.** The model discovers that more search means more reward, and left unconstrained it over-searches simple questions. Three things cap it: the budget $B$, the KL penalty $\beta$, and the format reward.

**How many passages per search.** Top-1 trains stably but has low recall: the relevant passage is often missed. Top-5 converges fastest early, then reward declines, because the context fills with noise (the distractor problem again). Top-3 balances precision and recall, stays stable and does best on the test sets.

> [!example] Case study: "Curious is a women's fragrance by a singer born in what city and state?" (answer: McComb, Mississippi)
> R1 without search reasons "The singer is Beyoncé, born in Houston, Texas" and answers Houston: it confidently hallucinates the wrong singer from parametric memory. SEARCH-R1 searches "Curious fragrance" and learns it is by Britney Spears, searches "Britney Spears birthplace" and gets McComb, Mississippi, then makes a third search to verify the location before answering correctly.

## The design study: what moves the needle

A follow-up study (Jin et al., 2025, an empirical study of RL for reasoning-search agents) asks three open questions: reward design, the backbone LLM, and the search engine, with Qwen2.5 from 3B to 32B, PPO and GRPO, and four search engines. It also varies the amount of training data.

### Reward design

The **format reward** gives partial credit for following the tag structure:

$$r_\phi(x, y) = \begin{cases} 1 & \text{correct answer, correct format} \\ 1 - \lambda_f & \text{correct answer, wrong format} \\ \lambda_f & \text{wrong answer, correct format} \\ 0 & \text{wrong answer, wrong format} \end{cases}$$

A larger $\lambda_f$ speeds up convergence, by steering the model to emit well-formed `<search>` tags early. The final score peaks at a middle value (about 0.4 for 7B, 0.2 for 3B and 14B): too large and the model fits format over content, a mild case of [[Reward Hacking]] (optimising the proxy instead of the goal). The format reward helps base models most, which lack instruction-following habits: a large gain at 3B, almost none at 7B.

The **intermediate retrieval reward** adds a bonus $\lambda_r$ when the answer is wrong but the format correct and the retrieved documents contain the gold answer (as a substring). The case "wrong answer, correct format" splits into $\lambda_f + \lambda_r$ if the answer was in the retrieval and $\lambda_f$ if not. A larger $\lambda_r$ gives a *higher training reward* but a *lower final score*: it degrades performance in almost all settings. Why: the outcome reward already gives enough signal for good search behaviour, and rewarding retrieval over-constrains the trajectory, pushing the agent towards forced retrievals instead of flexible multi-step reasoning. The study's rule: outcome plus format reward, and skip intermediate rewards.

### The backbone LLM

A **reasoning-specialised** model (DeepSeek-R1-Distill) trains worse than a **general-purpose** one (Qwen2.5). Its weak instruction following means it does not learn the `<search>` format early, so it barely issues search calls. With GRPO it collapses completely; with PPO it recovers slowly. The reason GRPO fails here: without early positive rewards from search rollouts, every rollout in a group scores 0, each equals the group mean, and the advantage carries no learning signal, so the policy spirals. PPO's value function provides stability even before the model has learned to search. Bottom line: start RL search training from a general-purpose base model.

**Scale** (3B to 32B) helps: training reward and test accuracy rise with size, with diminishing returns. A search agent leans on external knowledge, which reduces its dependence on parametric capacity.

### The search engine

Training with different search engines gives the agent different habits:

- **Random noise:** the agent learns retrieval is useless, stops searching and falls back on parametric memory.
- **BM25 (sparse):** the agent becomes a *verbose searcher*, issuing many queries to make up for poor precision.
- **E5 (dense):** the agent becomes an *efficient searcher*, with few, precise queries, the best training reward and the best final performance. Exact dense search beats approximate (HNSW) search, which trades some accuracy for speed.

> [!example] Case study: "Which Hells Angel member stabbed an attendant at the 1969 Altamont concert?" (answer: Alan Passaro)
> Trained with random noise, the agent does not search and hallucinates "Manson". With BM25 it makes three attempts, keeps retrieving irrelevant Rolling Stones pages, gives up and answers wrongly. With E5, one targeted query retrieves the article on the death of Meredith Hunter and it answers correctly at once.

Kanoulas' lesson: the retriever is part of the agent's cognitive loop, and even a well-trained policy can be neutralised by a weak one.

At **inference** the picture is kinder: cross-retriever generalisation is strong. A model trained with BM25 still works well with E5 or Google Search, because the search *strategy* transfers, and swapping in a stronger retriever at inference gives a large boost without retraining. Practical recipe: train with exact dense retrieval, deploy with the strongest retriever available.

### Training data

With the 3B model and PPO or GRPO:

| Training questions | Result |
|---|---|
| 1 | no search behaviour (PPO) or total collapse (GRPO) |
| 10 | unstable: too little diversity |
| 100 | stable search behaviour; good on simple QA |
| 1,000 | strong multi-hop; better out-of-domain |
| 10,000 | best overall; diminishing returns on simple QA |

This contrasts with RL for pure reasoning, where recent work finds extremely small datasets can be enough. A search agent must learn to reason *and* to use an external tool, interleaved, and that takes more data.

## When to use RAG and when agentic search

Kanoulas frames the two as System 1 and System 2 (fast intuitive thinking against slow deliberate thinking). A standard LLM with RAG is fast (one pass), cheap and intuitive, and its typical error is hallucination; SEARCH-R1 is slow, expensive and deliberate, searches over many turns and corrects itself. In deployment a lightweight router model can send factual lookups to RAG and complex research questions to the search agent; neither replaces the other.

| | Traditional RAG | Agentic search (RL) |
|---|---|---|
| Retrieval logic | fixed hops, set by prompt | learned policy |
| Query | the input, verbatim | reasoned, dynamic |
| Multi-hop | hard-coded loops | emergent, adaptive |
| Error correction | none or hard-coded | emergent self-correction |
| Backbone | instruct LLM | RL-tuned base LLM |
| Retriever coupling | tight, tuned together | robust across retrievers |
| Training data | large labelled corpus | about 100+ QA pairs |

RAG fits low-latency factoid lookup, well-defined single-hop questions and cost-sensitive applications. Agentic search fits multi-hop reasoning, medical, legal and technical domains, and anywhere accuracy matters more than latency.

This is part of a wider **scaling shift**. Before R1, performance scaled with training compute and data; after R1, it also scales with *inference* compute, more thinking tokens and more search calls ([[Test-Time Compute Scaling]]; compare [[Scaling Laws]]). The bottleneck moves from scarce training data to the inference compute budget.

## From ranking documents to ranking agents

So far: one agent, one search engine, one corpus. Kanoulas sees an ecosystem coming: many **knowledge agents**, each with its own knowledge base, retriever and LLM, and a **user agent** that answers a question by consulting them. The retrieval question changes from *which documents to read* to **which agents to ask**.

```mermaid
flowchart LR
  U((user)) <-->|question, answer, feedback| UA["user agent: beliefs about each agent's expertise"]
  UA <-->|query, cost, latency| K1[knowledge agent 1] <--> KB1[(KB 1)]
  UA <--> K2[knowledge agent 2] <--> KB2[(KB 2)]
  UA <--> KM[knowledge agent M] <--> KBM[(KB M)]
```

The user agent keeps a belief about each knowledge agent's expertise and decides whom to consult, at what cost and latency. This makes a new ranking problem, **knowledge agent ranking**: given a question and $M$ knowledge agents, rank the agents by how well each would answer.

The **TREC Million LLM track** (2025, 2026) studies it, with retriever-plus-LLM pairs as the agents. In 2026 there are 150 experts, each with its own index and retriever over one domain of English Wikipedia, and one shared generator that answers only from the retrieved evidence and otherwise says "I don't know". Systems get a discovery set of questions with every expert's answer but no gold answers, and a small development set where each expert's answer has a graded label (0, 1 or 2). For a new question they must rank the 150 experts by how well each will answer; runs are scored by [[NDCG|nDCG@10]] against judgements by NIST assessors.

The 2026 setup leaves three things open, proposed for 2027 (guidelines not final): experts with different generators; experts that cost something to consult, so a system submits a ranking plus a cutoff; and judging experts as a complementary set instead of one at a time. With costs, the question becomes whom to consult, in what order, and when to stop: every expert above the cutoff is paid for, and the best experts individually need not form the best set, since collective coverage is rewarded and redundancy penalised. (Outside the lecture: this is the same concern as diversity in document ranking, compare [[Maximal Marginal Relevance (MMR)]].)

## Where search agents and retrievers go next

For search agents, the directions are: from question-answering agents to **deep-research agents** with longer horizons (plan, search, verify, refine); more **efficient, adaptive search policies** that know when to search and when to stop; **other tools** besides search (code and more, general tool-use RL); better **evidence handling**, distilling, aggregating and structuring evidence before answering instead of retrieving more; **beyond text**, to multimodal search; and better **training infrastructure** (stability, credit assignment, scalable rollouts, structured exploration for long-horizon agent RL).

For retrieval itself (after N. Rahimi, UMass Amherst): in SEARCH-R1 the agent learns but the retriever does not. The LLM decides when to search and writes the query; the retriever matches that single query to passages and never sees the agent's reasoning state, uncertainty or history. Two directions follow.

**Retrievers that reason with the agent.** Trajectory-aware retrieval conditions on the whole trajectory (task, earlier queries, evidence, failed attempts). Retrieval from long-term memory decides what to store, when to update and when to recall, and retrieves prior strategies, failures and preferences as well as facts. Relevance reasoning extends to tables, knowledge graphs, code and images. Proactive retrieval flags weak or repeated queries, suggests better ones and asks for clarification. Reasoning-aware dense retrievers (RaDeR) are a first step.

**Retrieval as a capability of the agent.** Even with the evidence in its context, a reasoning model can fail to use it after generating intermediate steps ("lost in thought", compare context rot from Lecture 8). Trajectory grounding asks whether the queries follow from the preceding reasoning and whether the reasoning after retrieval is supported by what was retrieved. Source-aware routing decides from *where* to retrieve as well as when: the context, private memory, shared memory or an external source. Routing is the same question as in the ecosystem: whom to ask.

SEARCH-R1 has one search engine and learns when to search and what to ask under a budget of $B$ calls. In the ecosystem there are many knowledge agents, each with a cost, and the user agent must also decide whom to ask and when to stop paying. Kanoulas closes on an open question: can that selection policy be learned from outcome rewards, the way SEARCH-R1 learned to search?

## What to be able to answer

- The four problems of a parametric-only LLM, what a datastore adds, and the RAG formula.
- Why static RAG fails on multi-hop questions; lost in the middle and distractors; who decides when to retrieve in RAG, in-context RALM, Self-RAG and SEARCH-R1.
- Prompting against SFT against RL for a search agent; syntax against utility.
- The MDP of a search agent, the SEARCH-R1 objective, and why retrieved tokens are masked.
- The rollout loop, the template and the exact-match reward, and what emerges from it.
- How PPO and GRPO compute advantages, and why GRPO is faster but less stable with search.
- The design study: format and retrieval rewards, backbones, search engines, data size.
- DeepSeek-R1's pipeline and how SEARCH-R1 extends it.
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
- **Works cited:** P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", NeurIPS 2020. N. F. Liu et al., "Lost in the Middle: How Language Models Use Long Contexts" (2024). O. Ram et al., "In-Context Retrieval-Augmented Language Models" (2023). DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" (2025). B. Jin et al., "Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning", COLM 2025. B. Jin et al., "An Empirical Study on Reinforcement Learning for Reasoning-Search Interleaved LLM Agents" (2025). TREC Million LLM Track (2025, 2026), trec-mllm.github.io. Das et al., "RaDeR: Reasoning-aware Dense Retrieval Models", EMNLP 2025. Whitecross and Rahimi, "RecaLLM: Addressing the Lost-in-Thought Phenomenon with Explicit In-Context Retrieval", CoLM 2026. ACL 2023 tutorial on retrieval-based language models, acl2023-retrieval-lm.github.io.
