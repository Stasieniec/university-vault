---
type: lecture
course: 5204AGAI6Y
week: 4
lecture: 7
date: 2026-11-17
book_sections: []
topics:
  - "[[Chain-of-Thought Prompting]]"
  - "[[In-Context Learning]]"
  - "[[Scaling Laws]]"
  - "[[Test-Time Compute Scaling]]"
  - "[[Self-Refine]]"
  - "[[Self-Consistency]]"
  - "[[Tree of Thoughts]]"
  - "[[Supervised Fine-Tuning (SFT)]]"
  - "[[DeepSeek-R1]]"
  - "[[GRPO]]"
status: draft
---

# AGAI-L07b: Reasoning in LLMs

> [!abstract] In short
> Fernando Santos's part of Lecture 7 asks how to make an LLM reason, and why everyone is trying. Reasoning here means the model writes thoughts or steps before its final answer: more tokens, but a better answer. Scaling laws show that bigger models, more data and more training compute improve a model predictably but with diminishing returns, so the field started spending compute at inference time instead, and that scales too.
>
> There are two places to add reasoning. **At inference time**, without touching the weights: chain-of-thought prompting (few-shot and zero-shot), plan-and-solve, self-refine, self-consistency, best-of-N and tree of thoughts, which differ mainly in how many LLM calls they spend and how they pick the answer. **At training time**, by changing the weights: supervised fine-tuning on reasoning examples (for instance written by a larger "teacher" model), or reinforcement learning, as in OpenAI's o1 and DeepSeek-R1, which treats the LLM as a policy over tokens and trains it with GRPO.
>
> Feeds the final exam (format not announced, no mock yet). Lab 3 practised the prompting techniques on a text version of the Coin Game.

## What reasoning means for an LLM

For this lecture, an LLM reasons when it **generates thoughts (or steps) before reaching the final answer**. The running example is the bat-and-ball question:

> A bat and a ball cost €1.10 together. The bat costs €1 more than the ball. How much does the ball cost?

A **direct answer** gives only the result ("The ball costs €0.05"). An **answer with reasoning** writes the working first: let $x$ be the ball's price, so $x + (x + 1) = 1.10$, $2x = 0.10$, $x = €0.05$. The trade-off is the whole lecture in one line: reasoning costs **more tokens**, and buys a **higher-quality response**. (Outside the course material: this is a classic trick question from human psychology; the intuitive answer is €0.10, which would make the total €1.20.)

Why writing the steps helps: a model produces one token at a time and spends a roughly fixed amount of computation per token (see [[Chain-of-Thought Prompting]]). Asked for the answer straight away, it must produce it in one go. Asked to reason first, every step it writes becomes part of the context the next token is predicted from, so the last line of the answer can lean on all the intermediate results. In the terms of [[AGAI-L06a - From Deep MARL to Reasoning#From RL to agentic AI|Lecture 6a]], a plain LLM is "System 1 only", producing the next token without deliberation; the techniques in this lecture are ways of adding something closer to System 2.

## Why so much focus on reasoning: scaling laws hit diminishing returns

**[[Scaling Laws]]** study how increasing **model size**, **training data** and **computational resources** affects model performance (Kaplan et al., 2020). Plotted on log-log axes, test loss falls along a straight line in each of the three, which means a **power law**:

$$L(X) = \left(\frac{X}{X_c}\right)^{-\alpha_X}, \qquad X \in \{C, D, N\}$$

where:
- $L$ is the test loss of the language model (lower is better)
- $C$ is training compute, $D$ the dataset size in tokens, $N$ the number of parameters
- $X_c$ is a fitted constant and $\alpha_X$ a small fitted exponent (Kaplan's fits are all below 0.1)

Two consequences:

- **Predictable improvement.** Bigger models, more data and more compute reliably lower the loss, so you can forecast what the next, larger model will do.
- **Diminishing marginal returns.** With a small exponent, each fixed improvement costs a multiple of the previous one. A worked illustration (not from the lecture): with $\alpha = 0.05$, ten times more compute multiplies the loss by $10^{-0.05} \approx 0.89$, an 11% drop; the next 11% drop needs ten times more again.

So making models ever larger becomes very expensive. The lecture's question: **could we get more performance by allocating some compute to inference instead?**

### Signs that inference-time compute helps

The first sign was **[[In-Context Learning|in-context learning]]** (Brown et al., "Language Models are Few-Shot Learners", NeurIPS 2020, the GPT-3 paper): a sufficiently large LLM learns a new task simply by receiving instructions or a **few** examples in its input, with no change to its weights. Performance can be improved at inference time just by what goes into the prompt.

The stronger sign is that **scaling laws hold at inference time too** ([[Test-Time Compute Scaling]]). Snell et al. (2024), "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters", show that giving an LLM **additional computation at test time** yields better responses. Their plot of accuracy on the MATH benchmark (competition maths problems) against the generation budget (how many samples or revisions the model may produce, doubling along the axis) shows:

- accuracy climbs steadily as the budget doubles, for every method;
- choosing among samples with a **verifier** (best-of-N) beats a plain **majority vote** at every budget;
- a **compute-optimal** strategy beats spending the whole budget on independent parallel samples, and the gap grows with the budget.

(Outside the course material: "compute-optimal" means choosing per question how to split the budget between revising one answer and sampling many, based on how hard the question looks. On easy and medium questions, a small model with extra test-time compute can beat a much larger one; on the hardest, more pretraining still wins.)

### Train-time and test-time compute

This gives two budgets to spend:

- **Train-time compute:** a better model through more (or better) training.
- **Test-time compute** (or inference-time compute): a better answer through more computation when the question is asked, such as thinking longer, sampling more, or searching.

Two mainstream systems use both. OpenAI's **o1** (September 2024) is trained with reinforcement learning to produce a long internal chain of thought before answering; OpenAI reports that its performance "consistently improves with more reinforcement learning (train-time compute) and with more time spent thinking (test-time compute)". **[[DeepSeek-R1]]** (Guo et al., *Nature*, September 2025) does the same openly. Its authors write that the key to unlocking reasoning lies in **hard reasoning questions, a reliable verifier and sufficient computational resources for RL**, and that sophisticated reasoning behaviours, such as **self-verification and reflection**, seemed to **emerge organically** during the RL process.

## How to enable or improve reasoning

The methods split by when they act:

- **Inference time** (prompting and combining answers, weights frozen): chain-of-thought few-shot, chain-of-thought zero-shot, plan-and-solve, self-refine, self-consistency, best-of-N, tree of thoughts.
- **Training time** (weights change): supervised fine-tuning, reinforcement learning.

For each inference-time method, ask: **how many LLM calls does it take?** Calls are the cost. Each section below answers that question.

## Inference time: prompting a single chain

### Few-shot chain-of-thought

**[[Chain-of-Thought Prompting|Chain-of-thought (CoT) prompting]]** (Wei et al., NeurIPS 2022) is a technique that improves the ability of LLMs to solve complex reasoning problems. How: add a **few demonstrations of reasoning steps** to the prompt, an idea inspired by the few-shot prompting of Brown et al. (2020). The model imitates the format and writes its own steps for the new question.

> [!example] Few-shot CoT (Wei et al.)
> **Prompt:** "Q: Roger has 5 tennis balls. He buys 2 more cans of tennis balls. Each can has 3 tennis balls. How many tennis balls does he have now? A: Roger started with 5 balls. 2 cans of 3 tennis balls each is 6 tennis balls. 5 + 6 = 11. The answer is 11. Q: The cafeteria had 23 apples. If they used 20 to make lunch and bought 6 more, how many apples do they have?"
> **Model output:** "A: The cafeteria had 23 apples originally. They used 20 to make lunch. So they had 23 - 20 = 3. They bought 6 more apples, so they have 3 + 6 = 9. The answer is 9."

**LLM calls: 1.** The cost is a longer prompt (the demonstrations) and a longer answer, plus the human effort of writing good demonstrations.

### Zero-shot chain-of-thought

Do we need to spend time providing examples? Perhaps not. Kojima et al. ("Large language models are zero-shot reasoners", NeurIPS 2022) found that LLMs perform significantly better on reasoning tasks simply by adding **"Let's think step by step."**, with no examples. Their method runs in two stages:

1. **Generate the reasoning:** the question followed by "Let's think step by step."
2. **Extract the final answer:** the question, the generated reasoning and "The answer is" are fed back, so the model states the answer in a form that can be read off.

**LLM calls: 2** in the two-stage form. If the prompt instead asks for the reasoning and then the answer on a fixed last line, as Lab 3's zero-shot CoT prompt does, it is 1 call.

### Plan-and-solve

Zero-shot CoT has a limitation: simply asking an LLM to think step by step **does not guarantee that it will organise its reasoning correctly**. Its errors fall into three kinds: **calculation errors**, **skipped steps** and **misunderstanding** the question.

**Plan-and-solve** (Wang, Lei et al., ACL 2023) fixes the organisation. Instead of asking directly for step-by-step reasoning:

1. first ask the LLM to **develop a plan** (split the task into subtasks);
2. then ask it to **execute that plan**.

**LLM calls: 1 or 2.** Wang et al. put both instructions in one prompt (roughly "Let's first understand the problem and devise a plan to solve it. Then, let's carry out the plan and solve the problem step by step."), plus Kojima's answer-extraction step; Lab 3 counts it as 1 call. A harness can also ask for the plan in one call and execute it in a second, which lets you check the plan in between.

### Self-refine

Perhaps the first answer is not the best. **[[Self-Refine]]** (Madaan et al., NeurIPS 2023) uses **the same LLM** to improve its own answer:

1. Generate an initial answer.
2. Ask the LLM to provide **feedback** on the initial answer.
3. Ask the LLM to **improve** the answer using that feedback.
4. Repeat steps 2 and 3 until a **stopping condition** is reached (a fixed number of rounds, or the feedback finds nothing left to fix).

**LLM calls: $1 + 2R$** for $R$ rounds of feedback and refinement, when feedback and refinement are separate calls; the number is not known in advance if the loop stops on the feedback. Lab 3's version merges them ("check and correct your answer"), so one round is 2 calls in total. No training and no external reward are involved: the model is generator, critic and editor. The obvious weakness (an observation, not from the lecture): a model that cannot spot its own error will happily approve it.

## Inference time: many chains, then choose

### Self-consistency

The idea: **if several different reasoning paths independently arrive at the same answer, that answer is more likely to be correct.** So **[[Self-Consistency]]** (Wang, Xuezhi et al., ICLR 2023) generates multiple diverse reasoning paths and selects the most frequent final answer:

1. **Sample** multiple reasoning processes (CoT answers, sampled with randomness so they differ).
2. **Aggregate** them based on the final answer, ignoring how each got there.
3. **Return the most common answer** (majority vote).

$$\hat{a} = \arg\max_{a} \sum_{i=1}^{K} \mathbb{1}[a_i = a]$$

where $a_i$ is the final answer of the $i$-th of $K$ sampled reasoning paths and $\mathbb{1}[\cdot]$ is 1 when its condition holds and 0 otherwise.

> [!example] Self-consistency on the bat and ball (worked here)
> Five sampled chains end in €0.05, €0.10, €0.05, €0.05, €0.10. The vote returns €0.05 (three votes against two). One wrong chain would have been returned by a single CoT call that happened to take the intuitive shortcut.

**LLM calls: K**, one per sampled path; the vote is ordinary code. It needs answers that can be compared for equality (a number, a choice, a plan), so it fits maths and planning better than free-form text.

### Best-of-N

Best-of-N has the same flavour as self-consistency: **generate multiple alternatives**. The difference is the selection: **evaluate the alternatives and choose the best answer**, instead of the most common one.

1. **Sample** multiple ($N$) reasoning processes.
2. **Score** the generated outputs with a **reward model** (a **verifier**).
3. **Choose** the best answer based on the scores.

$$\hat{y} = y_{i^*}, \qquad i^* = \arg\max_{i} \, r(x, y_i)$$

where $x$ is the question, $y_i$ the $i$-th of $N$ sampled responses and $r$ the verifier's score.

**LLM calls: N** generations, plus **N verifier calls** (the reward model is itself a model that has to read each response). The result is capped by the quality of the verifier, which is why the DeepSeek-R1 authors list a reliable verifier as a key ingredient. In exchange, a verifier can pick a correct minority answer that a majority vote would lose.

## Inference time: search over thoughts

### Tree of thoughts

Self-consistency and best-of-N only judge **finished** answers. **[[Tree of Thoughts]]** (Yao et al., NeurIPS 2023) is a new class of method that **explores the reasoning paths directly** and **evaluates intermediate steps**:

- The LLM generates **several possible next steps** (thoughts) from the current partial solution.
- It **evaluates these alternatives**, and the evaluator is also the LLM.
- It **selects promising branches** to continue.
- It can **backtrack** if a branch does not lead to a solution.

The four prompting styles side by side:

```
 IO prompting     CoT          CoT-SC                 ToT
   input         input          input                input
     |             |          /   |   \            /   |    \
     |            [ ]       [ ]  [ ]  [ ]        [+]  [++]  [x]
     |             :         :    :    :              /   \
     |            [ ]       [ ]  [ ]  [ ]          [x]    [++]
     |             |         \    |    /                    |
   output        output    majority vote                 [++]
                             -> output                     |
                                                         output
 [ ] thought   [+] promising   [++] chosen path   [x] pruned
```

IO prompting maps input to output in one step; CoT adds one chain of thoughts; self-consistency with CoT runs several chains independently and votes at the end; ToT branches at every step, scores the partial chains, prunes the bad ones and follows the good ones down to the output.

"Any similar approach we have learned before?" Yes: tree search in games. In AlphaGo's [[Monte Carlo Tree Search (MCTS)|guided MCTS]] ([[AGAI-L06a - From Deep MARL to Reasoning#AlphaGo: search guided by two networks|Lecture 6a]]), a policy network proposes promising moves and a value network scores new positions. In ToT, the LLM as generator plays the policy network's role (proposing next thoughts) and the LLM as evaluator plays the value network's (scoring partial solutions). This mapping is worked here, not given in the lecture. ToT is the clearest case of adding System 2 search on top of a System 1 model. (Outside the course material: Yao et al. search breadth-first, keeping the best few states at each step, or depth-first, following the best thought and backtracking from dead ends; pseudocode is in [[Tree of Thoughts]].)

**LLM calls: many, and it depends on the search.** Worked here: keeping $b$ states with $k$ proposals each over $T$ steps, breadth-first ToT makes about $bk$ generation and $bk$ evaluation calls per step, on the order of $2bkT$ in total. Backtracking adds more.

### The inference-time methods compared

| Method | Idea | Picks the answer by | LLM calls |
|---|---|---|---|
| Few-shot CoT | worked examples with steps | the one chain | 1 |
| Zero-shot CoT | "Let's think step by step" | the one chain | 2 (1 if merged) |
| Plan-and-solve | plan first, then execute | the one chain | 1 or 2 |
| Self-refine | feedback, then improve, repeat | last revision | $1 + 2R$ |
| Self-consistency | $K$ diverse chains | majority vote | $K$ |
| Best-of-N | $N$ chains | verifier score | $N$ + verifier |
| Tree of thoughts | branch and score each step | search | many |

Lab 3 compared these on a text version of the Coin Game (one agent in a house of nine rooms, collecting its red coin), by success rate, calls and tokens. Planning a route there is **stateful planning**, quite challenging for an LLM.

## Training time: changing the weights

### Supervised fine-tuning on reasoning examples

**[[Supervised Fine-Tuning (SFT)]]** to improve reasoning changes the model's parameters based on **high-quality reasoning examples with step-by-step explanations**: questions paired with worked solutions, trained with the usual next-token loss. Where do those examples come from?

- **Human-annotated data**, which is costly.
- **Larger LLMs.** Ho et al. ("Large language models are reasoning teachers", ACL 2023) prompt a **large teacher** model with **zero-shot CoT** on a set of questions, collect its **reasoning samples**, and **fine-tune a small student** on them.

```mermaid
flowchart LR
  Q[questions] -->|prompt| T[large teacher]
  T -->|zero-shot CoT| R[reasoning samples]
  R -->|fine-tuning| S[small student]
```

The student learns to reason the way the teacher does, at a fraction of the size, a form of knowledge distillation. (Outside the course material: Ho et al. keep only the samples whose final answer matches the known correct answer, and sampling several different reasoning chains per question from the teacher helps the student further.) The limit is plain: the student imitates, so it can at best approach its teacher.

### Reinforcement learning

Instead of giving training examples, **let the model generate solutions, evaluate their quality with a reward system, and optimise the model to produce better solutions.** This is how o1 and DeepSeek-R1 were trained.

**DeepSeek-R1** incentivises the model to **discover** effective reasoning strategies through [[Reinforcement Learning|RL]]. Generation is framed as a **finite-horizon, episodic [[Markov Decision Process|MDP]] with sparse rewards**, the same framing as text generation as RL in [[AGAI-L06a - From Deep MARL to Reasoning#From RL to agentic AI|Lecture 6a]]:

> [!definition] DeepSeek-R1's RL formulation
> The **policy is the language model itself**, $\pi_\theta(a_t \mid s_t)$, where:
> - $\theta$: the LLM's parameters
> - $s_t$: the original question plus the tokens generated so far
> - $a_t$: the next token (the **action space is the token vocabulary**)
> - **reward**: **accuracy + format**

Reading the pieces (worked here): the next state is the current one with the chosen token appended, so transitions are deterministic. An episode is one complete response, ending at the end-of-sequence token or a length limit, so the horizon is finite. The reward arrives only once the response is finished, so it is sparse. (Outside the course material: the **accuracy reward** is a rule-based check, such as whether the final maths answer matches the reference or the code passes its tests, and the **format reward** checks that the reasoning sits between `<think>` tags before the answer. The authors avoided a learned reward model for reasoning because large-scale RL tends to exploit it, which is [[Reward Hacking|reward hacking]].)

How are the weights adjusted? With a [[Policy Gradient Methods|policy gradient]] method:

> [!definition] GRPO (Group Relative Policy Optimization)
> Similar to [[PPO]], but it **avoids the extra critic** model, which saves computation. Instead of training a separate critic (as in PPO), [[GRPO]] **estimates the relative quality of a solution by comparing it with other solutions generated for the same question.**

For each question, sample a group of $G$ responses, score each, and use its standardised score within the group as its advantage (how much better than expected it was):

$$\hat{A}_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G)}$$

where $r_i$ is the reward of the $i$-th response. Responses better than the group average become more likely, worse ones less likely; the group mean replaces the critic's value estimate as the baseline. (Outside the course material: GRPO keeps PPO's clipped update and adds a penalty for drifting too far from a reference model.)

> [!example] One GRPO group (worked here)
> Four sampled answers to one maths question get rewards 1, 0, 0, 1. Mean 0.5, standard deviation 0.5, so the advantages are +1, -1, -1, +1: the two correct chains are reinforced token by token, the two wrong ones pushed down. If all four had been correct, every advantage would be 0 and the question would teach nothing. That is one reason the authors stress **hard** reasoning questions: the model must sometimes fail on them for the comparison to carry a signal.

Nobody tells the model how to reason; only outcomes are rewarded. Behaviours that raise the chance of a correct answer, such as checking its own work and reconsidering a step, get reinforced, which is how self-verification and reflection "emerged organically". (Outside the course material: the paper's model trained by RL alone is called DeepSeek-R1-Zero, and its responses grew longer over training. The released DeepSeek-R1 adds small SFT stages around the RL, mainly for readability.)

### Other examples: Gemma 4 e4b

**Gemma 4 e4b** is a newer model with about 4.5 billion effective parameters, designed with reasoning capabilities and **configurable thinking modes**. The exact training algorithm is not disclosed. Ollama (a tool for running models locally) can switch its thinking **on and off at runtime**. Lab 3 turns it off (`think=False` in `call_llm`), so the prompting techniques are measured on a model that is not reasoning by itself.

## What is still hard

Challenges of reasoning models:

- **Reliability:** getting the correct answer **systematically**, every time, and not only on a good sample.
- **Sensitivity to the prompt:** small wording changes still change results; prompting is "still magic" (Lab 3 explores this).
- **Better rewards:** how to collect higher-quality rewards, **also at intermediate steps**. An outcome reward says only whether the final answer was right, not which step went wrong. (Outside the course material: reward models that score each step are called process reward models.)
- **Verbosity:** reasoning models are sometimes too verbose; how to balance answer quality against the number of tokens, which is the cost from the bat-and-ball example.

The next lecture continues with memory, tools, and planning and reflection for LLM agents.

## What to be able to answer

- What reasoning in an LLM is, its cost and benefit, and why writing steps helps a token-by-token generator.
- Scaling laws (power law, diminishing returns) and why they motivate test-time compute; train-time against test-time compute; o1 and DeepSeek-R1's claims.
- Each inference-time method: steps, what it fixes, how it picks the answer, how many LLM calls.
- Self-consistency against best-of-N against tree of thoughts; ToT and MCTS.
- Reasoning teachers: where SFT examples come from and the distillation pipeline.
- DeepSeek-R1's MDP (state, action, policy, reward), GRPO against PPO, and what emerged.
- The open challenges of reasoning models.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- (a) What does "reasoning" mean for an LLM, and what is its trade-off? (b) Explain what scaling laws say and why they pushed research towards test-time compute. (c) Distinguish train-time from test-time compute, with one method of each.
> **Key points:** generate thoughts or steps before the final answer; more tokens, higher-quality answer; performance improves predictably as a power law in model size, data and compute, with diminishing marginal returns; so spend compute at inference instead (in-context learning, Snell et al.: test-time scaling); train-time: better model by training (SFT, RL); test-time: better answer by more computation at inference (CoT, self-consistency, ToT); o1 improves with both.
>
> (a) An LLM reasons when it generates thoughts or intermediate steps before the final answer, as in solving the bat-and-ball question by writing $x + (x+1) = 1.10$ first. Each written step becomes context for the next token, so the model can spend more computation on the problem. The trade-off: more tokens (cost, latency) for a higher-quality response.
>
> (b) Scaling laws (Kaplan et al., 2020) study how model size, training data and training compute affect performance. Test loss falls as a power law in each, a straight line on log-log axes, so improvements are predictable. But the exponents are small, so returns diminish: each further gain needs a multiple of the previous resources, and ever larger models become very expensive. The question became whether some compute could go to inference instead. In-context learning (Brown et al., 2020) already showed that a large model improves from instructions or examples in its prompt, and Snell et al. (2024) showed that accuracy also scales with test-time compute, in some cases more effectively than scaling parameters.
>
> (c) Train-time compute buys a better model through training, for example supervised fine-tuning on reasoning examples or RL as in DeepSeek-R1. Test-time compute buys a better answer through more computation at inference with the same weights, for example chain-of-thought prompting or self-consistency. OpenAI reports o1 improves with both more RL and more thinking time.

> [!exam]- (a) Describe zero-shot chain-of-thought and how it differs from few-shot chain-of-thought. (b) What limitation of zero-shot CoT does plan-and-solve address, and how? (c) Describe self-refine and give its number of LLM calls.
> **Key points:** few-shot CoT: a few demonstrations with reasoning steps in the prompt (Wei et al.), 1 call; zero-shot CoT: "Let's think step by step", no examples, stage 1 reasoning, stage 2 answer extraction (Kojima et al.), 2 calls; limitation: does not guarantee the reasoning is organised correctly (calculation errors, skipped steps, misunderstanding); plan-and-solve: first develop a plan, then execute it; self-refine: initial answer, feedback by the same LLM, improve with the feedback, repeat until a stopping condition; $1 + 2R$ calls for $R$ rounds.
>
> (a) Few-shot CoT puts a few demonstrations of worked reasoning in the prompt and the model imitates their step-by-step format (Wei et al., 2022), in one call. Zero-shot CoT uses no examples: it appends "Let's think step by step" to the question (Kojima et al., 2022). In two stages it first generates the reasoning, then feeds the reasoning back with "The answer is" to extract the final answer, so 2 calls (1 if the prompt asks for the answer on a fixed last line).
>
> (b) Asking a model to think step by step does not guarantee it organises its reasoning correctly: it makes calculation errors, skips steps or misunderstands the question. Plan-and-solve first asks the model to develop a plan, splitting the task into subtasks, and then to execute that plan step by step, either in one prompt or as two calls.
>
> (c) Self-refine uses the same LLM to improve its answer: generate an initial answer, ask the LLM for feedback on it, ask it to improve the answer using the feedback, and repeat until a stopping condition (a round limit, or feedback with nothing left to fix). With separate feedback and refinement calls that is $1 + 2R$ calls for $R$ rounds; no training or external reward is used.

> [!exam]- (a) Describe self-consistency and best-of-N, and how many LLM calls each needs. (b) What does best-of-N need that self-consistency does not, and when can it pick a better answer? (c) How does tree of thoughts differ from both, and which method from earlier in the course does it resemble?
> **Key points:** self-consistency: sample multiple diverse reasoning paths, aggregate by final answer, return majority vote, $K$ calls; best-of-N: sample $N$, score with a reward model (verifier), pick the highest, $N$ calls plus $N$ verifier calls; best-of-N needs a verifier and its quality caps the result; can choose a correct minority answer; ToT explores reasoning paths directly, evaluating intermediate steps: generate several next steps, LLM evaluates, select promising branches, backtrack; resembles MCTS in AlphaGo (generator like policy network, evaluator like value network); many more calls.
>
> (a) Self-consistency rests on the idea that if several different reasoning paths independently reach the same answer, it is more likely correct. It samples $K$ diverse chain-of-thought answers, groups them by final answer and returns the most common one: $K$ LLM calls, with the vote done in code. Best-of-N also samples $N$ alternatives, but scores each with a reward model (verifier) and returns the highest-scoring one: $N$ generation calls plus $N$ verifier evaluations.
>
> (b) Best-of-N needs a verifier, and its answers are only as good as the verifier's judgement. In exchange it can select a correct answer that only a minority of samples reached, which a majority vote would discard, and it works for answers that cannot be compared for equality. Self-consistency needs no extra model but needs comparable final answers.
>
> (c) Both judge only finished answers. Tree of thoughts explores the reasoning paths directly and evaluates intermediate steps: the LLM proposes several possible next steps, the LLM also evaluates them, promising branches are expanded, and the search backtracks from branches that do not lead to a solution. It resembles tree search in games, AlphaGo's guided MCTS: the LLM as generator plays the policy network (proposing moves), the LLM as evaluator the value network (scoring positions). It needs many more LLM calls, depending on the breadth, depth and search strategy.

> [!exam]- (a) Formulate reasoning training in DeepSeek-R1 as an RL problem: policy, state, action, reward, and type of MDP. (b) How does GRPO differ from PPO? (c) What do the DeepSeek-R1 authors say is needed, and what emerged? (d) Give the alternative of supervised fine-tuning on reasoning examples, and where such examples can come from.
> **Key points:** policy is the LLM $\pi_\theta(a_t \mid s_t)$, $\theta$ the LLM parameters; state: question plus tokens so far; action: next token, action space = vocabulary; reward: accuracy + format; finite-horizon, episodic MDP with sparse rewards; GRPO like PPO but no separate critic, relative quality from comparing with other solutions to the same question; hard questions, reliable verifier, sufficient compute; self-verification and reflection emerged; SFT on high-quality step-by-step examples from humans (costly) or larger LLMs (large teacher with zero-shot CoT, fine-tune small student).
>
> (a) The policy is the language model itself, $\pi_\theta(a_t \mid s_t)$, with $\theta$ the LLM's parameters. The state $s_t$ is the original question plus the tokens generated so far; the action $a_t$ is the next token, so the action space is the token vocabulary. The reward combines accuracy (is the final answer correct) and format (is the response in the required format). It is a finite-horizon, episodic MDP: one response is one episode, ending with the final token. Rewards are sparse because they come only at the end.
>
> (b) PPO trains a separate critic model to estimate how good a state is, which for an LLM is another large network to train. GRPO, similar to PPO otherwise, avoids the critic: it samples several solutions to the same question and estimates each one's relative quality by comparing its reward with the others', for example the reward minus the group mean, divided by the group standard deviation. Better-than-average solutions become more likely.
>
> (c) The authors name hard reasoning questions, a reliable verifier and sufficient compute for RL. Sophisticated behaviours such as self-verification and reflection seemed to emerge organically: they were never demonstrated, only rewarded indirectly because they lead to correct answers.
>
> (d) Supervised fine-tuning changes the parameters using high-quality reasoning examples with step-by-step explanations. Human-annotated examples are costly, so larger LLMs can write them: Ho et al. prompt a large teacher with zero-shot CoT on many questions, collect its reasoning samples and fine-tune a small student on them. The student imitates its teacher, while RL lets the model discover strategies from rewards.

> [!exam]- Name the open challenges of reasoning models.
> **Key points:** reliability: correct answer systematically; sensitive to the prompt, "still magic"; collecting higher-quality rewards, also at intermediate steps; too verbose, balancing quality and number of tokens.
>
> Reasoning models are not yet reliable: they do not get the correct answer systematically. Their results are sensitive to the prompt, so prompting remains partly trial and error. Training them needs better rewards: an outcome reward only says whether the final answer is right, and rewards at intermediate steps would tell the model which step failed. Finally they are sometimes too verbose, and it is open how to balance answer quality against the number of tokens spent.

> [!exam]- Multiple choice (one answer). A self-refine loop generates an initial answer and then runs 3 rounds, each with a separate feedback call and a separate refinement call. How many LLM calls does it make? (A) 3 (B) 4 (C) 6 (D) 7
> **Key points:** D; 1 initial + 2 per round × 3.
>
> **D, 7.** One call for the initial answer plus two calls (feedback, refinement) in each of 3 rounds.

> [!exam]- Multiple choice (one answer). Which technique chooses among sampled answers with a reward model? (A) Self-consistency (B) Best-of-N (C) Zero-shot CoT (D) Plan-and-solve
> **Key points:** B; self-consistency votes, zero-shot CoT and plan-and-solve produce a single chain.
>
> **B.** Best-of-N scores each sample with a verifier and keeps the highest. Self-consistency uses a majority vote; C and D produce one chain and choose nothing.

> [!exam]- Multiple choice (select all that apply). Which of these improve reasoning at inference time, without changing the model's weights? (A) Fine-tuning a small student on a large teacher's reasoning samples (B) Self-consistency (C) Training with GRPO (D) Tree of thoughts
> **Key points:** B and D; A is supervised fine-tuning, C is reinforcement learning, both training time.
>
> **B and D.** Self-consistency and tree of thoughts only change how the model is called and how answers are chosen. A (reasoning teachers) and C (GRPO) update the weights.

> [!exam]- Multiple choice (select all that apply). Which statements about GRPO, as used for DeepSeek-R1, are true? (A) It avoids training a separate critic model (B) It judges a solution by comparing it with other solutions to the same question (C) It requires human-written reasoning traces (D) It is similar to PPO
> **Key points:** A, B and D; C is false: the RL learns from rewards on generated solutions.
>
> **A, B and D.** GRPO is PPO-like, drops the critic, and estimates relative quality within a group of solutions to the same question. It needs only rewards on the model's own generated solutions, so C is false.

> [!exam]- Multiple choice (one answer). In DeepSeek-R1's RL formulation, what is the action space? (A) The set of possible final answers (B) The token vocabulary (C) The set of reasoning strategies (D) The set of training questions
> **Key points:** B; the action is the next token.
>
> **B.** Each action is the next token, so the action space is the vocabulary; a whole response is an episode.

## Flashcards

> [!card]- What counts as reasoning in an LLM, in Fernando Santos's definition?
> Generating thoughts or steps before reaching the final answer.

> [!card]- What is the cost and the benefit of making an LLM reason?
> More tokens; a higher-quality response.

> [!card]- Why does writing intermediate steps help a model that generates one token at a time?
> Each written step becomes context for the next tokens, adding computation.

> [!card]- Which three resources do scaling laws vary?
> Model size, training data, training compute.

> [!card]- What functional form do Kaplan et al.'s scaling laws take?
> A power law: a straight line on log-log axes.

> [!card]- What is the catch of scaling laws that motivated test-time compute?
> Diminishing marginal returns: each further gain costs much more.

> [!card]- What is in-context learning (Brown et al., 2020)?
> A large LLM learns a new task from instructions or a few examples in its input.

> [!card]- What did Snell et al. (2024) show about test-time compute?
> Extra computation at test time improves answers predictably, sometimes beating larger models.

> [!card]- In Snell et al.'s results, which selection method beats majority vote?
> Best-of-N with a verifier.

> [!card]- What is the difference between train-time and test-time compute?
> Train-time buys a better model; test-time buys a better answer at inference.

> [!card]- According to OpenAI, what does o1's performance improve with?
> More RL (train-time compute) and more thinking time (test-time compute).

> [!card]- What three things do the DeepSeek-R1 authors say unlock reasoning?
> Hard reasoning questions, a reliable verifier, sufficient compute for RL.

> [!card]- Which reasoning behaviours emerged in DeepSeek-R1 during RL?
> Self-verification and reflection.

> [!card]- How does few-shot chain-of-thought prompting work?
> Add a few demonstrations of worked reasoning steps to the prompt.

> [!card]- What phrase triggers zero-shot chain-of-thought (Kojima et al.)?
> "Let's think step by step."

> [!card]- What are the two stages of zero-shot CoT?
> Generate the reasoning; then extract the final answer ("The answer is").

> [!card]- What limitation of zero-shot CoT does plan-and-solve address?
> Thinking step by step doesn't guarantee correctly organised reasoning.

> [!card]- Which three error types does plan-and-solve target?
> Calculation errors, skipped steps, misunderstanding.

> [!card]- What are the two steps of plan-and-solve?
> Develop a plan, then execute it.

> [!card]- What are the steps of self-refine?
> Initial answer, feedback by the same LLM, improve with the feedback, repeat until stopping.

> [!card]- How many LLM calls does self-refine make with $R$ rounds of separate feedback and refinement?
> $1 + 2R$.

> [!card]- Which model gives the feedback in self-refine?
> The same LLM that wrote the answer.

> [!card]- What idea is self-consistency based on?
> Answers reached by several independent reasoning paths are more likely correct.

> [!card]- How does self-consistency choose its final answer?
> Majority vote over the sampled paths' final answers.

> [!card]- How many LLM calls does self-consistency with $K$ samples make?
> $K$; the vote is done in code.

> [!card]- How does best-of-N choose its answer?
> Scores each sample with a reward model (verifier) and keeps the best.

> [!card]- What distinguishes best-of-N from self-consistency?
> Best-of-N selects by verifier score; self-consistency by frequency.

> [!card]- Why can best-of-N find a correct answer that self-consistency misses?
> A verifier can pick a correct minority answer that a vote discards.

> [!card]- What does tree of thoughts evaluate that self-consistency and best-of-N do not?
> Intermediate reasoning steps, not only finished answers.

> [!card]- What are the four steps of tree of thoughts?
> Generate several next steps, evaluate them, select promising branches, backtrack from dead ends.

> [!card]- In tree of thoughts, who evaluates the candidate thoughts?
> The LLM itself.

> [!card]- Which earlier method does tree of thoughts resemble, and how?
> AlphaGo's guided MCTS: proposer like the policy network, evaluator like the value network.

> [!card]- Which reasoning technique generally needs the most LLM calls?
> Tree of thoughts.

> [!card]- What does supervised fine-tuning for reasoning train on?
> High-quality reasoning examples with step-by-step explanations.

> [!card]- What are the two sources of reasoning examples for SFT?
> Human-annotated data (costly) and larger LLMs.

> [!card]- How does the reasoning-teachers method (Ho et al.) work?
> A large teacher answers questions with zero-shot CoT; a small student is fine-tuned on its samples.

> [!card]- How does RL improve reasoning, in place of training examples?
> The model generates solutions, a reward system scores them, the model is optimised towards better ones.

> [!card]- In DeepSeek-R1's RL formulation, what is the policy?
> The language model itself, $\pi_\theta(a_t \mid s_t)$.

> [!card]- In DeepSeek-R1's RL formulation, what is the state $s_t$?
> The original question plus the tokens generated so far.

> [!card]- In DeepSeek-R1's RL formulation, what is the action?
> The next token; the action space is the vocabulary.

> [!card]- What is DeepSeek-R1's reward made of?
> Accuracy plus format.

> [!card]- What kind of MDP is reasoning training in DeepSeek-R1?
> Finite-horizon, episodic, with sparse rewards.

> [!card]- Why are DeepSeek-R1's rewards sparse?
> The reward comes only once the whole response is finished.

> [!card]- What does GRPO drop compared with PPO, and why?
> The separate critic model, to save computation.

> [!card]- How does GRPO estimate the quality of a solution?
> By comparing its reward with other solutions to the same question.

> [!card]- Why does a GRPO group where every answer is correct teach nothing?
> All rewards equal the mean, so every advantage is zero.

> [!card]- What is special about Gemma 4 e4b's thinking?
> Configurable thinking modes that Ollama can switch on and off at runtime.

> [!card]- Name the open challenges of reasoning models.
> Reliability, prompt sensitivity, better (intermediate) rewards, verbosity.

> [!card]- What is the reward challenge for reasoning models?
> Collecting higher-quality rewards, also at intermediate steps.

> [!card]- True or false: zero-shot chain-of-thought needs worked examples in the prompt.
> **False.** It needs only "Let's think step by step"; few-shot CoT uses examples.

> [!card]- True or false: self-consistency needs a trained verifier.
> **False.** It uses a majority vote; best-of-N needs the verifier.

> [!card]- True or false: in tree of thoughts the same LLM both proposes and evaluates thoughts.
> **True.** It generates the next steps and also scores them.

> [!card]- True or false: GRPO trains a critic to estimate the value of each state.
> **False.** It compares solutions to the same question instead of training a critic.

> [!card]- True or false: in DeepSeek-R1's RL, the reward arrives after every token.
> **False.** It arrives at the end of the response, so it is sparse.

> [!card]- True or false: scaling laws predict constant returns from more parameters.
> **False.** They predict diminishing marginal returns.

> [!card]- Multiple selection: which methods sample several complete answers and then pick one? (A) Self-consistency (B) Best-of-N (C) Plan-and-solve (D) Few-shot CoT
> **A and B.** C and D produce a single chain.

> [!card]- Multiple selection: which are training-time methods for reasoning? (A) Supervised fine-tuning on teacher reasoning (B) Self-refine (C) Reinforcement learning with GRPO (D) Tree of thoughts
> **A and C.** B and D act at inference time.

> [!card]- Multiple selection: which are parts of DeepSeek-R1's reward? (A) Accuracy (B) Format (C) Response length (D) Human preference
> **A and B.** The reward is accuracy plus format.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Earlier lectures:** [[AGAI-L06a - From Deep MARL to Reasoning]] (System 1 and System 2, text generation as RL, MCTS in AlphaGo); [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] (reasoning LLMs, ReAct, planning)
- **Related:** Lab 3 (Coin House: prompting techniques, memory, tools); Annet's part of Lecture 7 (intro to decision making)
- **Concepts:** [[Chain-of-Thought Prompting]], [[In-Context Learning]], [[Scaling Laws]], [[Test-Time Compute Scaling]], [[Self-Refine]], [[Self-Consistency]], [[Tree of Thoughts]], [[Supervised Fine-Tuning (SFT)]], [[DeepSeek-R1]], [[GRPO]], [[PPO]], [[Policy Gradient Methods]], [[Markov Decision Process]], [[Reward Hacking]], [[Monte Carlo Tree Search (MCTS)]], [[Large Language Models (LLM)]], [[LLM Agent]]
- **Source:** Agentic Artificial Intelligence, Lecture 7 (part 2), "Reasoning", Fernando Santos, MSc AI, UvA, 17 November 2026
- **Papers cited:** J. Kaplan et al., "Scaling laws for neural language models", arXiv:2001.08361 (2020). T. Brown et al., "Language models are few-shot learners", NeurIPS 2020. C. Snell, J. Lee, K. Xu and A. Kumar, "Scaling LLM test-time compute optimally can be more effective than scaling model parameters", arXiv:2408.03314 (2024). OpenAI, "Learning to reason with LLMs" (12 September 2024). D. Guo et al., "DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning", *Nature* 645, 633-638 (2025). J. Wei et al., "Chain-of-thought prompting elicits reasoning in large language models", NeurIPS 2022. T. Kojima et al., "Large language models are zero-shot reasoners", NeurIPS 2022. L. Wang et al., "Plan-and-solve prompting: Improving zero-shot chain-of-thought reasoning by large language models", ACL 2023. A. Madaan et al., "Self-refine: Iterative refinement with self-feedback", NeurIPS 2023. X. Wang et al., "Self-consistency improves chain of thought reasoning in language models", ICLR 2023. S. Yao et al., "Tree of thoughts: Deliberate problem solving with large language models", NeurIPS 2023. N. Ho et al., "Large language models are reasoning teachers", ACL 2023.
- **Background:** best-of-N with a trained verifier goes back to K. Cobbe et al., "Training verifiers to solve math word problems", arXiv:2110.14168 (2021).
