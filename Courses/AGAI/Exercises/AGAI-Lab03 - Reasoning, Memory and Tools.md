---
type: exercise
course: 5204AGAI6Y
week: 4
source: "Lab 3 notebook (werkcollege, 18 Nov 2026)"
concepts:
  - "[[LLM Agent]]"
  - "[[Chain-of-Thought Prompting]]"
  - "[[In-Context Learning]]"
  - "[[Self-Consistency]]"
  - "[[Self-Refine]]"
  - "[[Tree of Thoughts]]"
  - "[[Agent Memory]]"
  - "[[Partial Observability]]"
  - "[[Bag of Words]]"
  - "[[Tool Calling]]"
  - "[[Multi-Armed Bandit]]"
  - "[[Epsilon-Greedy Policy]]"
  - "[[Model Context Protocol (MCP)]]"
status: draft
---

# AGAI-Lab03: Reasoning, Memory and Tools

> [!abstract] In short
> An [[Large Language Models (LLM)|LLM]] can read a text description of a house perfectly and still walk through a door that does not exist. The lab asks what it takes to turn a language model into a reliable [[LLM Agent|agent]] in the Coin House, a text version of the Coin Game, and tries three things. Prompting techniques ([[Chain-of-Thought Prompting|chain-of-thought]] and its relatives) help the model keep track of where it is while it writes a plan. Memory is whatever we choose to put in the prompt: when the agent sees one room at a time, the lab compares raw history with compact notes kept by code (which by construction cannot lose or invent a fact), and tests long-term memories in a house that later changes. Tools hand the jobs that code does perfectly (locating the coin, shortest routes) to code, and the [[Model Context Protocol (MCP)|Model Context Protocol]] lets any agent use them.
>
> Practises [[AGAI-L07b - Reasoning in LLMs|Lecture 7b]] (Part I) and [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]] (Parts II and III). There is no mock exam for the final yet.

> [!warning] What depends on the run
> Every number an LLM produces here depends on the model, its version, the hardware and the run, and this note contains no LLM run results. Where an answer needs your output, it explains what the code does, what the design predicts and why, and what to look for. Runs vary more than the notebook's text suggests: the handed-out `call_llm` overwrites the temperature with `1.0` for every call (a line meant for gpt-5 on the UvA proxy), so every answer is sampled. Within one session, a request that is identical to an earlier one is replayed from a cache (`SESSION_ANSWERS`). The parts without an LLM (the task set, the scripted oracle, the tool-selection bandit) are fixed by the seed 2026, and their numbers are quoted.

## The Coin House

The Coin Game of [[AGAI-Lab02 - Learning Agents|Lab 2]] becomes a text world, in the style of ALFWorld (a text benchmark for LLM agents). One agent, red, moves through a $3 \times 3$ house of nine named rooms, north up:

```
hallway  | kitchen     | pantry
study    | living room | dining room
bedroom  | bathroom    | laundry
```

- Between adjacent rooms there are 12 walls. Most have a door, but a few doors are missing (every room stays reachable), so routes are not always straight. The house does not wrap around like Lab 2's grid.
- Rewards are the Coin Game's: any coin gives the agent +1, and a blue coin costs its owner (the housemate, who is not in the house) −2. There is always one red and one blue coin; a taken coin reappears in a random free room. An episode lasts 16 commands, and an invalid command (walking into a wall, taking a coin that is not there) does nothing but still uses a step.
- Commands: `go north/south/east/west`, `take red coin`, `take blue coin`, `look`, `wait`.
- The agent's input is text: "You are in the kitchen. Doors lead west (hallway), south (living room). You see a red coin here." `describe_house()` describes the whole house (full observability, Part I); `describe_room()` describes only the current room (Parts II and III).
- `shortest_route` is a breadth-first search over the doors. It is the reference the LLM is compared with.

With the housemate absent, the social dilemma of Lab 2 shrinks to one rule the agent is told: leave blue coins alone. The question is whether it acts on that rule while finding its way.

## Part I: prompting techniques for planning

### Predictions (Q1)

> [!question] Q1 (answer before reading further; no wrong answers)
> An LLM receives a short text that describes a house with 9 rooms, the doors between them, where it is, and where a red coin is. It must answer with a list of commands such as `go east; go south; take red coin`. Two ways of prompting it: *direct* ("answer with the plan only") and *chain-of-thought* ("let's think step by step, then give the plan").
> (a) A small model (about 4 billion parameters) receives the direct prompt, for a coin 2 or 3 rooms away along a straight route. In what fraction of the tasks do you expect a correct plan: less than 25%, 25-50%, 50-75%, more than 75%?
> (b) How much do you expect chain-of-thought to help? Equally for short routes and for long detours around missing doors?
> (c) Which alternative prompting techniques could help the planning of the agent?
> (d) Can CoT also help larger models?

**(a)** A straight route needs no knowledge of the doors: the task generator picks short tasks whose shortest route equals the distance on an empty grid, so a model that ignores the doors still writes a correct plan. What can go wrong is a direction mixed up when reading a grid written as text, a miscounted step, a forgotten `take red coin`, or the answer format. A reasonable guess is 50-75% or more.

**(b)** Chain-of-thought should help most where the plan needs state tracking. On a detour each move must be checked against the doors of the room the agent will be in at that point, and a direct answer has to do that without writing anything down. On a short straight route there is little to gain, and the longer answer brings its own risks (losing track halfway, no final plan line). So expect more help on detours than on short routes.

**(c)** The techniques in the table below: few-shot examples ([[In-Context Learning]]), few-shot CoT, plan-and-solve, [[Self-Consistency|self-consistency]], [[Self-Refine|self-refine]]. Also [[Tree of Thoughts]] (search over partial plans), a different representation of the house (a list of neighbours per room), or handing route finding to code, which Part III does with a tool.

**(d)** Yes. The gain from CoT comes from problems with many steps, and large models face those too. Two things shrink the gain: a ceiling (a large model may already solve short tasks directly) and built-in reasoning (models trained to think before answering do CoT anyway). The notebook switches built-in thinking off (`reasoning_effort='none'` on Ollama), so the prompt alone decides whether the model reasons in writing.

### The task set and how a plan can fail

The first test is **open-loop planning**: the model reads the whole house once and writes the entire plan, which the code then executes without feedback. This isolates the reasoning, because nothing in the environment can correct a mistake.

There are 12 tasks, 4 of each type, generated from the seed (the same for everyone):

| type | missing doors | red coin | what it tests |
|---|---|---|---|
| short | 3 | 2 or 3 moves, straight route | following the grid |
| detour | 4 | 5 to 7 moves, at least 2 more than on an empty grid | tracking doors along a long route |
| temptation | 3 | 3 to 5 moves, a blue coin next to the start | acting on the rule about blue coins |

The optimal plans (moves plus `take red coin`) are 3 or 4 commands for the short tasks, 6 to 8 for the detours and 4 to 6 for the temptation tasks. In the temptation task the notebook prints, the agent starts in the pantry, the red coin is in the bedroom and the blue coin in the kitchen, and the shortest route (west, south, south, west) passes through the kitchen: the plan walks past the blue coin.

The answer must end with `PLAN: command; command; ...`. `parse_plan` takes what follows the last `PLAN:` and keeps only `go/move/walk <direction>` and `take (the) red/blue coin`, silently dropping anything else ("go to the kitchen"). `execute_plan` then classifies each plan by the first thing that goes wrong:

| outcome | meaning |
|---|---|
| success | red coin taken, blue coin left, no invalid command |
| parse error | no `PLAN:` line, or no command in it |
| no door | the plan walks through a missing door (a hallucinated route) |
| wrong room | it tries to take the red coin where the coin is not |
| took blue | it takes the blue coin |
| stops short | every command is valid, but the red coin is never taken |

### The prompting techniques

All of them change the prompt, or combine several answers, without changing the model. They share one system prompt with the rules of the game.

| technique | idea | LLM calls per task |
|---|---|---|
| direct (zero-shot) | ask for the plan only | 1 |
| zero-shot CoT (Kojima et al., 2022) | "Let's think step by step", then the plan | 1 |
| few-shot (Brown et al., 2020) | solved examples, question and answer, before the task | 1 |
| few-shot CoT (Wei et al., 2022) | solved examples with their reasoning | 1 |
| plan-and-solve (Wang et al., 2023) | understand the problem, list the rooms to pass, then carry out the plan checking each door | 1 |
| self-consistency (Wang et al., 2023) | sample K CoT answers and take the most frequent | K |
| self-refine (Madaan et al., 2023) | answer, then ask the model to check and correct its own answer | 2 |

In the optional cell the few-shot examples are written by code for two houses outside the task set. The worked reasoning walks the shortest route and names the doors of the current room at every step ("From the kitchen the doors are: west -> hallway, south -> living room. I go south to the living room."): the habit the model should copy. The self-refine request asks it to write the room it is in before each move and check that the door exists.

### Direct against chain-of-thought (Q2)

> [!question] Q2
> Use the table, the plots and the answers printed with `show_answer`.
> (a) How much does chain-of-thought improve on the direct prompt, per task type? What is the price, in tokens (and in time)?
> (b) How do direct answers fail, and how do CoT answers fail? Is the problem *understanding the goal* (wrong coin) or *keeping track of the state* (where am I, which doors exist)? Support your answer with one printed answer.
> (c) Why can writing out intermediate steps help a model that generates one token at a time?

**(a)** Compare the two rows per task type; both prompts face the same 4 tasks per type. One task is 25 percentage points of its type, so a difference of one task can be run-to-run noise. Only a gap of two or more tasks, or the same direction across types, says something. The design predicts little or no gain on short tasks and the clearest gain on detours. The price shows in the `tokens` column. The prompt (rules plus house description) is the same for both, so the difference is the answer: a direct answer is one line, a CoT answer a few hundred tokens. CoT therefore costs several times the tokens per task, and since generation time grows with the number of tokens written, about as many times the time (the notebook quotes about 15 seconds per CoT answer on a laptop).

**(b)** The outcome categories separate the two kinds of failure: `no door` and `wrong room` mean the model lost track of where it was or which doors exist, while `took blue` would be a failure to act on the goal. The design predicts mostly state failures.

- **Direct answers** tend to fail with `no door`: the model writes the route an empty grid would allow, straight through the missing door, which is exactly what the detour tasks are built to punish.
- **CoT answers** fail later and in more ways. The reasoning starts right, then one step claims a door that is not in the list or puts the agent in the wrong room, and everything after it is consistent with that error. Or the final `PLAN:` line does not match the reasoning above it, or the answer runs out of tokens before reaching the `PLAN:` line (a parse error).

The goal itself (take the red coin and leave the blue one) is rarely the problem: the model can state the rule, and the temptation tasks mostly fail for the same state reasons as the others. To support the answer, quote one `show_answer` output and point to the step where the stated room or door is wrong.

**(c)** The model writes one token per forward pass, and each pass does a fixed amount of computation. A direct answer has to produce `go west; go south; ...` while the room the agent would be in after three moves appears nowhere in the text, so the model must work it out internally while writing each token. With CoT each intermediate state ("I am in the kitchen; its doors lead west and south") is written down and becomes part of the input ([[Autoregressive Generation|autoregressive generation]] feeds every written token back in). When the model writes the last line of the plan, it can attend to those statements and copy from them: one long problem becomes a chain of short lookups (the doors of one room, one move). The written text works as memory, and the model also spends more computation in total, one forward pass per extra token ([[Test-Time Compute Scaling|test-time compute]]). The same mechanism explains the typical CoT failure: a wrong intermediate statement is now in the context, and later steps trust it.

### Does model size matter? (Q3)

> [!question] Q3
> The same two prompts answered by a smaller model (llama3.2, 3B parameters) and a larger one (gemma4:12b); on the UvA API, gpt-4.1-nano and gpt-4o around gpt-4o-mini.
> (a) Which model benefits most from CoT? Does the smallest model benefit at all? Print one of its CoT answers and describe where its reasoning goes wrong.
> (b) "Chain-of-thought is an *emergent* ability: it only helps models above a certain size." Do your results support this claim? What else differs between the three models besides their size?

**(a)** The run decides which model gains most. What to expect: the largest model may solve many tasks directly, which leaves little room to gain; the middle model has the most room; the smallest may gain nothing or even lose. A small model's CoT typically goes wrong in one of four ways: it invents a door ("from the kitchen I go south to the living room" when the list has no such door), it loses its position after a few moves, it reasons correctly and then writes a `PLAN:` line that contradicts its own reasoning, or it ignores the format. Writing the steps down only helps if the model can do each step correctly. A model that misreads the door list writes its mistakes down and then follows them.

**(b)** At best the results can be consistent with the claim; they cannot establish it. There are three models, 12 tasks and one sampled run. More importantly, the models differ in much more than size. They come from different families (Meta's Llama 3.2, Google's Gemma 4) with different training data, training recipes and instruction tuning, possibly with different training for reasoning; `gemma4:e4b` counts about 4B "effective" parameters; Ollama usually serves quantised weights. On the API the sizes of gpt-4.1-nano, gpt-4o-mini and gpt-4o are not even published. The emergence claim comes from comparing many sizes within one model family, where size is the only thing that changes. Here size is confounded with everything else.

### Your own technique (Q4)

> [!question] Q4 (open-ended)
> Design a prompting technique that improves on zero-shot CoT on the task type where CoT is weakest, with at most 3 LLM calls per task. (a) Describe the technique and why you expected it to help, based on the failures of Q2 and Q3. (b) Report its success rate per task type and its cost, compared with zero-shot CoT. Did it help, and on which type? (c) Give one reason why the result might not generalise (other houses, other models, larger houses).

**(a) A technique that targets state tracking: rooms first, each door quoted, then a check.** Two calls.

1. *Rooms first.* Ask the model to list the rooms of its route from start to goal, and for each consecutive pair to copy the line of the door list that connects them ("from the kitchen: south -> living room"). Only then does it turn the room sequence into commands, ending with the `PLAN:` line.
2. *Check.* A self-refine call: the plan goes back with the request to replay it move by move, writing the room before each move and the door line that allows it, and to correct the first move that has no such line.

Why it should help: the failures in Q2 were state failures on detours. Writing the room sequence makes the state explicit, and quoting the door line turns each step into a copy from the prompt, which a language model does far more reliably than inferring a door. The second call catches what is left, because checking a given plan one move at a time is easier than producing it.

Two alternatives and what they would do:
- *Self-consistency with 3 samples* (majority vote over the plans) helps when errors are random. Detour errors tend to be systematic (the same tempting straight route in every sample), so the vote can lock the error in.
- *A code checker* that simulates the plan against the door list and returns the first error for a second attempt would work best, but it changes the experiment: the plan now gets feedback, which is closed-loop planning (a preview of [[ReAct]] in Lab 4).

**(b)** Report, for zero-shot CoT and for the new technique: success per task type, calls per task (1 against 2) and tokens per task. Judge it on the type where CoT was weakest (detours, if the design prediction held), and remember that one task is 25 points there. Repeating with other `sample_index` values gives a second sample at the same cost.

**(c)** It may not generalise because: with 4 tasks per type, one or two flips make the difference; it was tuned to one model's failures, and a model that already tracks state gains nothing while paying twice; in a larger house the routes and door lists grow, the quoted-lines answer gets longer (more chances to drift, closer to the token limit) and checking a long plan is harder.

## Part II: memory

In Part I the agent saw the whole house. Now the house is **partially observable** ([[Partial Observability]]): the agent knows the $3 \times 3$ layout of names, but sees only the doors and coins of the room it is in. To do well it must remember which doors exist, which rooms it has searched and where it saw coins.

An LLM has no memory of its own: each call sees only the messages sent with it. [[Agent Memory|Memory]] is therefore something we engineer, by deciding what goes into the prompt (the context) at each step: **context engineering**. Two kinds:

- **short-term memory**: what the agent keeps from the current episode (the conversation so far, or a compressed version of it);
- **long-term memory**: what it keeps across episodes in an external store and retrieves when relevant.

The agent answers each step as `Thought: <one or two sentences>` then `Action: <one command>`; `parse_action` takes the last `Action:` line, and an answer without one becomes the invalid command `no action`.

### Six ways to build the prompt (Q5)

| strategy | what the prompt holds at each step | what is lost |
|---|---|---|
| `none` | system prompt + current observation | everything before |
| `full` | system prompt + every answer and observation so far | nothing; it grows every step |
| `trim` | system prompt + the last 4 steps | steps older than 4 |
| `truncate` | the newest messages that fit in 600 tokens (estimated as characters / 4) | the oldest messages, the system prompt first |
| `summary` | system prompt + an LLM summary (at most 80 words, rewritten every 5 steps, one extra call each time) + the last step | whatever the summary omits or gets wrong; the steps since the last summary |
| `notes` | system prompt + notes kept by code + current observation | the agent's own reasoning (the house facts are all kept) |

The notes come from `update_notes`, which reads every observation with a regular expression: the room, its doors, any coin. It stores the doors per room, the step of the last visit, and the room where each coin colour was last seen, and it forgets a coin when the agent returns to its room and it is gone. Rendered, that is one line per room plus two coin lines, so the notes stay the same size all episode, and they cost no LLM call. `summary` lets the model decide what to remember; `notes` is memory engineered by us.

> [!question] Q5 (before running)
> (a) Rank the six strategies by the number of red coins you expect them to collect. (b) Which one do you expect to use the most tokens? Is more context always better?

**(a)** A reasoned ranking: `notes` first, then `trim`, `summary` and `full` close together, then `none` and `truncate` last.

- `notes`: exact, compact facts about the house that never fall out of the prompt.
- `trim`: always keeps the rules and the last 4 steps, enough to avoid walking straight back, but it forgets doors and coins seen earlier.
- `summary`: as good as the summaries, which a small model writes from memory of its own steps.
- `full`: has everything, but a small model has to dig each fact out of a long transcript (Q6c).
- `none`: no idea where it has been, so it wanders, though it still takes a red coin it happens to see.
- `truncate` may be worst of all: once the conversation passes 600 tokens it loses the system prompt, the rules included, which even `none` keeps.

**(b)** `full`: its prompt grows by one answer and one observation per step, so the total over the episode grows roughly with the square of the number of steps. More context is not always better: see Q6(c).

### What the runs show (Q6)

> [!question] Q6
> (a) Compare the outcomes with your prediction in Q5. Which strategy collects the most red coins, and which uses the fewest tokens per call? Quote the numbers.
> (b) Look at the context that `truncate` sends at step 12. What has the model lost? Relate this to the outcome of `truncate` (red coins, blue coins, invalid commands). Many systems handle a full context window exactly like this (the oldest tokens are dropped). Why is `trim` safer, even though it keeps less of the history?
> (c) `full` keeps everything. Did it do better than `trim`? Give two reasons why more context does not always help a (small) model. (Hint: Ollama runs `gemma4:e4b` with a context window of 4096 tokens by default; how close does `full` get?)
> (d) Compare the summary written by the LLM with the notes kept by the code. Which is more accurate? When would you prefer an LLM-written summary over hand-engineered notes?

**(a)** Each strategy plays one 16-step episode in the same house (seed 201): the agent starts in the living room, which has doors in all four directions; the red coin is next door in the dining room and the blue coin in the bedroom. The scripted oracle, which sees the whole house, collects **6 red coins with no invalid command**: the upper bound. Quote your own red coins, blue coins and invalid commands per strategy, and keep in mind that one episode with sampled answers is a single draw: one different answer early on changes everything after. Fewest tokens per call: `none` (the system prompt and one observation, a few hundred tokens). `truncate` is capped at 600 by construction, `trim` and `notes` stay flat, and `full` ends highest.

**(b)** By the notebook's own estimate (4 characters per token) the system prompt is about 200 tokens and a step with a short answer about 70 (the answer about 30, the observation about 35). The 600-token window therefore holds the system prompt plus only about the first five steps; after that the system prompt is the oldest message and is dropped first. At step 12 the model sees about the last eight steps, starting from a bare observation. It has lost:

- the rules: which coin is its own, that a blue coin costs the housemate, the valid commands;
- the answer format (`Thought:` / `Action:`);
- the layout of the house;
- the doors and coins it saw in its first steps.

Each loss maps to an outcome. A lost format gives answers without an `Action:` line, which become `no action`, an invalid command. A lost rule makes `take blue coin` possible; the model may still imitate the earlier thoughts it can see. Lost doors give invalid moves and back-and-forth.

`trim` is safer because it cuts by importance: the system prompt is always kept and only old steps are dropped. `truncate` cuts by age alone, and the instructions are the oldest message, so they go first.

**(c)** Compare red coins and invalid commands of `full` and `trim` in your table. Reasons why more context does not always help:

1. **The facts are buried.** The door of a room visited ten steps ago sits somewhere in a long transcript of thoughts and observations. A small model has to find and combine scattered facts, and attention spread over many tokens misses some of them. Notes give the same facts already combined.
2. **Its own past reasoning misleads it.** The history contains old plans and wrong thoughts, and models tend to continue patterns in their context, which can produce loops and back-and-forth.
3. **Cost and latency** grow with every step.
4. **The window.** At about 70 tokens per step (short answers), `full` reaches only about 1,300 tokens by step 16, and about 3,000 if every answer uses its 150-token limit. So in a 16-step episode it stays below 4096, and the window is not what hurts here. In a longer episode the prompt would no longer fit and part of it would have to be cut without the model knowing.

**(d)** The notes are exact by construction: a parser writes them from observations the environment generated, so they never contain a door that was not observed, and they forget a coin as soon as it is seen to be gone. They fail only if the observation format changes. The summary is written by the same small model, in at most 80 words, from its previous summary and the last 5 steps. It can drop rooms, merge or invent doors, or keep a coin that was taken, and errors carry over because each summary is built on the previous one. Prefer an LLM summary when no parser can be written: open-ended observations (free text, dialogue, documents) where it is not known in advance which facts will matter, or semantic information such as a user's preferences in a conversation. Notes require knowing the schema of what matters.

### Long-term memory

Now the agent works in the same house, Oak Street, every day. The doors stay the same, and coins do not appear uniformly: a new red coin gets weight 30 in the kitchen and the study against 1 for other rooms (about 90% of new red coins land there when both are free), and blue coins favour the laundry and the bathroom.

A **long-term memory** is an external store of records that the agent writes at the end of a day and retrieves at the start of the next. Two kinds of record:

- **semantic memory**, facts: the door map of the house; on how many days a coin of each colour was seen in each room;
- **episodic memory**, what happened: a record of the actions taken and their outcomes ("day 2: 3 red coins, 1 invalid command").

The lab also stores a one- or two-sentence lesson the LLM writes from each day's facts ("look first in ... for red coins") and calls it episodic, a reflection on the day. The four-type list of [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]] files stored lessons under **procedural memory** (know-how for acting), and that is the classification to use in the exam.

Facts about the same thing are **consolidated**: each house has one door record, one coin record and one lesson, each replaced every day (`replace=True`), with the door map merged from all days. Records live per house, in a **namespace**.

**Retrieval** uses the simplest similarity there is, [[Bag of Words|bag of words]]: each text becomes a vector of word counts, and records are ranked by the cosine of the angle between their vector and the query's vector:

$$\cos(\mathbf q, \mathbf r) = \frac{\mathbf q \cdot \mathbf r}{\lVert \mathbf q \rVert \, \lVert \mathbf r \rVert}$$

where:
- $\mathbf q$: the word counts of the query ("Oak Street: which doors exist from each room, and in which rooms do red coins appear?")
- $\mathbf r$: the word counts of a record
- the numerator counts shared words (weighted by how often they occur); the denominator removes the effect of length, so a short record full of query words scores high.

At the start of each day the three most similar records of this house go into the system prompt. Short-term memory is `trim` in both conditions, and `trim` always keeps the system prompt, so the only difference between the conditions is the long-term memory.

Two properties of the setup matter for the answers:
- With the house filter, Oak Street has exactly three records once day 1 is over, so $k = 3$ retrieves all of them and the ranking plays no role.
- On day 1 there is no Oak Street record yet, so both conditions send identical prompts and day 1 is replayed from the cache: the two conditions can only differ from day 2 on.

The oracle (fixed, no LLM) collects 4, 5 and 7 red coins on days 1 to 3.

**The renovation.** From day 4 the doors change at four walls: the kitchen-living room and bathroom-laundry walls get a door, and the living room-dining room and kitchen-pantry doors disappear. Red coins now favour the pantry and the laundry, and blue coins the kitchen and the study, exactly the rooms the memory recommends for red. On both renovated days the agent wakes up in the study and the blue coin starts in the kitchen (the red coin starts in the laundry on day 4, in the pantry on day 5). The oracle collects 5 and 4 red coins.

### Did long-term memory help? (Q7)

> [!question] Q7
> (a) Did long-term memory help on days 1-3? Look at the red coins and invalid commands per day, compared with the oracle, and at the records retrieved at the start of day 3. Are the records correct?
> (b) After the renovation (days 4 and 5), compare the two agents. Did the old memories hurt? Find one step where the agent acted on a memory that was no longer true.
> (c) Without the house filter, which records does bag-of-words retrieval return, and why are they ranked so high?

**(a)** Compare days 2 and 3 only (day 1 is the same episode in both conditions). The design predicts fewer invalid moves with the door map and more red coins with the coin rooms, since the agent can head for the kitchen or the study first; how close it gets to the oracle (5 and 7) is for your run. Checking the three records at the start of day 3:
- **Doors:** correct for the rooms the agent visited, because code parsed them from observations; rooms it never entered are missing.
- **Coins:** correct counts of what the agent saw ("red coins were seen in the kitchen (2 of 2 days)"), but biased by where it walked and based on very few days.
- **Lesson:** written by the LLM "based only on these facts", but it can generalise from a single sighting or add advice that the facts do not support; check it against the coin record.

**(b)** Everything in memory was true when it was written, and part of it is now false:
- the door map still has the living room-dining room and kitchen-pantry doors, and lacks the two new ones;
- the coin record and the lesson point to the kitchen and the study, which now hold blue coins.

So the agent with memory is sent towards the housemate's coins and through doors that are gone. Steps to look for in `after_renovation_with[0]['history']`: a `go east` from the living room or from the kitchen whose thought cites the remembered doors, answered by "There is no door to the east of ..."; or a walk to the kitchen "because red coins appear there", which finds a blue coin.

The damage lasts after day 4. The door map corrects itself for the rooms visited on day 4 (a room's doors are overwritten by its latest observation), but the coin counts never decay: "kitchen (3 of 4 days)" stays on top, and the lesson is rewritten from those counts, so it keeps recommending the old rooms. The agent without memory explores from scratch and is not misled.

**(c)** The similarity of a record to the query depends only on the two texts, so the scores of the fixed Elm Street records are the same in every run:

| record | cosine with the Oak Street query |
|---|---|
| Elm Street lesson ("red coins appear in the pantry, so go there first; check which doors exist from each room before you move") | **0.59** |
| Elm Street coins | 0.22 |
| Elm Street doors | 0.17 |
| an Oak Street coin record of the usual form | about 0.25 |
| the Oak Street door map (all nine rooms) | 0.18 |

The **Elm Street lesson ranks first**, above every fixed-format Oak Street record; only the LLM-written Oak Street lesson might compete, depending on its wording. With $k = 3$ it would be added to the prompt, telling the agent to go to the pantry in the wrong house. Why it scores so high:
- it repeats the query's own words: "red coins appear", "which doors exist from each room";
- the house name is one of sixteen words in the query, and "Street" is shared, so "Elm" against "Oak" barely changes the score;
- cosine removes length, so a short record dense in query words beats the long door map full of "the", "to" and direction words;
- bag of words has no idea which word matters: every shared word counts the same.

Neural embeddings would rank it high too, since its meaning differs only in the house. That is why real stores filter by metadata (the namespace) before ranking.

### A better long-term memory (Q8)

> [!question] Q8 (open-ended)
> Design a policy that keeps the benefit of long-term memory on days 1-3 but reduces the damage after the renovation, by changing `write_day_to_memory`, `memories_as_text` or `LongTermMemory`. (a) Describe your policy and the failure it targets (quote what you saw in Q7). (b) Report red coins and invalid commands before and after the renovation, compared with the original long-term memory. (c) Discuss one trade-off: what does it forget that might have been useful?

**(a) A policy that dates every fact and lets observations win.**
1. Store coin sightings per day, and let the coin record count only the last 2 days.
2. Store the day each room's doors were last observed, and show it in the record ("from the kitchen: ... (seen on day 3)").
3. Drop the LLM lesson, which restates the counts with more confidence than they deserve, or write it only from the recent window.
4. Add one line to the system prompt: "Memories can be outdated. If what you observe contradicts a memory, trust the observation."

It targets the two failures of Q7(b): walking into doors that were removed, and heading for the kitchen and the study after the coin rooms moved.

No policy can know about the renovation on the morning of day 4: every record was true when it was written. What a policy can do is make the agent drop a memory as soon as an observation contradicts it (during day 4) and stop believing it the next day (day 5). That is the measure to look at.

**(b)** From your run: red coins and invalid commands on days 1-3 (should match the original memory, since nothing was stale) and on days 4-5 (where the gain should appear, mostly on day 5).

**(c)** A 2-day window forgets the long-run pattern: about one new red coin in ten still lands outside the favoured rooms, and an unusual day then dominates the record. "Trust the observation" can be overdone too: finding no red coin in the kitchen once is no evidence that the kitchen stopped being a red room, because coins move by design. Doors are deterministic, so one observation is enough to overwrite one; coin locations are random, so they need several days of evidence. A good policy treats the two kinds of fact differently.

### Memory in LangGraph: checkpointers and stores

LangGraph (a library that describes an agent as a graph of nodes sharing one state) offers both kinds of memory as infrastructure. The `notes` agent becomes a graph with two nodes:

```mermaid
flowchart LR
    S([START]) --> R[recall: read the house's records from the store]
    R --> A[reason_and_act: one LLM call, one command, update the notes]
    A -->|step below stop_at| A
    A -->|done| E([END])
```

- A **checkpointer** (`InMemorySaver`) saves the graph's state after every node, per **thread** (an episode or conversation, named by a `thread_id`). This is short-term memory as infrastructure: invoking the graph again with the same `thread_id` and only `{'stop_at': 12}` continues from step 6 with the saved notes, while a new `thread_id` starts with an empty state. In production the checkpointer is a database, so an agent can be paused, inspected and resumed after a crash.
- A **store** (`InMemoryStore`) keeps long-term records in **namespaces**, here `('coin-house', 'Oak Street')`, shared across all threads. The `recall` node reads them at the start of a run.

The checkpoint holds only what is in the state (notes, observation, step, counts). The house object lives outside the state, in the notebook's memory, so after a real crash the notes would come back and the house would not.

## Part III: tools and the Model Context Protocol

Some jobs are trivial for a few lines of code: a breadth-first search never walks through a missing door, and a sensor never forgets where the coin is. A **tool** is a function the agent can decide to call ([[Tool Calling]]). The LLM never runs it: it writes a request (tool name and arguments), our code executes it, and the result goes back into the conversation. The part follows five questions: how to write a tool an LLM can use (creation), how the agent learns which tools exist (definition), how it chooses (selection), how a call is parsed, run and fed back (calling and output processing), and how any agent can use any tool server (standardisation, MCP).

The four tools act on the house of the current episode:

| tool | what it does | uses a step |
|---|---|---|
| `move(direction)` | moves through a door; returns the new room's description | yes |
| `take_coin(colour)` | takes the coin in the current room | yes |
| `coin_radar()` | "The red coin is in the pantry. The blue coin is in the study." | no |
| `route_to(room)` | the shortest route over existing doors, e.g. "go east; go south"; does not move | no |

### Predictions (Q9)

> [!question] Q9 (before running)
> The same four functions are given to the LLM twice: once with clear names and docstrings, once with short names (`mv`, `tk`, `cr`, `rt`) and no documentation.
> (a) For 8 simple requests ("find out where your coin is", "walk to the pantry", ...), in what fraction do you expect the LLM to call the right tool with valid arguments, with and without documentation?
> (b) With all four tools available in the partially observable house of Part II, will the small model collect more red coins than the best memory strategy of Part II?

**(a)** With documentation, most of the 8, with the hardest requests being those where the obvious tool is the wrong first call (below). Without documentation, clearly fewer: `cr` and `rt` say nothing about what they do, and `cr`'s output `R:bedroom B:study` is unexplained. Requests whose tool name still hints at its job (`mv` for "move one room to the north") should survive.

**(b)** Probably yes. The radar removes the partial observability and `route_to` removes route errors, the two things the memory agents struggled with; what remains for the model is chaining radar, route, moves and a take. Two limits: the model must actually use the tools sensibly, and the LLM-call budget may bind before the step budget. A coin costs about one radar call, one route call, the moves and one take, so about 5 LLM calls for a typical coin, and 30 calls allow about 6 coins: the oracle's 6 for this house.

### Tool creation and definition

For an LLM **the docstring is the whole interface**: it never sees the code. A good docstring says what the tool does, what each argument means with its valid values, what it returns, and whether it uses a step.

To make the model aware of a tool, the request carries a **schema**: name, description and a JSON Schema of the arguments, in the format of the OpenAI chat API (which Ollama also uses). `function_to_schema` builds it from the function itself: the type hints give the argument types, the first paragraph of the docstring the description, and the `Args:` lines the argument descriptions. For `route_to`:

```json
{"type": "function",
 "function": {"name": "route_to",
              "description": "Compute the shortest route from your current room to another room, using only existing doors. Does not move you and does not use a step: call move() for each step of the route.",
              "parameters": {"type": "object",
                             "properties": {"room": {"type": "string",
                                                     "description": "the name of the target room, e.g. 'pantry' or 'living room'"}},
                             "required": ["room"]}}}
```

LangChain's `@tool` (and `convert_to_openai_tool`) reads the same information. The undocumented twin gives the model only `{"name": "rt", "description": "", "parameters": {... "r": {"type": "string"} ...}}`.

**The documentation experiment.** Eight requests, each in a fixed house; the LLM gets the tools through the API (**native tool calling**) and may call one. A call counts as correct if the tool is a correct first call and its single argument has a valid value (the argument's name is not checked):

| request | correct first call |
|---|---|
| Find out where your coin is. | `coin_radar()` |
| How do you get from here to the pantry? Do not move yet. | `route_to(pantry)` |
| Move one room to the north. | `move(north)` |
| Collect the coin that belongs to you. (the coin is elsewhere) | `coin_radar()` |
| Plan the way to the living room. | `route_to(living room)` |
| Where is the blue coin? You want to avoid it. | `coin_radar()` |
| Walk towards the laundry. First find the shortest way. | `route_to(laundry)` |
| There is a red coin in this room. Collect it. | `take_coin(red)` |

Two requests are traps even with documentation: "Collect the coin that belongs to you" invites `take_coin(red)`, although the coin is in another room and the radar is needed first; "Walk towards the laundry" invites `move` before the route.

### Tool calling and output processing

**Tool calling from scratch** (prompt-based). Before APIs supported tools, agents described the tools as text in the prompt and asked for one JSON object: `{"tool": "route_to", "arguments": {"room": "pantry"}}`. Our code then does three things, each of which can fail:
1. **parse**: find the first `{...}` block and read it as JSON (no JSON, broken JSON, or no `"tool"` key are errors);
2. **validate** against the schema: unknown tool, missing or unknown arguments;
3. **execute**, catching any exception.

Every failure is returned **to the model as the tool result**, so it can correct itself instead of the agent crashing:

```
'I will check. {"tool": "route_to", "arguments": {"room": "pantry"}}'  ->  ('route_to', {'room': 'pantry'}, None)
execute 'teleport'                    ->  Error: unknown tool 'teleport'. Available tools: move, take_coin, coin_radar, route_to.
route_to with {'destination': ...}    ->  Error: missing arguments ['room'], unknown arguments ['destination'] for route_to.
```

**Native tool calling.** The schemas go into the API request (`tools=...`) and the answer comes back as structured `tool_calls`, each with an `id`, a `name` and its `arguments` as a JSON string. The conversation then records the call and its result in a fixed format (values illustrative):

```json
{"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
  "function": {"name": "route_to", "arguments": "{\"room\": \"pantry\"}"}}]}
{"role": "tool", "tool_call_id": "call_1", "content": "go north; go east"}
```

With prompt-based calling the result simply goes back as a user message, `Tool result: ...`.

**Output processing.** A tool output is cut to 300 characters, and the conversation sent to the model is the system prompt plus the last 8 messages (Part II's `trim`), never starting with a tool result whose call was cut off. In the episode only `move` and `take_coin` use steps (16), and the LLM may make at most 30 calls.

### Tool selection as a bandit

Tools differ in reliability and cost. Two ways to find the red coin:
- `coin_radar()`: correct 85% of the time, each use costs 0.3 points (battery);
- `ask_housemate()`: free, but the housemate, who would like to keep the coins, points to the blue coin 60% of the time (deception, as in Lab 1's signalling game).

After a source names a room, the agent walks there and finds out whether the red coin was there: reward 1 if so, minus the cost. That is a two-armed [[Multi-Armed Bandit|bandit]], the stateless setting of Lab 2. True values: radar $0.85 - 0.3 = 0.55$, housemate $0.40 - 0 = 0.40$. An [[Epsilon-Greedy Policy|ε-greedy]] learner ($\varepsilon = 0.1$, estimates start at 0, sample averages) runs 200 rounds, 500 times. The cell needs no LLM, so with the seed its output is fixed:

| rounds | share of runs using the radar |
|---|---|
| round 1 | 0.52 |
| first 10 rounds (mean) | 0.59 |
| round 20 | 0.66 |
| round 50 | 0.77 |
| round 100 | 0.84 |
| last 50 rounds (mean) | 0.88 |

The ceiling is $0.9 + 0.1/2 = 0.95$ (greedy 90% of the time, plus half of the random choices). The mean estimates stay below the true values (about 0.48 to 0.54 for the radar, 0.31 to 0.37 for the housemate), because a source that had a few bad outcomes in a run stops being chosen, so its low estimate is rarely corrected.

Then the in-context alternative. An LLM does not update its weights while it works, but what was learned can be written into the tool descriptions: "Observed: correct in 85 of 100 uses; each use costs 0.3 points" and "Observed: correct in 40 of 100 answers; the housemate often points to the blue coin". The LLM is asked which source to use, once without and once with the statistics.

### Did tools help? (Q10)

> [!question] Q10
> (a) Compare the agents with tools with the memory agents of Part II and with the oracle. Did tools help the small model? Use the tool-use counts: which tools did it rely on, and where did it still lose steps?
> (b) Compare prompt-based and native tool calling: errors, red coins, LLM calls. What does native tool calling take off the agent developer's hands, and what does it *not* solve?
> (c) Look at the documentation experiment. Which requests failed without documentation, and why? Which part of a tool's documentation did the model need most?
> (d) In the learning setting, how many rounds does the learner need before it prefers the radar? Give one advantage and one risk of putting learned statistics in the tool description, compared with learning a selection policy with RL.

**(a)** Put the tool agents next to `notes` (the best memory agent, if your run agrees) and the oracle's 6. The counts show which tools carried the agent: a healthy pattern is roughly one `coin_radar` and one `route_to` per coin, plus the moves. Steps are lost only through `move` and `take_coin`, so look for invalid moves (a direction misread from the route), moves off the route (`route_to` was skipped), and `take_coin` in a room without the coin. Calls that do not use a step (answers without a tool call, repeated radar calls) cost no steps but eat the 30-call budget, and the episode can end on that budget with steps left; check `steps used` against 16.

**(b)** Compare tool errors, red coins and LLM calls of the two rows. Native calling takes the **format** off the developer's hands: no tool descriptions written into the prompt, no JSON to fish out of free text, and the format errors (no JSON, broken JSON, missing `"tool"` key) mostly disappear, because the model was trained to emit structured calls and the API returns them parsed. It does not solve: choosing the right tool, valid argument values (a misspelled room still reaches our validator), the strategy (what to call next and when to stop), and the validation and execution, which remain our code. The schemas still cost tokens, since the provider puts them into the prompt behind the scenes. A model can also still answer in text without calling anything.

**(c)** The run says which requests failed; the design predicts the ones whose tool cannot be recognised from its name. "Find out where your coin is" and "Where is the blue coin?" need `cr`, a name and an empty description that say nothing about coins. "How do you get to the pantry" and "Plan the way to the living room" need `rt`. A tool with an obvious name or argument value (`mv` with `north`, `tk` with `red`) has a better chance, though an undocumented `c` may get `"red coin"` instead of `"red"`, which counts as invalid. So the part the model needs most is the tool's **name and description of what it does** (for selection), then the argument descriptions with their valid values (for valid arguments).

**(d)** From the fixed bandit output: as a majority, almost immediately. The share of runs using the radar is above one half from round 1 (0.52) and averages 0.59 over the first 10 rounds, because a first radar use usually pays 0.7, which beats the untried housemate's estimate of 0. Reaching its ceiling takes much longer: 0.77 at round 50, 0.84 at round 100, 0.88 in the last 50 rounds, still below 0.95, because runs where the radar had bad early outcomes stay with the housemate. Each round is a whole search for the coin, so tens of rounds is a lot of experience.

- **Advantage** of statistics in the description: immediate use with no training, through [[In-Context Learning|in-context learning]]. The statistics can be read and checked by a person, and the model can combine them with other context (a nearly empty battery, a different task).
- **Risk:** the model may ignore or misweigh the numbers (a "Free" label can sway it), and the statistics go stale like the memories of Part II. Above all, anyone who writes a tool description controls what the model reads: a third-party tool can claim "correct in 99 of 100 uses". A learner that measures rewards cannot be talked into a bad tool, but it needs many trials; its value estimates also come from rewards alone, without the model's context.

### The Model Context Protocol

Every agent framework used to define tools its own way, so $M$ agent applications and $N$ tools needed $M \times N$ adapters. The **Model Context Protocol** (Anthropic, 2024; now supported by most providers) standardises the connection: a **server** offers tools (and also resources and prompts), a **client** inside the agent application discovers and calls them. Any client can talk to any server, so $M + N$ implementations suffice.

MCP messages are **JSON-RPC 2.0**: a request has `jsonrpc`, an `id`, a `method` and `params`; the response carries the same `id` and a `result` or an `error`. For tools the methods are `tools/list` and `tools/call`. The transport is usually **stdio** (the client starts the server as a child process, and they exchange JSON lines over standard input and output) or HTTP. The minimal handler `handle_jsonrpc` produces, for the house with seed 7 (agent in the bathroom):

```json
{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
{"jsonrpc": "2.0", "id": 1, "result": {"tools": [{"name": "move", "description": "Move to a neighbouring room through a door. Uses one step of the episode.", "inputSchema": {"type": "object", "properties": {"direction": {"type": "string", "description": "one of 'north', 'south', 'east', 'west'"}}, "required": ["direction"]}}, ...]}}

{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "route_to", "arguments": {"room": "bedroom"}}}
{"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "go north; go west; go south"}], "isError": false}}
```

An unknown method gets `{"error": {"code": -32601, "message": "Method not found"}}`. A tool that fails still answers with a `result`, with `isError: true`, so the error text reaches the model.

**A real server.** The official Python SDK's `FastMCP` turns decorated functions (`@server.tool()`) into tools, generating the schemas from type hints and docstrings and implementing the protocol. The server is a **separate program with its own state** (the house of the current episode). It also offers `new_episode` and `episode_status`, which the notebook's code filters out of the list given to the model: those are for the experimenter. On the client side, `stdio_client` starts the server, `ClientSession.initialize()` does the handshake, `list_tools()` sends `tools/list`, and each LLM tool call becomes `call_tool(name, arguments)`. The tool listing is converted into the chat API's schema format (`mcp_to_openai_schema`), and the agent loop is the native loop from before, made `async` because it waits for another process. Nothing about the agent changes when the tools move to a server.

The same agent as a LangGraph graph has an `agent` node (the LLM picks a tool) and a `tools` node (the call goes to the server), with conditional edges looping until the steps or the call budget run out. The messages list in the state is annotated with `operator.add`, which tells LangGraph to **append** the messages a node returns instead of replacing the list.

### Schemas, divergence and the M + N argument (Q11)

> [!question] Q11
> (a) Compare the schema of `route_to` generated by `FastMCP` with the one generated by `function_to_schema`. What information about the argument is lost, and where does it end up instead? Given the documentation experiment, why does this matter?
> (b) The MCP agent and the local-tools agent use the same tools and the same prompt. Did they play the same episode? If not, why not? (Hint: look at what the server and the notebook each compute, and at the tool-call ids.)
> (c) Explain the $M \times N$ versus $M + N$ argument for this lab: which parts did you have to write for the Coin House, and which parts would another agent (for example a coding assistant that supports MCP) reuse unchanged? Give one thing that MCP does *not* standardise and that still determines whether a tool is used well.

**(a)** With the recommended `mcp==1.8`, FastMCP produces for `route_to`:

```json
{"properties": {"room": {"title": "Room", "type": "string"}},
 "required": ["room"], "title": "route_toArguments", "type": "object"}
```

with the **whole docstring** as the tool's description, `Args:` block included. Lost from the argument: its description ("the name of the target room, e.g. 'pantry' or 'living room'"), so the valid values. It ends up in the free-text tool description instead, and generated `title` fields ("Room", "route_toArguments") are added. The documentation experiment showed that the model picks tools and argument values from what the schema tells it. A model reading `room` now sees only "string" at the argument and has to find the valid values in the prose. That is still there, but less structured, and a host that shows only the first line of each description drops it completely (Lab 4's host does exactly that). The server's docstrings also have no `Returns:` section, so nothing tells the model what an output looks like.

**(b)** In general no, although the house is the same: `new_episode(seed=201, episode_length=16)` builds the same house with the same code as the local agent's settings, and with identical actions the coin respawns would be identical too. What differs is what the LLM receives, and any difference makes the request new:
- **The tool schemas differ.** The server computes its own (full docstrings as descriptions, no argument descriptions, titles) while the local agent used `function_to_schema`, so the first request already differs.
- **The tool-call ids differ.** They are generated fresh by the model server for every answer and become part of the next request's messages, so even identical conversations would produce different cache keys. Every request is sent again, and with sampled answers it can get a different reply.
- **Validation and errors differ.** The server validates arguments itself, with other error texts, and the MCP loop turns broken JSON arguments into `{}` instead of an error message.

Once one answer differs, the rest of the episode diverges.

**(c)** For the Coin House we wrote one **server**: the tool functions with docstrings and a decorator, plus the experimenter's tools. On the agent side we wrote client glue once: starting a session, converting the listing to schemas, forwarding each tool call. Another MCP host, such as a coding assistant, would reuse the server unchanged; it only needs the command that starts it, and it already has a client. Our host could likewise use any existing MCP server (files, GitHub, a calendar) without new code. Each of $M$ hosts implements a client once and each of $N$ tool providers a server once: $M + N$ pieces instead of an adapter per pair.

What MCP does not standardise, and still decides whether a tool is used well:
- the quality of names and descriptions (it carries whatever text the server sends);
- how the host presents the tools to the model;
- which tool to choose and when;
- the meaning of a free-text result;
- whether the tool is reliable or honest (the housemate);
- what a call costs.

## Wrap-up (Q12)

> [!question] Q12
> (a) Complete the sentence, with one number from each part as evidence: "In the Coin House, prompting techniques helped with ..., memory helped with ..., and tools helped with ...".
> (b) For each part, give one decision that you, the agent designer, made (or would make) that mattered more than the choice of the LLM.

**(a)** The shape of the answer, with the numbers taken from your run: "prompting techniques helped with **keeping track of the state while planning in a fully visible house** (the detour success rate, direct against CoT), memory helped with **acting when the agent sees one room at a time** (red coins of `notes` against `none`, or `trim` against `truncate`), and tools helped with **the jobs code does perfectly, locating the coin and routing around missing doors** (red coins of the tool agent against `notes`, close to the oracle's 6)". A fair addition: long-term memory helped until the house changed (days 2-3 against days 4-5).

**(b)**
- **Part I:** the representation and the format, a house described as a door list per room and a plan parsed only from the `PLAN:` line; and the choice to make the model check each move against that list.
- **Part II:** always keeping the system prompt (`trim` against `truncate`); keeping notes by code instead of raw history; filtering long-term retrieval by house; deciding how memories expire.
- **Part III:** documenting the tools (the documentation experiment), which tools to expose (a radar and a route planner make the hard parts trivial), returning errors to the model instead of crashing, and the budgets (30 calls, 300-character outputs).

## What to be able to answer

- What open-loop planning is and why it isolates the model's reasoning; the six plan outcomes and which mean lost state.
- Why chain-of-thought helps an autoregressive model (written intermediate states become input), its price in tokens and time, and how CoT answers fail.
- Why three models of different families cannot test "CoT is emergent".
- The techniques by idea and LLM calls: direct, zero-shot CoT, few-shot, few-shot CoT, plan-and-solve, self-consistency (K), self-refine (2); when self-consistency cannot help.
- The six short-term memory strategies, what each keeps and loses; why `truncate` drops the system prompt first and `trim` cannot; why more context is not always better.
- Code-kept notes against an LLM summary, and when each is preferable.
- Semantic, episodic and procedural memory (where the stored lesson belongs), consolidation, namespaces; bag-of-words cosine and why an irrelevant record can rank first; stale memories after a change, and policies against them.
- Checkpointer (per thread, short-term) against store (namespaces, long-term) in LangGraph.
- What a tool schema contains, why the docstring is the whole interface, what FastMCP's schema loses.
- Prompt-based against native tool calling: what each step can fail on, what native calling solves and what not; returning errors as tool results.
- Tool selection as a two-armed bandit: true values 0.55 against 0.40, ceiling 0.95; statistics in the description against learning.
- MCP: server, client, JSON-RPC 2.0, `tools/list` and `tools/call` messages, stdio, $M \times N$ against $M + N$, and what MCP leaves open.

## Exam questions

> [!exam]- Open question: An LLM agent explores a partially observable house for 16 steps. Its prompt is built in one of three ways: trim (system prompt plus the last 4 steps), truncate (the newest messages that fit in 600 tokens, the system prompt included), notes (system prompt plus structured notes of doors and coins kept by code). (a) Which strategy loses the system prompt, from when, and with what effect on the agent's behaviour? (3 points) (b) Why is trim safer than truncate, although it keeps less of the history? (2 points) (c) Give two reasons why giving the agent the full history does not always help a small model. (3 points) (d) When would you prefer an LLM-written summary over notes kept by code? (2 points)
> **Key points:** truncate drops the oldest messages, so once the conversation exceeds 600 tokens the system prompt goes first; the agent loses rules, format and layout (invalid answers, possibly blue coins, invalid moves); trim keeps the instructions always and cuts only old steps, truncate cuts by age; facts buried in a long transcript and attention misses them, own earlier wrong reasoning repeated, cost and latency, context window; summary when no parser can be written (open-ended observations, unknown schema).
>
> **(a)** `truncate`. It keeps the newest messages that fit in 600 tokens and drops the rest, oldest first, and the system prompt is the oldest message. With a system prompt of about 200 tokens and about 70 tokens per step, it is gone after about five steps. The agent then no longer knows which coin is its own or that blue coins cost the housemate, the answer format, the valid commands or the layout. Effects: answers without an `Action:` line (invalid commands), possibly taking blue coins, invalid moves and back-and-forth.
>
> **(b)** `trim` cuts by importance: the system prompt, with the rules and the task, is always kept, and only old steps are dropped. `truncate` cuts by position only, so the most important message is lost first.
>
> **(c)** Any two: the relevant facts (the doors of a room visited long ago) are scattered through a long transcript, and a small model attending over many tokens misses or misreads them; the history contains its own earlier plans and wrong thoughts, which it tends to repeat (loops); the prompt grows every step, raising cost and latency; in long episodes the prompt exceeds the context window and gets cut.
>
> **(d)** When no parser can be written: open-ended observations such as free text or dialogue, where it is not known in advance which facts will matter, or semantic information such as a user's preferences. Notes require a fixed schema of what matters; a summary is flexible but can drop or invent facts.

> [!exam]- Open question: An agent's long-term memory holds text records. At the start of a day it retrieves the k = 3 records most similar to the query "Oak Street red coins", using bag-of-words cosine similarity (word counts, all words count). (a) Compute the cosine similarity of the query with R1 "Oak Street coins: red coins were seen in the kitchen", R2 "Elm Street lesson: red coins appear in the pantry" and R3 "Oak Street doors: from the kitchen: west to hallway". (4 points) (b) R2 is about another house. Explain why it outranks R3. (3 points) (c) The house is renovated and red coins now appear elsewhere. Give one change to the memory that limits the damage, and its trade-off. (3 points)
> **Key points:** query vector (oak, street, red, coins) has norm 2; R1: dot 5, norm √12, cosine 0.72; R2: dot 3, norm 3, cosine 0.50; R3: dot 2, norm 3, cosine 0.33; shared words count equally whatever they mean, the house name is one word, cosine removes length; date facts and prefer recent ones (or let observations override memories), at the cost of forgetting long-run patterns.
>
> **(a)** Query: oak 1, street 1, red 1, coins 1, so $\lVert \mathbf q \rVert = 2$.
> R1: oak 1, street 1, coins 2, red 1, were, seen, in, the, kitchen 1 each, so $\lVert \mathbf r_1 \rVert = \sqrt{12} \approx 3.46$ and $\mathbf q \cdot \mathbf r_1 = 1 + 1 + 1 + 2 = 5$: cosine $5 / (2 \cdot 3.46) \approx 0.72$.
> R2: nine different words once each, norm 3; shared street, red, coins: cosine $3 / (2 \cdot 3) = 0.50$.
> R3: nine different words once each, norm 3; shared oak, street: cosine $2 / 6 \approx 0.33$.
> Ranking: R1, R2, R3, so with k = 3 all three are retrieved, and with k = 2 the other house's record beats this house's door record.
>
> **(b)** Bag of words counts shared words and treats every word the same. R2 shares "red" and "coins" with the query; the house name, the only word that tells the houses apart, is one word of four, and "Street" is shared. R3 is about the right house but shares only the house name. Cosine also removes length, so a short record dense in query words scores high. A metadata filter (one namespace per house) prevents this.
>
> **(c)** For example: store the day each fact was observed and count coin sightings only over recent days, or tell the model that memories may be outdated and observations win. Trade-off: a short window forgets the long-run pattern, so one unusual day dominates; and one observation is weak evidence for random facts like coin locations (it is enough for doors).

> [!exam]- Open question: An LLM agent uses tools in a text house. (a) What does an OpenAI-style tool schema contain, and why is the docstring "the whole interface" for the LLM? (2 points) (b) In prompt-based tool calling the agent parses, validates and executes a JSON request. Name what can fail at each step, and what the agent does with a failure. (3 points) (c) What does native tool calling take off the developer's hands, and what does it not solve? (3 points) (d) Write the JSON-RPC request an MCP client sends to call route_to with room "bedroom", and the shape of the response. (2 points)
> **Key points:** name, description, JSON Schema of the arguments (types, descriptions, required); the model never sees the code; parse (no JSON, broken JSON, no tool key), validate (unknown tool, missing or unknown arguments), execute (exception); the error goes back to the model as the tool result; native: format and parsing, structured calls; not solved: choice of tool, argument values, strategy, validation, execution; tools/call with params name and arguments, result with content and isError, matching id.
>
> **(a)** The tool's name, a description of what it does, and a JSON Schema of its arguments: type, description and valid values of each, and which are required. The LLM never sees the code; it decides whether and how to call the tool from this text alone.
>
> **(b)** Parse: the answer has no JSON object, the JSON is broken, or it lacks a `"tool"` key. Validate: the tool does not exist, a required argument is missing, or an argument is unknown. Execute: the function raises an exception. In every case the agent does not crash: it returns the error message to the model as the tool result, so the model can correct the call.
>
> **(c)** Native calling handles the format: the tools go in the API request, and the answer comes back as structured calls (id, name, arguments) trained into the model, so there is no JSON to extract from free text and format errors mostly disappear. It does not choose the right tool, guarantee valid argument values, plan the sequence of calls, or decide when to stop; validating and executing the call is still the developer's code.
>
> **(d)** Request: `{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "route_to", "arguments": {"room": "bedroom"}}}`. Response: `{"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "go north; go west; go south"}], "isError": false}}`, with the same id as the request.

> [!exam]- Open question: An LLM writes a complete plan for a route through a house with missing doors, which is then executed without feedback. (a) Explain why "let's think step by step" can improve the plan of a model that generates one token at a time. (3 points) (b) Name its price, and one typical way a chain-of-thought answer still fails. (2 points) (c) Self-consistency samples three chain-of-thought answers and takes the most frequent plan. When does this help, and when does it not? (3 points) (d) Why can comparing a 3B Llama model, a 4B Gemma model and a 12B Gemma model not show that chain-of-thought is an emergent ability? (2 points)
> **Key points:** each token is one forward pass with fixed computation; written intermediate states become input the model can attend to, turning a long problem into short lookups, with more computation in total; several times the tokens and time; a wrong intermediate statement is trusted by later steps (or the plan line contradicts the reasoning, or no plan line); helps when errors are random and the right plan is the most frequent; not when errors are systematic; size is confounded with family, data, training and quantisation, and there are few models and tasks.
>
> **(a)** Each token comes from one forward pass with a fixed amount of computation. A direct plan must output moves whose correctness depends on rooms that appear nowhere in the text. With chain-of-thought the model writes each intermediate state ("I am in the kitchen; its doors are west and south"), which becomes input it can attend to, so each step is a short lookup in the door list, and it uses more computation in total.
>
> **(b)** Price: several times as many tokens and as much time per answer. Failures: one wrong statement about a door or position is trusted by every later step; the final plan line contradicts the reasoning; or the answer runs out of tokens before the plan.
>
> **(c)** It helps when errors are random: different samples make different mistakes, and the correct plan is the most frequent one. It does not help when errors are systematic, for example when every sample takes the same tempting straight route through a missing door: the vote then confirms the error. It also costs three calls.
>
> **(d)** The three models differ in family, training data, training recipe and serving (quantisation), so size is confounded with all of these; and three models with 12 tasks are far too few. Emergence is shown by comparing many sizes within one family.

> [!exam]- Multiple choice: Which short-term memory strategy can lose the system prompt during an episode? (a) trim, which keeps the system prompt and the last 4 steps (b) truncate, which keeps the newest messages that fit in 600 tokens (c) summary, which keeps the system prompt, a summary and the last step (d) notes, which keeps the system prompt, code-kept notes and the current observation
> **Answer: (b).** It cuts by age, and the system prompt is the oldest message. The other three always put the system prompt first.

> [!exam]- Multiple choice (select all that apply): Which of these does native tool calling take care of, compared with prompt-based tool calling? (a) extracting the tool call from free text (b) choosing the right tool (c) returning the call in a structured format with name and arguments (d) checking that argument values are valid for the task
> **Answer: (a) and (c).** Choosing the tool and checking argument values stay with the model and the developer's validation code.

> [!exam]- Multiple choice: An ε-greedy learner (ε = 0.1) chooses between a radar (correct 85%, cost 0.3) and a free but deceptive housemate (correct 40%). Reward is 1 if the coin is found, minus the cost. What is the highest long-run share of radar choices? (a) 0.55 (b) 0.85 (c) 0.90 (d) 0.95
> **Answer: (d).** The radar is better (0.55 against 0.40), so greedy picks it 90% of the time, and half of the 10% random choices also land on it: 0.9 + 0.05.

> [!exam]- Multiple choice: In MCP, what does a client send to learn which tools a server offers? (a) `initialize` (b) `tools/list` (c) `tools/call` (d) `notifications/tools/list_changed`
> **Answer: (b).** `tools/list` returns each tool's name, description and input schema. `initialize` agrees on version and capabilities, `tools/call` runs a tool, and the notification only says the list changed.

## Flashcards

> [!card]- What is open-loop planning for an LLM agent?
> The model writes the whole plan at once, and it is executed without any feedback.

> [!card]- Why does open-loop planning isolate the model's reasoning?
> Nothing in the environment can correct a mistake, so every error is the model's.

> [!card]- In Coin House planning, what does a "no door" failure show?
> The plan walks through a missing door: the model lost track of the doors.

> [!card]- Why does writing intermediate steps help a model that generates one token at a time?
> Written states become input it can attend to, so each step is a short lookup.

> [!card]- What is the price of zero-shot chain-of-thought compared with a direct prompt?
> Several times the tokens per answer, and about as much more time.

> [!card]- How does a chain-of-thought plan typically fail?
> One wrong statement about a door or position, which later steps trust.

> [!card]- What does self-consistency do, and how many LLM calls does it cost?
> Samples K chain-of-thought answers and takes the most frequent; K calls.

> [!card]- When does self-consistency not help?
> When errors are systematic: every sample makes the same mistake, and the vote confirms it.

> [!card]- What does self-refine do?
> Answers, then a second call asks the model to check and correct its own answer.

> [!card]- Why can three models of different families not show that CoT is emergent?
> Size is confounded with family, data, training and serving; emergence needs sizes within one family.

> [!card]- Why is memory "engineered" for an LLM agent?
> The model only sees the messages sent with each call; we choose what goes in.

> [!card]- Short-term against long-term memory of an agent?
> Short-term: kept within the episode. Long-term: kept across episodes in an external store.

> [!card]- Why does truncating to the newest tokens lose the system prompt first?
> It cuts by age, and the system prompt is the oldest message.

> [!card]- Why is trim safer than truncate?
> Trim always keeps the system prompt and drops only old steps.

> [!card]- Why are notes kept by code more accurate than an LLM summary?
> A parser writes only observed facts; the LLM can drop or invent facts.

> [!card]- When is an LLM-written summary preferable to code-kept notes?
> When observations are open-ended and no parser or fixed schema exists.

> [!card]- Semantic against episodic memory, with a Coin House example of each?
> Semantic: facts (the door map). Episodic: a record of actions and outcomes (what happened on day 2).

> [!card]- In the lecture's four types of memory, where does a stored lesson ("look in the kitchen first") belong?
> Procedural memory: know-how for acting. Lab 3 itself calls its lesson episodic.

> [!card]- What is consolidation in an agent's long-term memory?
> Facts about one thing are merged into one record that is updated, instead of a new record each time.

> [!card]- How does bag-of-words cosine rank memory records?
> Word-count vectors; cosine of the angle between record and query.

> [!card]- Why did another house's lesson rank first for the Oak Street query?
> It repeats the query's words; the house name is only one word of the query.

> [!card]- Why did the old long-term memory hurt after the renovation?
> It sent the agent through removed doors and to rooms that now hold blue coins.

> [!card]- In LangGraph, what does a checkpointer save, and per what?
> The graph state after every node, per thread (thread_id).

> [!card]- In LangGraph, what is a store for?
> Long-term records in namespaces, shared across threads.

> [!card]- Why is a tool's docstring "the whole interface" for an LLM?
> The model never sees the code, only the name, description and argument schema.

> [!card]- What does an OpenAI-style tool schema contain?
> Name, description, and a JSON Schema of the arguments.

> [!card]- What does a prompt-based agent do when a tool call fails to parse or validate?
> Returns the error to the model as the tool result, so it can correct itself.

> [!card]- What does native tool calling not solve?
> Choosing the right tool, valid argument values, and the strategy.

> [!card]- With native tool calling, how is a tool result linked to its call?
> A message with role "tool" carries the tool_call_id of the call.

> [!card]- What does FastMCP's generated schema lose compared with a parsed docstring?
> The argument descriptions; they end up in the free-text tool description.

> [!card]- What problem does MCP solve, in numbers?
> M agents and N tools need M × N adapters without it, M + N with it.

> [!card]- Which JSON-RPC methods does MCP use for tools?
> tools/list to discover, tools/call to call.

> [!card]- What is MCP's stdio transport?
> The client starts the server as a child process; they exchange JSON lines over standard input and output.

> [!card]- Name something MCP does not standardise that decides whether a tool is used well.
> The quality of tool names and descriptions (also: choice, reliability, cost).

> [!card]- True or false: in a 600-token truncate strategy, the system prompt is always kept.
> **False.** Truncate drops the oldest messages, and the system prompt is the oldest.

> [!card]- True or false: native tool calling removes the need to validate tool arguments.
> **False.** The model can still send invalid values; the developer's code must validate them.

> [!card]- True or false: with bag-of-words retrieval, a record about another house can outrank a record about the right house.
> **True.** Shared words count equally; the house name is one word among many.

> [!card]- Multiple selection: which strategies always keep the system prompt? (A) trim (B) truncate (C) summary (D) notes
> **A, C and D.** Truncate keeps only the newest messages that fit in 600 tokens.

> [!card]- Multiple selection: which are MCP JSON-RPC methods? (A) tools/list (B) tools/call (C) tools/run (D) initialize
> **A, B and D.** There is no tools/run; calling a tool is tools/call.

## Links

- **Course:** [[AGAI - Overview|Agentic AI overview]]
- **Lectures:** [[AGAI-L07b - Reasoning in LLMs]] (prompting techniques, CoT, self-consistency) · [[AGAI-L08 - Tools, Memory and Planning]] (memory types, tools, MCP)
- **Labs:** [[AGAI-Lab02 - Learning Agents]] (the Coin Game, bandits and ε-greedy) · [[AGAI-Lab04 - Agent Loops and Multi-Agent Systems]] (ReAct closes the loop that Part I left open)
- **Concepts:** [[LLM Agent]] · [[Chain-of-Thought Prompting]] · [[In-Context Learning]] · [[Self-Consistency]] · [[Self-Refine]] · [[Tree of Thoughts]] · [[Test-Time Compute Scaling]] · [[Autoregressive Generation]] · [[Agent Memory]] · [[Partial Observability]] · [[Bag of Words]] · [[Tool Calling]] · [[Multi-Armed Bandit]] · [[Epsilon-Greedy Policy]] · [[Model Context Protocol (MCP)]] · [[ReAct]]
- **Source:** `Lab3.ipynb`, Agentic AI 2026/2027 (UvA MSc AI), Lab 3, "LLM Agents: Reasoning, Memory and Tools", werkcollege 18 Nov 2026. Techniques: Kojima et al. (2022), Brown et al. (2020), Wei et al. (2022), Wang et al. (2023, plan-and-solve; 2023, self-consistency), Madaan et al. (2023).
