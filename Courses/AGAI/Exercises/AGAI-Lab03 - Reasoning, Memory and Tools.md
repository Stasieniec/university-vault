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
  - "[[Model Context Protocol (MCP)]]"
status: draft
---

# AGAI-Lab03: Reasoning, Memory and Tools

> [!abstract] In short
> An [[Large Language Models (LLM)|LLM]] can read a description of a house perfectly and still walk through a door that does not exist. The lab tries three ways to make it a reliable [[LLM Agent|agent]] in the Coin House, a text version of the Coin Game. Prompting techniques ([[Chain-of-Thought Prompting|chain-of-thought]] and relatives) help it keep track of where it is while planning. Memory is whatever we put in the prompt: the lab compares raw history with notes kept by code, and tests long-term memories in a house that later changes. Tools hand route finding and locating the coin to code, and the [[Model Context Protocol (MCP)|Model Context Protocol]] lets any agent use them.
>
> Practises [[AGAI-L07b - Reasoning in LLMs|Lecture 7b]] (Part I) and [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]] (Parts II and III). There is no mock exam for the final yet.

> [!warning] What depends on the run
> This note contains no LLM run results: they depend on the model, its version and the run. Where an answer needs your output, the note says what the design predicts, why, and what to look for. The handed-out `call_llm` sets the temperature to 1.0 for every call, so every answer is sampled and reruns differ; identical requests within a session are replayed from a cache.

## The Coin House

One agent (red) moves through a $3 \times 3$ house of nine named rooms (hallway, kitchen, pantry / study, living room, dining room / bedroom, bathroom, laundry). A few doors between neighbouring rooms are missing, so routes are not always straight. Rewards are the Coin Game's ([[AGAI-Lab02 - Learning Agents|Lab 2]]): any coin gives +1, a blue coin costs the absent housemate −2. Commands are text (`go north`, `take red coin`, ...); an invalid one does nothing but uses one of the 16 steps. Observations are text too: "You are in the kitchen. Doors lead west (hallway), south (living room). You see a red coin here."

## Part I: prompting techniques for planning

**Open-loop planning:** the model reads the whole house once, writes the full plan ending in a line `PLAN: go east; go south; take red coin`, and code executes it without feedback. Nothing can correct a mistake, so this isolates the model's reasoning. Twelve tasks, four of each type: **short** (straight route of 2 or 3 moves), **detour** (the straight route is blocked; 5 to 7 moves) and **temptation** (a blue coin next to the start). A plan fails by its first error: no plan line (parse error), walking through a missing door (no door), taking the red coin where it is not (wrong room), taking the blue coin, or never taking the red coin (stops short).

| technique | idea | LLM calls |
|---|---|---|
| direct | ask for the plan only | 1 |
| zero-shot CoT | "Let's think step by step", then the plan | 1 |
| few-shot | solved examples before the task ([[In-Context Learning]]) | 1 |
| few-shot CoT | solved examples with their reasoning | 1 |
| plan-and-solve | understand the problem, list the rooms to pass, then carry out the plan | 1 |
| [[Self-Consistency\|self-consistency]] | sample K CoT answers, take the most frequent | K |
| [[Self-Refine\|self-refine]] | answer, then ask the model to check and correct it | 2 |

> [!question] Q1 (prediction) (a) How often will a ~4B model's direct plan be correct for a coin 2-3 rooms away on a straight route? (b) How much will CoT help, on short routes and on detours? (c) Which other techniques could help? (d) Does CoT help larger models?

(a) Fairly often (50-75% or more): a straight route needs no knowledge of the doors, so only direction mix-ups, miscounts or the format can go wrong. (b) Most on detours, where every move must be checked against the doors of the room the agent will be in; little on short routes. (c) The techniques in the table, [[Tree of Thoughts]] (search over partial plans), or a route-finding tool. (d) Yes on multi-step problems, but less where a large model already succeeds directly or reasons internally anyway (the notebook switches built-in thinking off).

> [!question] Q2 (a) How much does CoT improve on the direct prompt, per task type, and at what price in tokens and time? (b) How do direct and CoT answers fail: wrong goal, or lost state? (c) Why can writing intermediate steps help a model that generates one token at a time?

**(a)** Each task is 25 points of its type, so a one-task difference can be noise. The design predicts the clearest gain on detours and little on short tasks. The prompt is the same for both, so the extra cost is the answer: a few hundred tokens against one line, several times the tokens and time per task.

**(b)** Mostly lost state. Direct answers tend to write the route an empty grid would allow, straight through a missing door (no door), which is what detours punish. CoT answers start right, then one step claims a door that is not in the list or misplaces the agent, and everything after follows that error; or the final plan line contradicts the reasoning, or the answer runs out of tokens before it. The goal (take red, leave blue) is rarely the problem. Support it by pointing to the wrong step in one printed answer.

**(c)** Each token comes from one forward pass with a fixed amount of computation. A direct plan must output moves that depend on rooms appearing nowhere in the text. With CoT each intermediate state ("I am in the kitchen; its doors lead west and south") is written down and becomes input the model can attend to ([[Autoregressive Generation|autoregressive generation]]), so a long problem becomes a chain of short lookups, with more computation in total ([[Test-Time Compute Scaling|test-time compute]]). The flip side: a wrong written step is trusted by every later step.

> [!question] Q3 (a) Which model (llama3.2 3B, gemma4 4B, gemma4 12B) benefits most from CoT, and where does the smallest model's reasoning go wrong? (b) Do the results support "CoT is an emergent ability that only helps above a certain size"? What else differs between the models?

**(a)** From your run. Expect little gain for the largest (a ceiling) and possibly none for the smallest, whose CoT invents doors, loses its position, or ends with a plan that contradicts its own reasoning: writing steps down only helps if each step is done correctly.

**(b)** No. Three models, 12 tasks and one sampled run are too few, and the models differ in much more than size: family (Llama against Gemma), training data, recipe, instruction tuning, quantisation. The emergence claim comes from many sizes within one family, where size is the only difference.

> [!question] Q4 (open-ended) Design a technique that beats zero-shot CoT on its weakest task type with at most 3 LLM calls. (a) Describe it and why it should help. (b) Report success per type and cost. (c) Why might the result not generalise?

**(a)** Target the state errors of Q2. Call 1: list the rooms of the route, copying for each pair the line of the door list that connects them, then convert to commands. Call 2 (self-refine): replay the plan move by move against the door list and fix the first move with no such line. Copying a door line is easier for a model than inferring a door, and checking a given plan is easier than producing it. Self-consistency would help only if errors were random; detour errors tend to be systematic (the same tempting straight route in every sample), so the vote can lock them in. **(b)** Compare per type with CoT, with 2 calls against 1, and repeat with another sample before trusting a one-task difference. **(c)** Four tasks per type; tuned to one model's failures; larger houses mean longer answers and harder checks.

## Part II: memory

Now the house is partially observable ([[Partial Observability]]): the agent sees only the doors and coins of its current room. An LLM has no memory of its own, so [[Agent Memory|memory]] is engineered by choosing what goes into the prompt each step (**context engineering**). **Short-term memory** is kept within the episode; **long-term memory** across episodes, in an external store. Each step the agent answers `Thought: ...` and `Action: <one command>`.

| strategy | what the prompt holds each step | what is lost |
|---|---|---|
| `none` | system prompt + current observation | everything before |
| `full` | system prompt + every answer and observation | nothing; grows every step |
| `trim` | system prompt + last 4 steps | older steps |
| `truncate` | the newest messages that fit in 600 tokens | the oldest messages, the system prompt first |
| `summary` | system prompt + an LLM summary (≤ 80 words, rewritten every 5 steps) + the last step | what the summary omits or gets wrong |
| `notes` | system prompt + notes kept by code (doors per room, last visits, where each coin was seen) + current observation | the agent's own reasoning |

The notes are written by a parser from the observations, so they hold only observed facts, stay the same size, and cost no LLM call.

> [!question] Q5 (prediction) (a) Rank the six strategies by red coins. (b) Which uses the most tokens? Is more context always better?

(a) `notes` first; `trim`, `summary` and `full` close; `none` and `truncate` last, `truncate` possibly worst because it loses the rules that even `none` keeps. (b) `full`, whose prompt grows every step; more context is not always better (Q6c).

> [!question] Q6 (a) Which strategy collects the most red coins, and which uses the fewest tokens per call? (b) What has `truncate` lost by step 12, how does that show in its outcome, and why is `trim` safer although it keeps less? (c) Did `full` beat `trim`? Give two reasons why more context does not always help a small model (Ollama's default window is 4096 tokens). (d) Which is more accurate, the LLM summary or the code's notes, and when would you prefer a summary?

**(a)** From your run; one sampled episode is a single draw. Fewest tokens per call: `none`; `truncate` is capped at 600 by construction.

**(b)** The system prompt is about 200 tokens and a short step about 70, so after about five steps the system prompt is the oldest message and is dropped. By step 12 the model has lost the rules (which coin is its own), the answer format, the valid commands, the layout and the doors it saw early. That shows as answers without an `Action:` line (invalid commands), invalid moves, and possibly blue coins. `trim` cuts by importance (instructions always kept, only old steps dropped); `truncate` cuts by age, and the instructions are the oldest.

**(c)** Reasons: facts (the doors of a room visited long ago) are buried in a long transcript and a small model misses them; its own earlier wrong thoughts sit in the context and get repeated (loops); cost and latency grow. The window is not the issue here: `full` reaches roughly 1,300 to 3,000 tokens in 16 steps, below 4096, though a longer episode would have to be cut.

**(d)** The notes: a parser cannot invent a door, while the small model's summary can drop rooms, invent doors or keep a taken coin, and errors carry over from summary to summary. Prefer a summary when no parser can be written: open-ended observations (free text, dialogue) where the important facts are not known in advance.

### Long-term memory

The agent now works in the same house, Oak Street, every day; doors stay fixed, and red coins mostly appear in the kitchen and the study. At the end of each day it writes records, at the start of the next it retrieves the most relevant ones into its system prompt:

- **semantic memory**, facts: the door map; on how many days coins were seen in each room;
- **episodic memory**, a record of what happened (actions and outcomes). The lab also stores a lesson the LLM writes from each day's facts ("look in the kitchen first") and calls it episodic; [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]]'s four-type list files stored lessons under **procedural memory** (know-how for acting), the classification to use.

Records about one thing are **consolidated** (one door record per house, updated daily) and stored per house in a **namespace**. Retrieval ranks records by [[Bag of Words|bag-of-words]] cosine similarity with a query:

$$\cos(\mathbf q, \mathbf r) = \frac{\mathbf q \cdot \mathbf r}{\lVert \mathbf q \rVert \, \lVert \mathbf r \rVert}$$

where $\mathbf q$ and $\mathbf r$ are the word-count vectors of the query and a record: shared words raise the score, and dividing by the lengths means a short record full of query words scores high.

On day 4 the house is **renovated**: four doors change, red coins move to the pantry and the laundry, and blue coins to the kitchen and the study, the rooms the memory recommends for red.

> [!question] Q7 (a) Did long-term memory help on days 1-3, and are the retrieved records correct? (b) After the renovation, did the old memories hurt? Find a step where the agent acted on a memory that was no longer true. (c) Without the house filter, which records does retrieval return, and why are they ranked so high?

**(a)** Compare days 2 and 3 (day 1 has no records yet). Expect fewer invalid moves and more red coins. The door and coin records are correct for what the agent observed, since code wrote them, but miss rooms it never entered and rest on few days; the LLM lesson can overgeneralise from one sighting.

**(b)** Every record was true when written. Now the door map lists two removed doors and lacks two new ones, and the coin record and lesson send the agent to rooms holding blue coins. Look for a `go east` justified by the remembered map and answered "There is no door to the east of ...", or a walk to the kitchen that finds a blue coin. The coin counts never decay, so the damage outlasts day 4.

**(c)** An irrelevant **Elm Street lesson** ranks first, with cosine 0.59 against the Oak Street query, above every Oak Street record of fixed form (about 0.25 or less). It repeats the query's words ("red coins appear", "which doors exist from each room"), and the house name is one of sixteen query words, with "Street" shared. Bag of words weighs every word equally. This is why stores filter by namespace before ranking.

> [!question] Q8 (open-ended) Design a long-term memory policy that keeps the benefit on days 1-3 but limits the damage after the renovation. (a) Describe it and the failure it targets. (b) Report results. (c) What does it forget that might have been useful?

**(a)** Date every fact; count coin sightings only over the last 2 days; drop the LLM lesson, which restates stale counts confidently; tell the model that memories may be outdated and observations win. No policy can know about the renovation on the morning of day 4, so the measure is how fast the agent abandons a contradicted memory. **(b)** From your run. **(c)** A short window forgets the long-run pattern, so one unusual day dominates. One observation is enough to overwrite a door (deterministic) but is weak evidence about coin rooms (random): a good policy treats them differently.

**In LangGraph** (a library that describes an agent as a graph of nodes sharing one state), the two kinds of memory are infrastructure. A **checkpointer** saves the graph's state after every node, per **thread** (`thread_id`): invoking again with the same thread resumes the episode, a new thread starts empty. A **store** keeps long-term records in **namespaces** such as `('coin-house', 'Oak Street')`, shared across threads.

## Part III: tools and the Model Context Protocol

A **tool** is a function the agent can decide to call ([[Tool Calling]]): the LLM writes a request (name and arguments), our code runs it, and the result goes back into the conversation. Four tools: `move(direction)` and `take_coin(colour)` use a step; `coin_radar()` ("The red coin is in the pantry. ...") and `route_to(room)` (the shortest route, e.g. "go east; go south") do not.

> [!question] Q9 (prediction) (a) For 8 simple requests, how often will the LLM call the right tool with valid arguments, with documented tools and with undocumented ones (`mv`, `tk`, `cr`, `rt`)? (b) With all four tools, will the small model beat the best memory strategy?

(a) With documentation, nearly all; without, clearly fewer, since `cr` and `rt` reveal nothing. (b) Probably: the radar removes partial observability and `route_to` removes route errors, though the budget of 30 LLM calls may bind before the 16 steps.

**Tool definition.** For an LLM **the docstring is the whole interface**: it never sees the code. The request carries a **schema** per tool: name, description, and a JSON Schema of the arguments (type, description and valid values of each, which are required). The undocumented twin sends only `{"name": "rt", "description": "", "parameters": {"properties": {"r": {"type": "string"}}}}`.

**Tool calling.** *Prompt-based*: the tools are described in the prompt and the model answers with a JSON object `{"tool": "route_to", "arguments": {"room": "pantry"}}`, which our code **parses** (no JSON, broken JSON, no `"tool"` key), **validates** (unknown tool, missing or unknown arguments) and **executes** (exceptions). Every failure goes back **to the model as the tool result**, so it can correct itself. *Native*: the schemas go into the API request and the model returns structured calls with an `id`, a name and arguments; the result goes back as a message with role `tool` and the matching `tool_call_id`.

**Tool selection.** A radar (correct 85%, costs 0.3) against a free housemate who points to the blue coin 60% of the time is a two-armed [[Multi-Armed Bandit|bandit]] (true values 0.55 against 0.40) that an ε-greedy learner can learn. The alternative: write the observed statistics into the tool descriptions and let the LLM choose.

> [!question] Q10 (a) Did tools help the small model compared with the memory agents and the oracle? Which tools did it rely on, and where did it lose steps? (b) Prompt-based against native calling: what does native calling take off the developer's hands, and what not? (c) Which requests failed without documentation, and which part of the documentation mattered most? (d) How fast does the bandit learner prefer the radar? One advantage and one risk of statistics in the tool description, compared with RL.

**(a)** From your run. A healthy pattern is one radar and one route call per coin plus the moves. Steps are lost only by invalid `move` or `take_coin` calls; calls without a tool use no step but eat the 30-call budget.

**(b)** Native calling removes the format work: no tool text in the prompt, no JSON to extract, and format errors mostly disappear. It does not choose the right tool, guarantee valid argument values, plan the calls, or validate and execute them; that is still our code.

**(c)** Expect failures where the name reveals nothing: "find out where your coin is" needs `cr`, "plan the way to the living room" needs `rt`. So the **name and the description of what the tool does** matter most for selection, then argument descriptions with valid values (an undocumented `tk` may get "red coin" instead of "red").

**(d)** The majority of runs prefers the radar almost at once (a first radar use usually pays 0.7, above the untried housemate's 0), but reaching the ε-greedy ceiling of 0.95 takes hundreds of rounds, each a whole search. Advantage of statistics in the description: immediate use with no training ([[In-Context Learning|in-context]]). Risk: the model may misweigh them, they go stale, and whoever writes a description controls what the model reads (a third-party tool can claim 99% accuracy); a learner that measures rewards cannot be talked into a bad tool.

### The Model Context Protocol

Without a standard, $M$ agent applications and $N$ tools need $M \times N$ adapters. **MCP** (Anthropic, 2024) has a **server** offer tools (plus resources and prompts) and a **client** inside the agent application discover and call them, so $M + N$ implementations suffice. Messages are **JSON-RPC 2.0**: a request has an `id`, a `method` and `params`, the response the same `id` and a `result` or `error`. The tool methods are `tools/list` and `tools/call`; the usual transport is **stdio** (the client starts the server as a child process and they exchange JSON lines) or HTTP.

```json
{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "route_to", "arguments": {"room": "bedroom"}}}
{"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "go north; go west; go south"}], "isError": false}}
```

The lab's server uses `FastMCP` from the official SDK, which turns decorated functions into tools and generates their schemas. Nothing about the agent changes when its tools move to a server.

> [!question] Q11 (a) Compare FastMCP's schema of `route_to` with `function_to_schema`'s: what is lost about the argument, where does it end up, and why does it matter? (b) Did the MCP agent and the local-tools agent play the same episode? (c) Explain $M \times N$ against $M + N$ for this lab, and name something MCP does not standardise that decides whether a tool is used well.

**(a)** FastMCP (mcp 1.8) gives the argument only `{"title": "Room", "type": "string"}`: its description and valid values are lost there and end up inside the whole docstring, which becomes the tool's description. Since the documentation experiment showed that the model picks tools and values from the schema, a valid value now has to be found in prose, and a host that shows only the first line of each description drops it entirely (Lab 4's host does).

**(b)** No, although the house is the same. The schemas differ, so the first request already differs; tool-call ids are generated fresh for every answer and enter the next request, so no request repeats; and answers are sampled. One different answer and the episodes diverge.

**(c)** For the Coin House we wrote one server and, on the agent side, client glue once. Another MCP host, such as a coding assistant, reuses the server unchanged, and our host can use any MCP server: each host writes a client once and each tool provider a server once. MCP does not standardise the quality of names and descriptions, how the host shows tools to the model, which tool to choose, or whether a tool is reliable or honest.

## Wrap-up (Q12)

> [!question] Q12 (a) Complete, with one number per part: "prompting techniques helped with ..., memory helped with ..., and tools helped with ...". (b) For each part, give one design decision that mattered more than the choice of LLM.

**(a)** Prompting helped keep track of state while planning a visible house (detour success, direct against CoT); memory helped act while seeing one room at a time (red coins, `notes` against `none`); tools helped with what code does perfectly, locating coins and routing (red coins, tools against `notes`). **(b)** Part I: the house as a door list and checking each move against it. Part II: always keeping the system prompt, notes kept by code, filtering retrieval by house. Part III: documenting tools, choosing which to expose, returning errors to the model.

## What to be able to answer

- Open-loop planning and why it isolates reasoning; why CoT helps an autoregressive model, its price, how it fails.
- The techniques by idea and LLM calls; when self-consistency cannot help; why three models of different families cannot show emergence.
- The six short-term memory strategies, what each keeps and loses; why `truncate` drops the instructions first; why more context is not always better; notes against summaries.
- Semantic, episodic and procedural memory (where a stored lesson belongs); consolidation and namespaces; bag-of-words cosine and why an irrelevant record can rank first; stale memories and policies against them.
- Checkpointer (per thread) against store (namespaces) in LangGraph.
- What a tool schema contains and what FastMCP's schema loses; prompt-based against native tool calling; errors returned as tool results; statistics in descriptions against learning.
- MCP: server, client, JSON-RPC `tools/list` and `tools/call`, stdio, $M \times N$ against $M + N$, what MCP leaves open.

## Exam questions

> [!exam]- Open question: An LLM agent explores a partially observable house for 16 steps. Its prompt is built in one of three ways: trim (system prompt plus the last 4 steps), truncate (the newest messages that fit in 600 tokens, the system prompt included), notes (system prompt plus structured notes of doors and coins kept by code). (a) Which strategy loses the system prompt, from when, and with what effect on the agent's behaviour? (3 points) (b) Why is trim safer than truncate, although it keeps less of the history? (2 points) (c) Give two reasons why giving the agent the full history does not always help a small model. (3 points) (d) When would you prefer an LLM-written summary over notes kept by code? (2 points)
> **Key points:** truncate drops the oldest messages, so once the conversation exceeds 600 tokens the system prompt goes first; the agent loses rules, format and layout (invalid answers, possibly blue coins, invalid moves); trim always keeps the instructions and cuts only old steps, truncate cuts by age; facts buried in a long transcript, own wrong reasoning repeated, cost and latency, context window; summary when no parser can be written.
>
> **(a)** `truncate`. It keeps the newest messages that fit in 600 tokens, and the system prompt is the oldest message. With a system prompt of about 200 tokens and about 70 tokens per step, it is gone after about five steps. The agent then no longer knows which coin is its own, the answer format, the valid commands or the layout: answers without an action (invalid commands), possibly blue coins, invalid moves.
>
> **(b)** `trim` cuts by importance: the system prompt is always kept, and only old steps are dropped. `truncate` cuts by position, so the most important message goes first.
>
> **(c)** Any two: relevant facts are scattered through a long transcript and a small model misses them; its own earlier wrong thoughts are in the context and get repeated; the prompt grows every step, raising cost and latency; in long episodes the prompt exceeds the context window and is cut.
>
> **(d)** When no parser can be written: open-ended observations such as free text or dialogue, where it is not known in advance which facts matter. Notes need a fixed schema; a summary is flexible but can drop or invent facts.

> [!exam]- Open question: An agent's long-term memory holds text records. At the start of a day it retrieves the k = 3 records most similar to the query "Oak Street red coins", using bag-of-words cosine similarity (word counts, all words count). (a) Compute the cosine similarity of the query with R1 "Oak Street coins: red coins were seen in the kitchen", R2 "Elm Street lesson: red coins appear in the pantry" and R3 "Oak Street doors: from the kitchen: west to hallway". (4 points) (b) R2 is about another house. Explain why it outranks R3. (3 points) (c) The house is renovated and red coins now appear elsewhere. Give one change to the memory that limits the damage, and its trade-off. (3 points)
> **Key points:** query norm 2; R1: dot 5, norm √12, cosine 0.72; R2: dot 3, norm 3, cosine 0.50; R3: dot 2, norm 3, cosine 0.33; shared words count equally whatever they mean, the house name is one word, cosine removes length; date facts and prefer recent ones (or let observations override memories), at the cost of forgetting long-run patterns.
>
> **(a)** Query: oak, street, red, coins once each, so $\lVert \mathbf q \rVert = 2$.
> R1: coins twice, eight other words once, so $\lVert \mathbf r_1 \rVert = \sqrt{12} \approx 3.46$; $\mathbf q \cdot \mathbf r_1 = 1 + 1 + 1 + 2 = 5$; cosine $5 / (2 \cdot 3.46) \approx 0.72$.
> R2: nine words once, norm 3; shared street, red, coins: cosine $3/6 = 0.50$.
> R3: nine words once, norm 3; shared oak, street: cosine $2/6 \approx 0.33$.
>
> **(b)** Bag of words treats every word the same. R2 shares "red" and "coins" with the query; the house name, the only word that separates the houses, is one word of four, and "Street" is shared. R3 is about the right house but shares only the house name. A metadata filter (one namespace per house) prevents this.
>
> **(c)** For example: store the day of each fact and count coin sightings only over recent days, or tell the model that observations override memories. Trade-off: a short window forgets the long-run pattern, and one observation is weak evidence for random facts like coin locations.

> [!exam]- Open question: An LLM agent uses tools in a text house. (a) What does an OpenAI-style tool schema contain, and why is the docstring "the whole interface" for the LLM? (2 points) (b) In prompt-based tool calling the agent parses, validates and executes a JSON request. Name what can fail at each step, and what the agent does with a failure. (3 points) (c) What does native tool calling take off the developer's hands, and what does it not solve? (3 points) (d) Write the JSON-RPC request an MCP client sends to call route_to with room "bedroom", and the shape of the response. (2 points)
> **Key points:** name, description, JSON Schema of the arguments; the model never sees the code; parse (no JSON, broken JSON, no tool key), validate (unknown tool, missing or unknown arguments), execute (exception); the error goes back to the model as the tool result; native: format and parsing; not solved: choice of tool, argument values, strategy, validation and execution; tools/call with name and arguments, result with content and isError, same id.
>
> **(a)** The tool's name, a description of what it does, and a JSON Schema of its arguments (type, description and valid values, which are required). The LLM never sees the code, so it decides from this text alone.
>
> **(b)** Parse: no JSON object, broken JSON, or no `"tool"` key. Validate: unknown tool, missing or unknown argument. Execute: the function raises an exception. The agent does not crash: it returns the error to the model as the tool result, so the model can correct the call.
>
> **(c)** Native calling handles the format: tools go in the API request and the answer comes back as structured calls, so no JSON has to be extracted and format errors mostly disappear. It does not choose the right tool, guarantee valid argument values, plan the calls or decide when to stop; validation and execution remain the developer's code.
>
> **(d)** `{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "route_to", "arguments": {"room": "bedroom"}}}`, answered by `{"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "go north; go west; go south"}], "isError": false}}`, with the same id.

> [!exam]- Open question: An LLM writes a complete plan for a route through a house with missing doors, which is then executed without feedback. (a) Explain why "let's think step by step" can improve the plan of a model that generates one token at a time. (3 points) (b) Name its price, and one typical way a chain-of-thought answer still fails. (2 points) (c) Self-consistency samples three chain-of-thought answers and takes the most frequent plan. When does this help, and when does it not? (3 points) (d) Why can comparing a 3B Llama model, a 4B Gemma model and a 12B Gemma model not show that chain-of-thought is an emergent ability? (2 points)
> **Key points:** each token is one forward pass with fixed computation; written intermediate states become input, turning a long problem into short lookups, with more computation in total; several times the tokens and time; a wrong intermediate statement is trusted later; helps when errors are random, not when they are systematic; size is confounded with family, data and training, and there are too few models and tasks.
>
> **(a)** Each token comes from one forward pass with a fixed amount of computation. A direct plan must output moves whose correctness depends on rooms that appear nowhere in the text. With chain-of-thought each intermediate state is written down and becomes input the model can attend to, so each step is a short lookup, and the model uses more computation in total.
>
> **(b)** Several times the tokens and time per answer. Failures: one wrong statement about a door or position is trusted by every later step; or the final plan contradicts the reasoning.
>
> **(c)** It helps when errors are random, so the correct plan is the most frequent. It does not help when errors are systematic (every sample takes the same tempting route through a missing door): the vote confirms the error. It also costs three calls.
>
> **(d)** The models differ in family, training data, recipe and serving, so size is confounded with all of these, and three models with 12 tasks are far too few. Emergence is shown with many sizes within one family.

> [!exam]- Multiple choice: Which short-term memory strategy can lose the system prompt during an episode? (a) trim, the system prompt and the last 4 steps (b) truncate, the newest messages that fit in 600 tokens (c) summary, the system prompt, a summary and the last step (d) notes, the system prompt, code-kept notes and the current observation
> **Answer: (b).** It cuts by age, and the system prompt is the oldest message. The other three always put the system prompt first.

> [!exam]- Multiple choice (select all that apply): Which of these does native tool calling take care of, compared with prompt-based tool calling? (a) extracting the tool call from free text (b) choosing the right tool (c) returning the call in a structured format with name and arguments (d) checking that argument values are valid for the task
> **Answer: (a) and (c).** Choosing the tool and checking argument values stay with the model and the developer's validation code.

> [!exam]- Multiple choice: An agent stores the lesson "red coins appear in the kitchen, look there first" and reuses it the next day. In the four-type classification of agent memory, what kind is it? (a) working (b) episodic (c) semantic (d) procedural
> **Answer: (d).** A stored lesson is know-how for acting. Episodic would be a record of past actions and outcomes, semantic a fact such as the door map, working the context of the current episode.

> [!exam]- Multiple choice: In MCP, what does a client send to learn which tools a server offers? (a) `initialize` (b) `tools/list` (c) `tools/call` (d) `notifications/tools/list_changed`
> **Answer: (b).** `tools/list` returns each tool's name, description and input schema. `initialize` agrees on version and capabilities, `tools/call` runs a tool, and the notification only says the list changed.

## Flashcards

> [!card]- What is open-loop planning for an LLM agent?
> The model writes the whole plan at once, and it is executed without any feedback.

> [!card]- Why does open-loop planning isolate the model's reasoning?
> Nothing in the environment can correct a mistake, so every error is the model's.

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
> Size is confounded with family, data and training; emergence needs sizes within one family.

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
> The quality of tool names and descriptions (also: choice, reliability).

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
- **Labs:** [[AGAI-Lab02 - Learning Agents]] (the Coin Game, bandits) · [[AGAI-Lab04 - Agent Loops and Multi-Agent Systems]] (ReAct closes the loop that Part I left open)
- **Concepts:** [[LLM Agent]] · [[Chain-of-Thought Prompting]] · [[In-Context Learning]] · [[Self-Consistency]] · [[Self-Refine]] · [[Tree of Thoughts]] · [[Test-Time Compute Scaling]] · [[Autoregressive Generation]] · [[Agent Memory]] · [[Partial Observability]] · [[Bag of Words]] · [[Tool Calling]] · [[Multi-Armed Bandit]] · [[Model Context Protocol (MCP)]]
- **Source:** `Lab3.ipynb`, Agentic AI 2026/2027 (UvA MSc AI), Lab 3, "LLM Agents: Reasoning, Memory and Tools", werkcollege 18 Nov 2026. Techniques: Kojima et al. (2022), Brown et al. (2020), Wei et al. (2022), Wang et al. (2023, plan-and-solve; 2023, self-consistency), Madaan et al. (2023).
