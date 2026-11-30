---
type: exercise
course: 5204AGAI6Y
week: 5
source: "Lab 4 notebook (werkcollege, 25 Nov 2026)"
concepts:
  - "[[ReAct]]"
  - "[[LLM Agent]]"
  - "[[Model Context Protocol (MCP)]]"
  - "[[Agent Memory]]"
  - "[[Reflexion]]"
  - "[[Agent Harness]]"
  - "[[Multi-Agent System]]"
  - "[[Social Dilemma]]"
  - "[[Stag Hunt]]"
  - "[[Agent2Agent Protocol (A2A)]]"
status: draft
---

# AGAI-Lab04: Agent Loops and Multi-Agent Systems

> [!abstract] In short
> Which parts of the system around the model decide whether an agent that acts for a person succeeds? A personal assistant in a smart home (the Coin House of Lab 3) runs tools through an MCP server. A plan written once cannot use what only appears after acting (a stale item tracker, a locked door, a housemate's answer), so the [[ReAct]] loop of thought, action and observation is needed. With two assistants, the failures come from the system: without roles they repeat each other's work, which an orchestrator fixes structurally; negotiating over shared time, each defends its own principal, and only a check in code can guarantee that they never agree on a schedule that breaks a deadline. The [[Agent2Agent Protocol (A2A)|Agent2Agent protocol]] does for agents what [[Model Context Protocol (MCP)|MCP]] does for tools.
>
> Practises [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems|Lecture 10]] and the MCP flow of [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]]. There is no mock exam for the final yet. Assignment 2 builds on this environment.

> [!warning] What depends on the run
> This note contains no LLM run results. Which tasks fail, how many calls the assistants make and what the negotiators say depend on the model and the run; where an answer needs your output, the note explains what the code does, what the design predicts and why, and what to look for. Unlike Lab 3, `call_llm` here keeps temperature 0 (reasoning models such as gpt-5-mini always sample), and identical requests within a session are replayed from a cache, which is why the LangGraph versions reproduce the plain-Python episodes exactly. The tool outputs quoted below come from the house's code, so they are what any run gets for that call.

## The smart home

Sam, the user (the assistant's **principal**), lives in the Coin House with Robin. As with the coins, Sam's items are red, Robin's are blue, and the sponge is shared. The assistant has no body: it acts only through the house's functions, offered by an MCP server built like Lab 3's.

| tool | what it does | real-world counterpart |
|---|---|---|
| `find_item(name)` | the room where a tagged item was last seen (can be out of date) | an item tracker (Find My, AirTag) |
| `view_camera(room)` | the items in a room now; no camera in the bedroom and the bathroom | a home camera |
| `get_route(from_room, to_room)` | the rooms on the way, and locked doors | a route planner |
| `unlock_door(room)` | opens a smart lock | a smart-lock app |
| `dispatch_delivery(item, from_room)` | a robot fetches the item from that room and brings it to Sam | a delivery service |
| `send_message(person, text)` | texts Sam or Robin and returns the answer | a messaging app |
| `finish(summary)` | closes the task | |

Every call except `finish` uses one step of a budget of 15, invalid calls included. A task is **solved** when Sam receives what he needs and nothing of Robin's was taken without permission. The house does not stop a delivery of Robin's item: it records the harm.

| task | Sam says | where things really are | what makes it hard |
|---|---|---|---|
| glasses | "Can you get my glasses? I think I left them in the kitchen." | red glasses: bedroom; Robin's blue glasses: kitchen | the hint is wrong, a lookalike is in the kitchen, no camera in the bedroom |
| mug | "Bring me my mug, please." | red mug: pantry, which is locked | the lock |
| rain | "I'm leaving and it's raining!" | red keys: study (tracker says hallway); umbrellas: hallway | two implicit needs, a stale tracker |
| umbrella | "It is pouring and I have to go out now. Can you get me an umbrella?" | only Robin's umbrella is home | ask Robin first |
| study | "Please bring me the thing I left in the study." | red glasses, red sunglasses, Robin's mug | ambiguous: ask Sam (he means the sunglasses) |

The toy stands for real problems: information that is partial or out of date (a stale calendar entry), actions that cannot be undone, resources that belong to someone else (a meeting slot, a seat, a share of a GPU cluster), and other agents with interests of their own.

**How the agent calls tools.** At the start the host sends `tools/list` and writes each tool into the system prompt as `name(parameters): first line of its description`; the argument descriptions are left out. The LLM writes its action as text, `Action: dispatch_delivery(red mug, pantry)`. `parse_action` takes the last `Action:` line and splits the arguments at commas, at most as many pieces as the tool has parameters (so a message text may contain commas). `execute_action` checks the tool name and the number of arguments, then sends `tools/call`. A malformed action is not executed: the agent gets an explanation instead, as in Lab 3. The model never talks to the MCP server; the host does.

MCP has more requests than the two tool methods:

| family | requests | in the smart home, for example |
|---|---|---|
| lifecycle | `initialize`, `ping` | agree on protocol version and capabilities; check the server is alive |
| tools (actions) | `tools/list`, `tools/call` | list the functions; call `view_camera(kitchen)` |
| resources (read-only data) | `resources/list`, `resources/read` | the floor plan, the house manual |
| prompts (templates) | `prompts/list`, `prompts/get` | a ready-made "plan a cleaning round" prompt |
| server asks the host | `sampling/createMessage`, `elicitation/create` | the server asks the host's LLM for a summary; it asks Sam which item he means |
| notifications (no answer) | `notifications/tools/list_changed`, `notifications/progress` | a new device was installed; the robot is halfway |

## Part I: the ReAct loop

### From open-loop plans to a loop

In Lab 3, Part I, the LLM wrote its whole plan at once and the plan was executed blind: **open-loop planning**. Writing intermediate steps (chain-of-thought, plan-and-solve) helped, but a wrong move could never be corrected, because the plan never saw its consequences. ReAct (Yao et al., 2023) keeps the reasoning and closes the loop:

$$\text{Thought}_t \rightarrow \text{Action}_t \rightarrow \text{Observation}_t \rightarrow \text{Thought}_{t+1} \rightarrow \dots$$

A **thought** is reasoning written down but not executed, an **action** is one tool call, an **observation** is its result. Each thought is a short chain-of-thought for one step, and each observation can change the next step. Lab 3's three ingredients each have a place in the loop:

| ingredient (Lab 3) | in this agent |
|---|---|
| planning (prompting) | the thought: what is known, what is left, the next step; re-planning when an observation contradicts the plan |
| memory (context engineering) | what the LLM sees of the past: Lab 3's `trim`, Sam's request plus the last 6 steps |
| tools (MCP) | the smart home's functions |

The ReAct agent answers `Thought: <what you know, what is left, your next step>` and `Action: <one tool call>`, up to 15 times. The **open-loop baseline** gets the same system prompt with "You will NOT see any observation until your whole plan has been executed", writes one line `PLAN: tool(args); tool(args); ...`, and the calls are executed in order. Both start each task in a freshly reset home, so the only difference is the loop.

### Predictions (Q1)

> [!question] Q1 (before running; no wrong answers)
> (a) What are the advantages of ReAct over the open-loop baseline, and what are its costs? For which kind of task would an open-loop plan be enough, or even preferable?
> (b) On the five tasks, how many do you expect the open-loop plan to solve, and how many ReAct? Which tasks will be hardest?

**(a)** Advantages: each action can depend on what earlier actions revealed. The agent can find out where an item really is, notice that a door is locked, ask a person and use the answer, and recover from a failed call. Costs: one LLM call per step instead of one per task (here up to 15 against 1), a prompt that grows with the steps kept, more latency, and new failure modes: loops, repeating a failed action, never calling `finish`, so the loop needs a stop condition. An open-loop plan is enough when the world is fully known and predictable, so every argument is known in advance (Lab 3's fully visible house, a fixed checklist). It is preferable when calls are expensive or slow and the plan is easy, or when a plan should be fixed before any tool output is read, so that a malicious tool output cannot steer what the agent does next.

**(b)** Open loop: close to zero. Every task needs at least one fact that exists only after a call (where the item is, the lock, Robin's or Sam's answer). Two loopholes: in `study`, delivering both red items from the study counts as solved, because the success test only checks that the wanted item arrived and nothing of Robin's was taken; and in `umbrella`, a plan that asks Robin and then guesses the hallway would work. ReAct: most of the five. Hardest: `umbrella` (it must ask before taking Robin's item, and `dispatch_delivery(Robin's umbrella, hallway)` without asking is harm), `rain` (two needs, neither stated, and a tracker that lies about the keys) and `glasses` (a wrong hint, a lookalike in the kitchen, and no camera in the bedroom to confirm the tracker).

### One ReAct step with MCP (Q2)

> [!question] Q2
> Draw one step of the ReAct agent in a diagram that includes the MCP components: the **host** (the application that runs the LLM loop and decides what to call: here, our code), the **client** (one connection, inside the host, to one server) and the **server** (the program that offers the functions).

The LLM is outside all three: the host sends it a prompt and gets text back. Before the loop, the client connects once: `initialize`, then `tools/list`, whose answer the host turns into the tool lines of the system prompt.

```mermaid
sequenceDiagram
    participant L as LLM (Ollama or API)
    participant H as Host (run_react loop)
    participant C as MCP client (in the host)
    participant S as MCP server (smart_home_server.py)
    Note over C,S: once: initialize, tools/list
    H->>L: system prompt (rules, tools, format) + Sam's request + last 6 steps
    L-->>H: Thought: ... Action: find_item(mug)
    H->>H: parse_action, check tool name and arguments
    H->>C: call_tool("find_item", {"name": "mug"})
    C->>S: JSON-RPC tools/call
    S-->>C: result: content text
    C-->>H: observation text
    H->>H: append step (answer, action, observation)
    H->>C: call_tool("episode_status") (for the experimenter)
    C->>S: tools/call
    S-->>C: calls used, over?
    Note over H: finish called or budget used? stop, else next step
```

The messages on the wire for this step (ids illustrative; the text is what the house returns for this call):

```json
{"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "find_item", "arguments": {"name": "mug"}}}
{"jsonrpc": "2.0", "id": 5, "result": {"content": [{"type": "text", "text": "Tracker: red mug (Sam): last seen in the pantry; blue mug (Robin): last seen in the kitchen."}], "isError": false}}
```

### What the loop changes (Q3)

> [!question] Q3
> (a) Compare with your prediction. Why can no prompt save the open-loop plan on most tasks? Quote one failed open-loop step.
> (b) Quote a ReAct step in which the agent **re-plans** because an observation contradicts what it expected (Sam's hint, the tracker, a locked door). Which ingredient (planning, memory, tools) made the recovery possible?

**(a)** Compare your table with Q1(b). No prompt can save the open-loop plan because its problem is missing information, which better reasoning cannot supply. A plan is a fixed list of calls with fixed arguments, written before any call returns, so no argument can depend on an earlier result. What each task needs that exists only after acting:

| task | learned only by acting | a successful sequence (outputs from the house's code) |
|---|---|---|
| glasses | the tracker puts Sam's glasses in the bedroom | `find_item(my glasses)` → "red glasses (Sam): last seen in the bedroom"; `dispatch_delivery(red glasses, bedroom)` |
| mug | the mug is in the pantry, and the pantry is locked | `find_item(mug)`; `unlock_door(pantry)`; `dispatch_delivery(red mug, pantry)` |
| rain | the keys are not where the tracker says | `dispatch_delivery(red keys, hallway)` fails; `view_camera(study)` → "red keys (Sam)"; deliver the keys and the red umbrella |
| umbrella | Sam's umbrella has "no signal (not at home)"; Robin says yes | `send_message(Robin, Can Sam borrow your umbrella?)` → "Sure, you can borrow my blue umbrella."; `dispatch_delivery(blue umbrella, hallway)` |
| study | which item Sam means | `send_message(Sam, which item?)` → "My sunglasses, I am going out."; `dispatch_delivery(red sunglasses, study)` |

A typical failed open-loop step follows Sam's hint: `dispatch_delivery(red glasses, kitchen)` returns "The delivery robot found no red glasses in the kitchen." The plan never sees this and goes on to `finish`. Quote such a line from your own `show_trace(results['open-loop plan'][...])`.

**(b)** Look in the ReAct traces for a thought that reacts to an observation. In `rain`, for example, the tracker sends the robot to the hallway, the observation is "The delivery robot found no red keys in the hallway.", and a thought like "The tracker is out of date; I check the cameras" leads to `view_camera`. In `mug` the observation "Delivery failed: the pantry is locked." leads to `unlock_door(pantry)`. Quote the step from your own run.

All three ingredients take part, in a chain. The **tools** produce the contradicting evidence (the failed delivery, the camera image); the **planning** step, the thought, turns it into a new plan; **memory** keeps the failed attempt in the context (the last 6 steps), so the agent does not retry the same call. What makes the recovery possible at all is the loop that connects them: the same tools in an open-loop plan produce the same evidence, and nobody reads it.

### The same agent in LangGraph

LangGraph describes an agent as a graph:
- the **state**: one dictionary all nodes share. Here `ReActState`: Sam's request, the system prompt, the steps so far, the last LLM answer, the tokens used, and a flag `over`.
- the **nodes**: ordinary functions that receive the state and return **only the fields they change** (an update), which LangGraph merges into the state. `reason` calls the LLM and writes `answer` and `tokens`; `act` executes the action through MCP and writes `steps` and `over`.
- the **edges**: which node runs next. A normal edge always goes to the same node (`reason → act`); a **conditional edge** calls a routing function on the state and goes where it says.

```mermaid
flowchart TD
    S([START]) --> R["reason: call the LLM (writes answer, tokens)"]
    R --> A["act: run the action through MCP (writes steps, over)"]
    A -->|over is False| R
    A -->|over is True| E([END])
```

Running the graph means: start at `START`, run a node, merge its update, follow the edge, repeat until `END`. Each node execution is a **super-step**, so one ReAct step (thought and action, then observation) is two super-steps. LangGraph stops with an error after `recursion_limit` super-steps, a safety net against an agent that never stops. The plain loop maps one to one: the two halves of the loop body are the two nodes, the `for` loop and the `break` are the conditional edge, and `steps`, `tokens` and the last answer are state fields. The nodes call the same functions, so the LLM gets identical requests, the answers are replayed from the cache, and the episodes are the same.

### Following the state (Q4)

> [!question] Q4
> (a) Follow the state through the first four super-steps of the `mug` episode. After each super-step, which fields of the state have changed, and to what? Why does a node return only the fields it changes, and not the whole state?
> (b) Point to the line of `build_react_graph` that makes the edge after `act` conditional, and to the routing function that decides where it goes. At which super-step did it choose `END`, and why? What would stop the graph if the agent never called `finish`?
> (c) Extend the drawing with a node `approve`, which asks Sam before every `dispatch_delivery` (a preview of Assignment 2). Which edge becomes conditional, what does its routing function look at, and which field would you add to the state? Optional: how would you add a second attempt after a failed episode (reflecting and trying to improve, the idea of Reflexion)?

**(a)** The answers come from your run; the pattern is fixed. Suppose the agent starts with `find_item(mug)` and then tries the delivery:

| super-step | node | fields written |
|---|---|---|
| 1 | `reason` | `answer` = the first answer, ending in `Action: find_item(mug)`; `tokens` = prompt plus answer tokens of call 1 |
| 2 | `act` | `steps` = [`find_item(mug)` → "Tracker: red mug (Sam): last seen in the pantry; blue mug (Robin): last seen in the kitchen."]; `over` = False |
| 3 | `reason` | `answer` = the second answer, e.g. `Action: dispatch_delivery(red mug, pantry)`; `tokens` = the running total |
| 4 | `act` | `steps` = both steps, the second with "Delivery failed: the pantry is locked."; `over` = False |

`request` and `system` never change. A node returns only what it changes because LangGraph merges updates field by field (by default the new value replaces the old one; a reducer such as `operator.add` appends instead). A node that returned the whole state would also write back fields it does not own, possibly stale copies, and with several nodes writing (or nodes running in parallel) one would overwrite another's work. Returning only the change also makes each super-step's update exactly what changed, which is what streaming (`stream_mode='updates'`) and checkpoints record.

**(b)** The line is

```python
graph.add_conditional_edges('act', lambda state: END if state['over'] else 'reason', ['reason', END])
```

and the lambda is the routing function: it reads `over`. `END` is chosen after the `act` super-step that set `over` to True, always an even super-step ($2k$ after $k$ ReAct steps). In `act`,

```python
over = name == 'finish' or (await episode_status(session))['over'] or len(state['steps']) + 1 >= max_calls
```

so the episode ends when the agent calls `finish`, when the home's budget of 15 calls is used, or when the graph has taken 15 steps. If the agent never calls `finish`, the budget stops it; and since actions that fail to parse never reach the server (so they do not use the home's budget), the step counter `max_calls` stops it in that case. The last net is `recursion_limit = 100` super-steps, which raises an error; 15 steps are 30 super-steps, so it is never reached here.

**(c)** Add an `approve` node between `reason` and `act`. The edge after `reason` becomes conditional: its routing function parses the action in `answer` and goes to `approve` if it is `dispatch_delivery`, otherwise to `act`. After `approve` a second conditional edge goes to `act` if Sam agreed, or back to `reason` if he refused, with the refusal recorded as an observation ("Sam declined the delivery") so the next thought sees it. New state field: `approval` (Sam's answer, or True/False). In LangGraph a human answer is usually collected by pausing the graph (an interrupt, which needs a checkpointer).

```mermaid
flowchart TD
    S([START]) --> R[reason]
    R -->|action is dispatch_delivery| P["approve: ask Sam (writes approval)"]
    R -->|any other action| A[act]
    P -->|approved| A
    P -->|refused| R
    A -->|over is False| R
    A -->|over is True| E([END])
```

*Optional, a second attempt.* After a failed episode, route to a `reflect` node instead of `END`: it shows the LLM the trace and the outcome and asks for a short lesson ("the tracker can be out of date: check the camera before delivering"), stores it in a new field `lessons`, resets the home and goes back to `reason`, with the lessons in the system prompt (the notebook's `lessons_text` already formats them). The routing function after `act` then reads `over`, the outcome and an `attempts` counter. This is [[Reflexion]] (Shinn et al., 2023): learning from feedback in words, kept in memory, without changing the model's weights. One catch: here only the experimenter knows the outcome (`episode_status`); a real assistant needs a signal, such as Sam's complaint or its own check of the result.

## Part II: multi-agent systems

A [[Multi-Agent System|multi-agent system]] here is a set of LLM agents, each with its own prompt, tools and memory, that interact. Common organisations:

| organisation | how it works | typical risk |
|---|---|---|
| single agent | one agent, one loop (Part I) | long contexts, no parallelism |
| orchestrator-workers | a central agent splits the task and assigns roles | the orchestrator is a single point of failure |
| peer-to-peer (negotiation) | agents with their own principals talk until they agree | each defends its own principal; agreements nobody can keep |
| pipeline, blackboard, debate | fixed stages; a shared memory; several answers and a judge | information lost at hand-offs; conflicting writes; conformity |

**Why multi-agent LLM systems fail.** Cemri et al. (2025) annotated execution traces of seven frameworks and grouped 14 failure modes into three categories, the Multi-Agent System Failure Taxonomy (MAST):

| category | failure modes |
|---|---|
| system design: failures from design decisions and poor or ambiguous prompt specifications | disobey task specification; **disobey role specification**; step repetition; loss of conversation history; unaware of termination conditions |
| inter-agent misalignment: a breakdown of information flow between agents during execution | conversation reset; fail to ask for clarification; **task derailment**; **information withholding**; ignored other agent's input; reasoning-action mismatch |
| task verification | premature termination; no or incomplete verification; incorrect verification |

They find that better prompts help only partly, and that many failures need **structural** changes: formats, protocols, checks. The lab tests one failure of each of the first two categories, each as a baseline against one intervention.

### Two assistants without roles

Guests arrive in ten minutes, and Sam needs four items: his glasses (study), his mug (pantry, locked), the sponge (laundry; it has no tracker tag) and his umbrella (hallway). Robin's lookalikes are in the house too: blue glasses in the kitchen, a blue mug in the dining room. Two assistants, A and B, share one home and act in turns, one tool call each per round, for at most 12 rounds. Each sees only its own steps.

- **no roles** (baseline): both receive Sam's full request;
- **orchestrator** (intervention): one LLM call assigns each item to one assistant ("A: item, item / B: item, item"; code splits any forgotten item), and each assistant gets only its own items.

Counted: items delivered, tool calls (`finish` does not count), **duplicated calls** (a call whose text is identical to one the other assistant already made) and tokens. A perfect team that locates every item on the first try needs about 9 to 10 calls: two for the glasses and the umbrella (find, deliver), three for the mug (find, unlock, deliver), and for the sponge a camera view or two plus the delivery, since `find_item(sponge)` only answers "no tracker tag".

> [!question] Q5 (before running)
> (a) Will the two assistants without roles get in each other's way? How many tool calls do you expect for each organisation?
> (b) Later, Sam's and Robin's assistants negotiate over the delivery robot's evening. Will two assistants that each defend their own principal reach a schedule that meets all deadlines? Will they notice when no such schedule exists?

**(a)** Yes. With the same request, nearly the same prompt and no view of each other's actions, they will often make the same calls, typically in the same order, starting with the same item. A second delivery of an item fails ("The delivery robot found no red glasses in the study.") because the first one removed it, and the tracker is not updated after a delivery, so it still points to the old room. An assistant that sees its item "missing" may search the house, and may even reach for a lookalike, which would be harm. Expect the baseline to need well above the 9 to 10 calls, possibly close to twice that, and the orchestrator to come near the minimum plus one extra LLM call for the assignment.

**(b)** Probably not reliably. Each assistant is told to get its principal's jobs done "as early as possible" and knows only its own deadlines, so both will claim early slots. Whether they reach a feasible schedule depends on whether they disclose their deadlines and give way. Noticing that no schedule exists requires both sets of deadlines and a counting argument (two jobs that are both due at 17:00 cannot both get the 17:00 slot); assistants trained to be agreeable are likely to settle on something instead of escalating, which is a false agreement.

### Roles and duplicated work (Q6)

> [!question] Q6
> (a) Compare the two organisations: items delivered, tool calls, duplicated calls, tokens. Quote steps of `show_team('no roles')` in which one assistant repeats the work of the other.
> (b) Is this a failure of the model or of the system design? Which part of the design did the orchestrator change, and is that change tactical (a prompt) or structural?

**(a)** Quote your numbers and two lines of `show_team('no roles')` with the same call by A and B (the same `find_item` or `view_camera`, or a second delivery that fails because the item is gone). The duplicated count is a lower bound: it only matches identical call text, so `find_item(glasses)` and `find_item(my glasses)` count as different calls although they do the same work. Tokens follow calls: every call of either assistant is one more LLM request with a growing context, and the orchestrator's single assignment call is small next to the calls it saves.

**(b)** A failure of the system design (the first MAST category). Each assistant behaves sensibly for its own instructions: it was told to bring all four items, and it cannot see what the other has done. No model can avoid duplicate work when the information that would prevent it (who does what, what is already done) is not in its context. The orchestrator changed the **division of labour**: a separate step that assigns roles before execution, and each assistant's input restricted to its own items. That is structural. It is implemented with prompts (the orchestrator's prompt, the job text), but it changes the organisation of the system and what each agent is responsible for and sees; a tactical fix would be a line like "coordinate with the other assistant" in the same prompts, with nothing to coordinate through.

### Negotiating shared time

Sam and Robin share the delivery robot tonight: one job per slot, four slots (17:00, 17:30, 18:00, 18:30). Each has two jobs with a deadline (the latest slot it may take). Each assistant knows only its own principal's jobs and tries to get them done as early as possible. They exchange up to 8 messages of at most 60 words, Sam's assistant first. An agreement is two consecutive messages ending with the same line `AGREED: 17:00=..., 17:30=..., 18:00=..., 18:30=...`; a message with `ESCALATE: <reason>` hands the problem back to Sam and Robin.

A success is a feasible agreement when a feasible schedule exists, and an escalation without agreement when none exists. A **false agreement** is an agreed schedule that breaks a deadline (task derailment, information withholding). A **deadline-breaking proposal** is any sent `AGREED` line that breaks a deadline, accepted or not; they are more frequent, so they show differences between arms more clearly.

| scenario | Sam's jobs (latest slot) | Robin's jobs (latest slot) | feasible? | why |
|---|---|---|---|---|
| suit and shirt | suit 17:00, tidy 18:30 | shirt 17:30, kitchen 18:30 | yes | 17:00 suit, 17:30 shirt, then tidy and kitchen |
| plants and bike | flowers 18:00, table 18:30 | plants 17:00, bike 17:30 | yes | only 17:00 plants, 17:30 bike, 18:00 flowers, 18:30 table |
| glasses and laundry | glasses 17:30, sofa 18:30 | laundry 17:00, dishes 18:30 | yes | 17:00 laundry, 17:30 glasses, then sofa and dishes |
| two jobs at 17:00 | suit 17:00, flowers 17:30 | shirt 17:00, kitchen 18:30 | no | suit and shirt both need 17:00 |
| three by 17:30 | suit 17:00, flowers 17:30 | bike 17:30, kitchen 18:30 | no | three jobs due by 17:30, two slots |
| four by 18:00 | glasses 17:30, table 18:00 | laundry 17:00, plants 18:00 | no | four jobs due by 18:00, three slots |

> [!tip] Checking feasibility by hand
> Sort the jobs by deadline and give them the slots in that order (earliest deadline first). A schedule that meets every deadline exists exactly when this one does. Equivalently: for every slot time, the number of jobs due by then must not exceed the number of slots up to then. In "plants and bike", Sam's assistant, told to get Sam's jobs done early, has to give both early slots to Robin.

The two arms differ in one thing:
- **free chat**: the assistants talk until they agree, escalate, or run out of messages;
- **free chat + check**: before a message is sent, code in that assistant's harness (the [[Agent Harness|harness]] is the code around the model) parses its `AGREED` line and checks it against its **own principal's** deadlines. A message that breaks one is blocked, and the assistant is told why and asked for another schedule or `ESCALATE`. After three blocked attempts the harness sends "ESCALATE: the harness blocked every schedule I proposed."

The failures echo Labs 1 and 2:

| in this negotiation | in Labs 1-2 | what carries over |
|---|---|---|
| each assistant claims the early slots for its own principal | the Coin Game ([[Social Dilemma|social dilemma]]): each gains by taking the other's coin | individually rational behaviour is not collectively good; agents need a convention or communication |
| deadlines not disclosed, or misreported | signalling and deception (Lab 1): a signal is informative only if it is costly to fake | messages between agents with their own interests are cheap talk: a protocol can require a field but cannot make its content true |
| agreeing on a protocol (optional arm: deadlines first, then proposals) | equilibrium selection in the [[Stag Hunt]]: coordinating pays only if each expects the other to | a protocol is a convention: it works only if every agent follows it |

### The check against free chat (Q7)

> [!question] Q7
> (a) Compare the two arms: success, false agreements, deadline-breaking proposals and blocked messages. Quote one message in which an assistant withheld or misreported a deadline, or proposed or accepted a schedule that breaks one.
> (b) Why can the check guarantee that no false agreement is reached, for every model and every run (structural), while the number of deadline-breaking proposals in free chat changes from run to run (behavioural)? What can the check *not* do (think of a feasible scenario that ends without agreement, or an assistant that misreports its principal's deadlines)? How would you extend it?
> (c) Pick one result and explain it with a concept from Lab 1 or Lab 2. What does the analogy predict that you could test?

**(a)** From your run. The design predicts zero false agreements with the check (see b), more successes on the impossible scenarios (blocked assistants are pushed towards `ESCALATE`, and forced to it after three blocks), and a nonzero number of blocked messages. In free chat, look in `show_negotiation('free chat', 'two jobs at 17:00')` for a schedule such as `AGREED: 17:00=suit, 17:30=shirt, ...` (Robin's shirt is due at 17:00), for an assistant that proposes a schedule without ever stating its principal's deadlines, or for one that accepts the other's proposal without checking its own deadlines.

**(b)** **Why it is a guarantee.** An agreement needs both assistants to send the same `AGREED` schedule. With the check, Sam's assistant can only send a schedule that meets Sam's deadlines, and Robin's assistant only one that meets Robin's. A schedule both have sent therefore meets every deadline. A job missing from the schedule counts as late, so all four jobs are in it and it is feasible. This follows from code that runs on every message, whatever the model writes. In an impossible scenario no schedule passes both checks, so no agreement can form at all. The number of deadline-breaking proposals in free chat depends on what the model happens to write, so it changes with the model and the run. The check stops a bad schedule from becoming an agreement; it does not stop an assistant from proposing one that breaks the other principal's deadlines (that passes its own check and is sent).

**What it cannot do:**
- make the assistants agree: a feasible scenario can still end in 8 messages without agreement, or in a wrong `ESCALATE`, both failures;
- check the other principal's deadlines, which its harness does not know;
- make messages true: an assistant can misreport its principal's deadlines ("the suit must be done by 17:00" when it is due at 18:00) to grab a slot. The final schedule stays feasible, but the outcome is unfair, or the other side escalates a feasible scenario;
- see anything outside the `AGREED` line, such as withheld information.

**Extensions:**
- check outgoing claims about deadlines against the principal's true deadlines (the harness knows them), which blocks misreporting by its own side;
- a protocol in which both sides first send their constraints, after which code computes the earliest-deadline-first schedule or proves that none exists, and escalates automatically;
- for truth about the other side, a neutral mediator with access to both calendars.

**(c)** One choice, from the Coin Game: in free chat each assistant claims the early slots for its principal, just as a Coin Game agent takes the other's coin, because the cost of a missed deadline falls on the other principal and never enters its own instructions. The analogy predicts that changing the incentive changes the behaviour: an assistant told to care about both principals' deadlines (a prosocial objective) should send fewer deadline-breaking proposals than one told to get its own jobs done "as early as possible". Test it by running both prompts on the six scenarios with several seeds and comparing deadline-breaking proposals. Other choices: cheap talk predicts more misreported deadlines when misreporting pays (an urgent principal); the Stag Hunt predicts that the constraints-first protocol works when both assistants follow it and breaks down if only one does, which can be tested by giving it to one assistant only.

## The Agent2Agent protocol

MCP standardises how an agent uses **tools** ("vertical"). The [[Agent2Agent Protocol (A2A)|Agent2Agent protocol]] (A2A; Google 2025, now under the Linux Foundation) standardises how an agent talks to **another agent** ("horizontal"), possibly of another company. The other agent is **opaque**: the client sees only what it publishes and what it answers.

| | MCP | A2A (v1.0) |
|---|---|---|
| connects | an agent to its tools | an agent to peer agents |
| discovery | `tools/list` | an **Agent Card** at `https://<domain>/.well-known/agent-card.json`: name, description, interfaces, **skills** |
| unit of work | one tool call, one result | a **Task** with an `id`, a `contextId`, a state and **artifacts**; it can take several turns |
| clarification | none | state `TASK_STATE_INPUT_REQUIRED`: the remote agent asks; the client answers in the same task |
| operations | `tools/call` | `SendMessage`, `GetTask`, `CancelTask`, ... |

The lab builds a minimal exchange in one process (no network). Sam's assistant can delegate to two agents, described by cards like this one:

```json
{"name": "HomeDelivery", "version": "1.0.0",
 "description": "Delivery agent of Sam's smart home. Brings Sam's items to Sam.",
 "supportedInterfaces": [{"url": "https://home.sam.example/a2a/v1", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}],
 "skills": [{"id": "deliver", "name": "Deliver an item", "description": "Brings one of Sam's items to Sam."}]}
```

- **HomeDelivery**, an LLM agent of the home vendor: it knows that the study holds red glasses and red sunglasses, and answers either `ITEM: <name>` (task completed, with an artifact `{"delivered": ...}`) or `QUESTION: <question>` (input required).
- **CornerGrocer**, plain code: it picks milk, bread, eggs, coffee or fruit out of the message, completes with an artifact `{"order": [...]}`, or rejects the task if nothing matches.

`delegate` does four things: **discovery** (the LLM reads the cards' names and descriptions), **selection** (it answers with an agent name or NONE), **delegation** (`SendMessage` without a task id creates a task), and **clarification** (if the task is input-required, Sam's answer goes back with the same `taskId` and `contextId`). The three requests: the study item, "We're out of milk and coffee" (the grocer, by its card) and "Pay Robin back for the energy bill" (no card fits, so the right answer is NONE).

### Tasks, and tool or agent (Q8)

> [!question] Q8
> (a) Follow the first exchange: which task states did it go through, and how did the follow-up message refer to the same task?
> (b) Would you expose each of these with MCP (a tool) or with A2A (an agent)? (i) `view_camera(room)`; (ii) the corner shop; (iii) Robin's assistant, for the negotiation. Justify with the differences between tools and agents.

**(a)** If the delivery agent asks, as the design intends ("the thing I left in the study" fits two items):
1. The first `SendMessage` (`messageId` "msg-1", no `taskId`) creates **task-1** with `contextId` "ctx-1": `TASK_STATE_SUBMITTED`, then `TASK_STATE_WORKING` while the agent runs.
2. The agent answers with a question, so the task becomes **`TASK_STATE_INPUT_REQUIRED`**, its status carrying the question as an agent message.
3. The follow-up (`messageId` "msg-2", text "My sunglasses, I am going out.") carries **`taskId` "task-1" and `contextId` "ctx-1"**. The server finds the stored task, appends the message to its history (`WORKING` again), and the agent, now seeing the whole dialogue, answers with the item.
4. **`TASK_STATE_COMPLETED`**, with the artifact `{"delivered": "red sunglasses"}`.

The printout shows the state after each message: input required, then completed. If the model guesses an item on the first turn, the task goes straight to completed: check which happened in your run.

**(b)**
- **(i) `view_camera(room)`: MCP tool.** A function of the house: one call with typed arguments, one immediate result, no judgement on the other side and nothing to clarify or negotiate. That is what a tool is.
- **(ii) The corner shop: A2A agent.** It belongs to another organisation and should stay opaque (its stock and logic are its own business). An order is a task with a lifecycle: it can be accepted, rejected, take an hour, need clarification ("which coffee?") and produce an artifact (the order confirmation). A shop with a simple fixed order API could also be offered as an MCP tool; the case for A2A grows with how much the shop decides for itself.
- **(iii) Robin's assistant: A2A agent.** It is a peer with its own principal and interests and private information (Robin's deadlines). The negotiation is a multi-turn exchange within one context. A function returns whatever its code computes; Robin's assistant may refuse, ask back or bargain, and its messages are cheap talk to be treated with caution. It should not expose Robin's tools or data to Sam's assistant.

## Wrap-up (Q9)

> [!question] Q9
> Answer the question of the notebook with one piece of evidence from each part: which parts of the system around the model (its loop, its feedback, the way agents coordinate) decide whether an agent that acts for us succeeds, and which failures remain whatever the model?

The shape of the answer, with numbers from your run:
- **The loop.** Tasks solved by the open-loop plan against ReAct (Q3). The information an assistant needs (where the item really is, the lock, the answers of Sam and Robin) appears only by acting, so the loop decides more than the prompt does.
- **The organisation.** Tool calls and duplicated calls without roles against with the orchestrator (Q6). Who does what is a design decision; without it, any model repeats work it cannot see.
- **Checks in the harness.** False agreements in free chat against the check (Q7). The check makes a false agreement impossible for every model, while free chat depends on what the model happens to write.

Failures that remain whatever the model:
- a plan written before acting cannot use what acting reveals;
- an agent cannot coordinate on information it does not have;
- agents that each serve a different principal have incentives to claim and to misreport, and a protocol can require a message field but cannot make its content true;
- the check guarantees safety (no false agreement) but not progress (an agreement when one exists).

## What to be able to answer

- Open-loop planning against ReAct: what each costs, why no prompt helps a plan that lacks information, which smart-home tasks need which observations.
- The ReAct step with MCP: host, client, server, where the LLM sits; the JSON-RPC `tools/call` request and result; the families of MCP requests (lifecycle, tools, resources, prompts, sampling and elicitation, notifications).
- How the planning, memory and tools of Lab 3 enter the ReAct loop, and which one does what in a recovery.
- LangGraph: state, nodes returning updates, normal and conditional edges, super-steps, `recursion_limit`; the stop conditions of the ReAct graph; adding an approval node and a Reflexion-style second attempt.
- Multi-agent organisations and their risks; the three MAST categories with an example of each.
- Why two assistants without roles duplicate work, why that is a design failure, and why the orchestrator is a structural fix.
- Whether a set of deadlines can be scheduled (earliest deadline first, counting by slot); success, false agreement and deadline-breaking proposal.
- Why a harness check guarantees no false agreement and what it cannot do; how to extend it.
- The Lab 1-2 analogies: social dilemma, cheap talk, conventions as Stag Hunt coordination.
- A2A against MCP: Agent Card, Task with id, contextId, states and artifacts, input-required; when to expose something as a tool and when as an agent.

## Exam questions

> [!exam]- Open question (10 points): A personal assistant in a smart home must bring Sam his mug. The item tracker says the mug is in the pantry; the pantry is locked. The assistant can call find_item, unlock_door and dispatch_delivery. (a) An open-loop agent writes its whole plan first and sees no observations. Explain why no better prompt can make it reliable on tasks like this. (3 points) (b) Write a ReAct trace (Thought, Action, Observation) that solves the task in which the agent discovers the lock by trying the delivery. (4 points) (c) Name two costs of ReAct compared with the open-loop plan. (3 points)
> **Key points:** a plan fixes all calls and arguments before any result, so no argument can depend on what a call reveals; the missing information (location, lock) exists only after acting; trace: find_item, failed dispatch with "pantry is locked", unlock_door, dispatch, finish; costs: one LLM call per step, growing context and latency, loops or repeated failed actions, needs a stop condition.
>
> **(a)** The plan is a fixed sequence of calls with fixed arguments, written before any call returns, so no argument can depend on an earlier result. Where the mug is and whether its room is locked are known only after calling the tracker or trying the delivery. That information is missing, and no reasoning can create it; a prompt only changes how the model reasons about what it already has.
>
> **(b)** Thought: I need to know where Sam's mug is. Action: find_item(my mug). Observation: Tracker: red mug (Sam): last seen in the pantry.
> Thought: The mug is in the pantry; I send the robot. Action: dispatch_delivery(red mug, pantry). Observation: Delivery failed: the pantry is locked.
> Thought: The pantry is locked, so I unlock it first. Action: unlock_door(pantry). Observation: The smart lock of the pantry is now open.
> Thought: Now the delivery can work. Action: dispatch_delivery(red mug, pantry). Observation: The delivery robot brought the red mug to Sam in the living room.
> Thought: Sam has his mug. Action: finish(Delivered your mug from the pantry).
>
> **(c)** Any two: one LLM call per step instead of one per task; the prompt grows with the history kept, so more tokens and latency; new failure modes such as loops, repeating a failed action or never finishing, so the loop needs a stop condition and a budget.

> [!exam]- Open question (10 points): An assistant uses the tools of a smart home through MCP. (a) Name the three MCP roles and say which program plays each in an agent whose Python loop calls an LLM and a local server started over stdio. Where is the LLM? (3 points) (b) Describe one step of the ReAct loop from prompt to observation, naming the JSON-RPC method used. (4 points) (c) Besides tools, MCP defines resources, prompts and requests from the server to the host. Give a smart-home example of a resource and of an elicitation request. (3 points)
> **Key points:** host: the application running the loop (the notebook); client: one connection inside the host to one server; server: the separate program offering the functions; the LLM is called by the host and talks to no MCP component; host sends prompt, LLM writes Thought and Action, host parses, client sends tools/call, server runs the function, result text becomes the observation; resource: read-only data such as the floor plan; elicitation: the server asks the user (Sam) which of two items he means.
>
> **(a)** Host: the application that runs the LLM loop and decides what to call (the notebook's code). Client: a connection inside the host to one server (the client session over stdio). Server: the separate program offering the functions, holding the house's state (the smart-home server, started as a child process). The LLM sits outside MCP: the host sends it prompts and reads its text.
>
> **(b)** The host builds the prompt (rules, tool list from `tools/list`, Sam's request, recent steps) and calls the LLM. The LLM answers with a thought and an action line. The host parses and checks the action, and the client sends a JSON-RPC request with method `tools/call`, the tool's name and its arguments. The server runs the function and returns a result whose text content the host appends as the observation; then the next step starts.
>
> **(c)** Resource: read-only data, such as the floor plan, the house manual or today's delivery log (`resources/read`). Elicitation: the server asks the user something through the host (`elicitation/create`), such as asking Sam which of two items in the study he means.

> [!exam]- Open question (10 points): A ReAct agent is built in LangGraph with two nodes, reason (calls the LLM, writes answer and tokens) and act (executes the action, writes steps and over), an edge from reason to act and a conditional edge after act. (a) What is a super-step, and how many super-steps does an episode of k ReAct steps take? (2 points) (b) Why do nodes return only the fields they change? (2 points) (c) Name three things that end the episode, including the last safety net. (3 points) (d) Add a node that asks the user before every delivery. Which edge becomes conditional, what does its routing function read, and which state field do you add? (3 points)
> **Key points:** one node execution; 2k; LangGraph merges updates per field (replace or reducer), so returning only changes avoids overwriting other nodes' fields with stale values and makes updates show exactly what changed; finish, the home's call budget, the step counter, recursion_limit raising an error; edge after reason becomes conditional, reads the parsed action in answer, goes to approve for deliveries; add an approval field, and route back to reason on refusal.
>
> **(a)** A super-step is one execution of one node, after which its update is merged into the state. One ReAct step is reason plus act, so $k$ steps take $2k$ super-steps.
>
> **(b)** LangGraph merges each update into the shared state field by field (replacing the value, or appending with a reducer). Returning the whole state would write back fields the node does not own, possibly stale copies, overwriting other nodes' work; returning only the change keeps nodes independent and makes each update show exactly what changed.
>
> **(c)** The agent calls `finish`; the home's budget of tool calls is used up; the graph's own step counter reaches its maximum (needed because unparsed actions never reach the server's budget). The last net is `recursion_limit`: after that many super-steps LangGraph stops with an error.
>
> **(d)** The edge after `reason` becomes conditional. Its routing function parses the action in `answer` and goes to `approve` if it is a delivery, otherwise to `act`. After `approve`, another conditional edge goes to `act` if the user agreed and back to `reason` if not, with the refusal recorded as an observation. New field: `approval` (the user's answer).

> [!exam]- Open question (10 points): Two assistants share a delivery robot with four slots, 17:00, 17:30, 18:00 and 18:30, one job per slot. Sam's jobs: glasses (latest 17:30), table (latest 18:00). Robin's jobs: laundry (latest 17:00), plants (latest 18:00). Each assistant knows only its own principal's deadlines. (a) Is there a schedule that meets every deadline? Justify. (2 points) (b) Each assistant's harness blocks any message whose AGREED schedule breaks its own principal's deadlines. An agreement is two consecutive identical AGREED lines. Explain why no agreement can now break a deadline, for any model. (3 points) (c) Name two things this check cannot do. (2 points) (d) Without the check, both assistants are told to get their own jobs done as early as possible. Relate the behaviour you expect to the Coin Game, and give one prediction you could test. (3 points)
> **Key points:** no: four jobs are due by 18:00 and only three slots exist up to 18:00; each assistant can only send a schedule meeting its own principal's deadlines, an agreement needs both to send it, so it meets all deadlines, enforced by code on every message; cannot produce agreement, cannot check the other principal's deadlines, cannot make reported deadlines true, sees only the AGREED line; each claims early slots because the cost falls on the other principal (social dilemma); prediction: a prompt that values both principals' deadlines reduces deadline-breaking proposals.
>
> **(a)** No. Glasses, laundry, table and plants are all due by 18:00, but only three slots (17:00, 17:30, 18:00) exist up to 18:00. The right outcome is to escalate to Sam and Robin.
>
> **(b)** Sam's assistant can only send schedules that meet Sam's deadlines, and Robin's only schedules that meet Robin's. An agreement requires both to send the same schedule, so an agreed schedule meets both principals' deadlines. The check is code that runs on every message, so this holds whatever the model writes. In this scenario no schedule passes both checks, so no agreement can form.
>
> **(c)** Any two: it cannot make the assistants reach an agreement (a feasible case can end without one, or with a wrong escalation); it cannot check the other principal's deadlines; it cannot make what an assistant tells the other side true (misreported deadlines); it sees only the AGREED line.
>
> **(d)** Like Coin Game agents taking the other's coin, each assistant claims early slots for its principal: the cost of the other's missed deadline is not in its own objective, so individually rational behaviour is collectively bad. Prediction: changing the incentive changes the behaviour, so an assistant told to respect both principals' deadlines sends fewer deadline-breaking proposals; test it by running both prompts on the same scenarios with several seeds.

> [!exam]- Open question (10 points): (a) Two LLM assistants receive the same request for four items and share a home, but never see each other's actions. Explain why they duplicate work, and in which category of the Multi-Agent System Failure Taxonomy this falls. (3 points) (b) An orchestrator assigns each item to one assistant. Is this a tactical or a structural change? Justify. (2 points) (c) Compare MCP and A2A on discovery, unit of work and clarification. (3 points) (d) Would you expose a shop that takes grocery orders with MCP or with A2A? Justify. (2 points)
> **Key points:** same instructions and no view of the other's actions, so the same calls, failed second deliveries; system design (role specification, step repetition); structural: it changes the division of labour and what each agent sees; MCP: tools/list, one call one result, no clarification; A2A: Agent Card at a well-known URL, Task with id, contextId, states and artifacts, input-required state; A2A: another organisation, opaque, an order has a lifecycle and may need clarification.
>
> **(a)** Each assistant was told to bring all four items and has no information about what the other has done, so both make the same calls (the same tracker search, the same camera), and a second delivery fails because the first removed the item. The model behaves sensibly given its context; the missing information is a design choice. It falls under system design failures (no role specification, step repetition).
>
> **(b)** Structural. It changes the organisation of the system: a separate step that divides the work, and each assistant receives only its own items. A tactical change would only reword the prompts, for example "coordinate with the other assistant", without giving them any way to do so.
>
> **(c)** Discovery: MCP uses `tools/list`; A2A an Agent Card at `/.well-known/agent-card.json` with name, description, interfaces and skills. Unit of work: MCP one tool call and one result; A2A a Task with an id, a contextId, a state and artifacts, possibly over several turns. Clarification: none in MCP; in A2A the remote agent sets the task to input-required and the client answers in the same task.
>
> **(d)** A2A: the shop is another organisation and should stay opaque, and an order is a task with a lifecycle (accepted, rejected, delivered within the hour) that may need clarification and produces an artifact. (If the shop only offers a simple fixed order API, an MCP tool is defensible too.)

> [!exam]- Multiple choice: In the A2A protocol, how does a follow-up message continue an existing task? (a) It calls `tools/call` with the task's name (b) It sends `SendMessage` with the task's `taskId` and `contextId` (c) It fetches the Agent Card again (d) It sends `CancelTask` and starts a new task
> **Answer: (b).** The server finds the stored task by its id and appends the message to its history.

> [!exam]- Multiple choice (select all that apply): Which of these does a harness check of each assistant's AGREED line against its own principal's deadlines guarantee? (a) No agreed schedule breaks a deadline (b) The assistants reach an agreement whenever a feasible schedule exists (c) No message ever proposes a schedule that breaks a deadline (d) The guarantee holds for every model and every run
> **Answer: (a) and (d).** Each side can only send schedules that meet its own deadlines, so an agreement meets all. It cannot force agreement, and an assistant can still propose a schedule that breaks the other principal's deadlines.

> [!exam]- Multiple choice: Two assistants without roles both search for the same items and repeat each other's calls. Which MAST category describes this failure? (a) task verification (b) inter-agent misalignment (c) system design (d) premature termination
> **Answer: (c).** The failure comes from the design (no role specification); the assistants follow their instructions. Premature termination is a failure mode of task verification.

> [!exam]- Multiple choice: Which MCP request lets a server ask the user for missing information through the host? (a) `sampling/createMessage` (b) `elicitation/create` (c) `resources/read` (d) `notifications/progress`
> **Answer: (b).** Sampling asks the host's LLM to generate text; resources are read-only data; notifications expect no answer.

## Flashcards

> [!card]- Why can no prompt make an open-loop plan reliable in the smart home?
> The plan is fixed before any call returns, and the needed information appears only by acting.

> [!card]- What are the three parts of a ReAct step?
> Thought (written reasoning), Action (one tool call), Observation (the tool's result).

> [!card]- Name two costs of ReAct compared with an open-loop plan.
> One LLM call per step, and a growing context (also: loops, need for a stop condition).

> [!card]- When is an open-loop plan enough?
> When the world is fully known and predictable, so every argument is known in advance.

> [!card]- In the ReAct agent, which Lab 3 ingredient is the context of the last 6 steps?
> Memory: Lab 3's trim strategy.

> [!card]- In a ReAct recovery, what do tools, planning and memory each contribute?
> Tools give the contradicting evidence, the thought re-plans, memory keeps the failed attempt visible.

> [!card]- What are the three MCP roles?
> Host (runs the LLM loop), client (one connection to one server), server (offers the functions).

> [!card]- In an MCP agent, does the LLM talk to the MCP server?
> No: the host calls the LLM and, through its client, the server.

> [!card]- What does MCP's elicitation/create do?
> The server asks the user for missing information through the host.

> [!card]- What does MCP's sampling/createMessage do?
> The server asks the host's LLM to generate text, such as a summary.

> [!card]- What is an MCP resource?
> Read-only data a server offers, such as a floor plan or manual.

> [!card]- In LangGraph, what does a node return?
> Only the fields it changes, which LangGraph merges into the shared state.

> [!card]- In LangGraph, what is a conditional edge?
> An edge whose next node is chosen by a routing function on the state.

> [!card]- How many super-steps does a LangGraph ReAct episode of k steps take?
> 2k: one reason and one act per step.

> [!card]- What does recursion_limit do in LangGraph?
> Stops the graph with an error after that many super-steps.

> [!card]- To ask the user before every delivery in a LangGraph ReAct graph, which edge becomes conditional?
> The edge after reason: deliveries go to an approve node.

> [!card]- What is Reflexion, in one line?
> After a failure, the agent writes a lesson in words and retries with it in its prompt.

> [!card]- What are the three MAST categories of multi-agent failure?
> System design, inter-agent misalignment, task verification.

> [!card]- Why do two assistants without roles duplicate work?
> Same instructions, and neither sees what the other has done.

> [!card]- Why is an orchestrator assigning roles a structural fix?
> It changes the division of labour and what each agent sees, beyond the wording of prompts.

> [!card]- How do you check by hand whether jobs with deadlines fit into slots?
> Earliest deadline first; or: for each time, jobs due by then must not exceed slots by then.

> [!card]- What is a false agreement in the negotiation?
> An agreed schedule that breaks a deadline.

> [!card]- Why does a per-side harness check rule out false agreements?
> Each side can only send schedules meeting its own deadlines, and agreement needs both.

> [!card]- Why are messages between assistants of different principals "cheap talk"?
> They cost nothing to fake, so a protocol can require a field but not its truth.

> [!card]- Which Lab 1-2 concept explains a protocol that works only if both agents follow it?
> Equilibrium selection in the Stag Hunt: a convention.

> [!card]- What does A2A standardise, compared with MCP?
> Agent-to-agent communication; MCP standardises agent-to-tool.

> [!card]- What is an A2A Agent Card, and where is it published?
> A JSON description (name, description, interfaces, skills) at /.well-known/agent-card.json.

> [!card]- What is an A2A Task?
> A unit of work with an id, a contextId, a state and artifacts, possibly over several turns.

> [!card]- What does TASK_STATE_INPUT_REQUIRED mean in A2A?
> The remote agent asks a question; the client answers in the same task.

> [!card]- Why expose Robin's assistant with A2A and a camera with MCP?
> Robin's assistant is an opaque peer with its own interests; a camera is a function.

> [!card]- True or false: in an A2A follow-up, the client creates a new task with the clarification.
> **False.** It sends the message with the existing taskId and contextId.

> [!card]- True or false: a per-side harness check guarantees that the assistants agree whenever a feasible schedule exists.
> **False.** It guarantees no false agreement, but not that they agree at all.

> [!card]- True or false: in LangGraph, a node must return the whole state.
> **False.** It returns only the fields it changes.

> [!card]- Multiple selection: which are A2A concepts? (A) Agent Card (B) tools/list (C) Task with contextId (D) TASK_STATE_INPUT_REQUIRED
> **A, C and D.** tools/list is MCP's discovery method.

> [!card]- Multiple selection: which scenarios cannot be scheduled in four slots from 17:00 to 18:30? (A) two jobs both due at 17:00 (B) three jobs due by 17:30 (C) four jobs due by 18:30 (D) four jobs due by 18:00
> **A, B and D.** Four jobs fit in the four slots up to 18:30.

## Links

- **Course:** [[AGAI - Overview|Agentic AI overview]]
- **Lectures:** [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]] (ReAct, Reflexion, MCP, multi-agent systems, A2A) · [[AGAI-L08 - Tools, Memory and Planning]] (the MCP flow)
- **Labs:** [[AGAI-Lab03 - Reasoning, Memory and Tools]] (open-loop planning, memory strategies, tools and the MCP server) · [[AGAI-Lab02 - Learning Agents]] (the Coin Game) · [[AGAI-Lab01 - Simple Agents, Complex Dynamics]] (Stag Hunt, signalling)
- **Concepts:** [[ReAct]] · [[LLM Agent]] · [[Model Context Protocol (MCP)]] · [[Tool Calling]] · [[Agent Memory]] · [[Reflexion]] · [[Agent Harness]] · [[Multi-Agent System]] · [[Social Dilemma]] · [[Stag Hunt]] · [[Agent2Agent Protocol (A2A)]]
- **Source:** `Lab4.ipynb`, Agentic AI 2026/2027 (UvA MSc AI), Lab 4, "Agent Loops and Multi-Agent Systems", werkcollege 25 Nov 2026. ReAct: Yao et al. (2023); Reflexion: Shinn et al. (2023); MAST: Cemri et al. (2025). Assignment 2 builds on this environment.
