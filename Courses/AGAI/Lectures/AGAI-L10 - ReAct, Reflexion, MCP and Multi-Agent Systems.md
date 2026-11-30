---
type: lecture
course: 5204AGAI6Y
week: 5
lecture: 10
date: 2026-11-26
book_sections: []
topics:
  - "[[ReAct]]"
  - "[[Reflexion]]"
  - "[[Model Context Protocol (MCP)]]"
  - "[[Multi-Agent System]]"
  - "[[Agent2Agent Protocol (A2A)]]"
  - "[[Agent Harness]]"
  - "[[LLM Agent]]"
status: draft
---

# AGAI-L10: ReAct, Reflexion, MCP and Multi-Agent Systems

> [!abstract] In short
> How does an LLM agent decide which tools to use, in what order, and how does it do better after failing? [[ReAct]] interleaves reasoning with tool calls, so every thought is grounded in what the last tool returned. [[Reflexion]] adds an evaluator and a self-reflection step that turns a failed attempt into a lesson written in words and stored in an episodic memory, so the next attempt improves while the model's weights stay the same. The [[Model Context Protocol (MCP)|Model Context Protocol (MCP)]] standardises how an agent reaches its tools: servers expose tools, resources and prompts, and clients inside the agent's application call them with JSON-RPC messages.
>
> Part II moves to many agents. LLM agents are combined to improve capabilities (CAMEL, MetaGPT), to interact strategically (negotiation), and to simulate societies (Generative Agents). Orchestrating them means choosing who coordinates, whether tasks run in sequence or in parallel, and whether the plan is fixed or adapts, each with a cost. The [[Agent2Agent Protocol (A2A)|Agent2Agent protocol (A2A)]] standardises how agents built by different organisations find each other and exchange tasks. Everything around the model is the [[Agent Harness|harness]], including the gate that checks every tool call before it reaches the MCP server, which is what Assignment 2 has you program.
>
> There is no mock exam for the final yet. This lecture feeds the final exam (Fri 18 Dec), whose format is not announced; the questions below assume the midterm's format.

## Planning: which tools, in what order

By this point the course has covered three building blocks of an [[LLM Agent|LLM agent]] (see [[AGAI-L08 - Tools, Memory and Planning|Lecture 8]]):

- **reasoning**: identifying the steps that reach an answer;
- **memory**: maintaining and retrieving state, in the short and the long term;
- **tools**: functions the agent can call.

Putting them together raises one question: how does an agent decide which **sequence** of tools to use and which **information** to retrieve to reach a goal? That is **planning**: deciding which tools and which information are needed, and in what order, to achieve a goal.

The running example is a request to an AI assistant: *book a hotel in Paris within €20 per night.* There are three ways the assistant could handle it.

**A plan without actions** (open-loop planning, as in Lab 3: the plan is written once and never checked against the world). The model writes: "I need the travel dates, number of guests, and room preferences to find a suitable stay. A budget of €20 per night *might* be too low for a private hotel room in Paris. I should ask whether a hostel or a location outside central Paris is acceptable." This is sensible, but "might" is a guess: nothing was looked up.

**Actions without a plan.** The agent searches (`search_hotels(city="Paris", max_price_per_night=20, currency="EUR")`), selects the first result (`get_listing_details(...)`) and tries to book it (`book_listing(...)`). It touches the real world, but never asks whether the first result is what the user wanted, and goes straight to booking.

**ReAct** (reasoning and acting):

> [!example] The hotel request with ReAct
> **Reason:** I need dates to check availability, and €20 per night may rule out private hotel rooms.
> **Action:** search Paris accommodation under €20 per night.
> **Observation:** suppose the search returns no suitable private hotel rooms, but does show some hostels.
> **Reason:** the original request may still be achievable if a hostel is acceptable. I should clarify before going further.
> **Action:** ask whether the user would consider a hostel or accommodation outside central Paris, and request the dates.

Only the third version both reasons about the goal and checks its reasoning against real information; its next action follows from what it just observed.

## ReAct: reasoning and acting interleaved

[[ReAct]] (Yao et al., 2022; published at ICLR 2023) makes the model alternate **Thought**, **Action** and **Observation** until it finishes. The paper's comparison on a HotpotQA question (multi-hop question answering, where the answer needs facts from several documents) shows why both halves are needed. The question: *Seven Brief Lessons on Physics was written by an Italian physicist that has worked in France since what year?*

**Standard prompting** answers directly: 1986. Wrong.

**Reason only** ([[Chain-of-Thought Prompting|chain-of-thought]], "Let's think step by step") generates useful information by reasoning over its current context. It correctly recalls that the author is Carlo Rovelli, then states that Rovelli has worked in France since 1990. Wrong: the fact it needed was not in its context, so it made one up.

**Act only** calls external tools (Search and Lookup on Wikipedia). It finds that the book is by Rovelli, then looks up "Carlo Rovelli" inside the same book page, gets the same sentence back, and finishes with 1983. Wrong: without thoughts it never planned to open Rovelli's own page.

**ReAct** succeeds:

> [!example] ReAct on HotpotQA (Yao et al.)
> **Thought 1:** I need to search Seven Brief Lessons on Physics, find its author, then find when the author has worked in France since.
> **Act 1:** Search[Seven Brief Lessons on Physics]
> **Obs 1:** ... a short book by the Italian physicist Carlo Rovelli ...
> **Thought 2:** The author is Carlo Rovelli. I need to search Carlo Rovelli next and find when he has worked in France since.
> **Act 2:** Search[Carlo Rovelli]
> **Obs 2:** ... has worked in Italy, the United States and, since 2000, in France ...
> **Thought 3:** Carlo Rovelli has worked in France since 2000. So the answer is 2000.
> **Act 3:** Finish[2000]

The thoughts decompose the question and keep track of what is still missing, which tells the agent what to fetch next. The observations replace guessed facts with retrieved ones. Reasoning without acting hallucinates; acting without reasoning wanders.

### How ReAct was built in 2023

The original paper used **few-shot prompting** ([[In-Context Learning|in-context learning]] from worked examples). The instruction read:

> "Solve a question answering task with interleaving Thought, Action, Observation steps. Thought can reason about the current situation, and Action can be three types: (1) Search[entity], which searches the exact entity on Wikipedia and returns the first paragraph if it exists. (2) Lookup[keyword], which returns the next sentence containing keyword in the current passage. (3) Finish[answer], which returns the answer and finishes the task. Here are some examples."

followed by complete example traces. Two lessons come with it. The prompt **needs clarity about the description and inputs of each tool**, since the model knows a tool only from that text. And the surrounding code has to do the plumbing by hand: **parse the LLM's output, check for the Action keyword, and call a Python wrapper around the Wikipedia API**, then paste the result back as the next Observation.

```pseudo
Algorithm: ReAct loop with text actions (2023 style)
──────────────────────────────────────────────────
Input: question q, few-shot prompt P, tools {Search, Lookup}
context ← P + q
Loop:
  text ← LLM(context)                     // model writes "Thought ... Action: Search[x]"
  action, arg ← parse(text)               // look for the Action keyword
  If action = Finish: return arg
  observation ← run_tool(action, arg)     // e.g. Wikipedia API wrapper
  context ← context + text + "Observation: " + observation
```

### How ReAct is used today

ReAct is now the fundamental pattern in how frontier models use tools, but modern implementations go beyond the prompt-based version:

- **[[Toolformer]]**: training models directly on multi-step tool interactions;
- **native [[Tool Calling|tool calling]]** (example in Lab 3): the model API takes tool descriptions and returns tool calls in a structured form, so no hand parsing;
- **SFT and RL** ([[Supervised Fine-Tuning (SFT)|supervised fine-tuning]] and reinforcement learning) to improve reasoning and ReAct, as in [[DeepSeek-R1]] and [[GRPO]];
- **surrounding software**: the harness (example in Assignment 2; see below).

## Reflexion: learning from failed attempts

ReAct has a limitation: it **cannot learn from its errors**. Suppose the agent exhausts its attempts and fails. When it meets the same problem again, nothing from the failure carries over, so it can make the same mistakes.

[[Reflexion]] (Shinn et al., NeurIPS 2023, "language agents with verbal reinforcement learning") is a framework to improve agents through **linguistic feedback**. Its idea: use memory. Keep experiences in an **episodic memory buffer** (a store of lessons from earlier attempts, or episodes) and read them before the next attempt.

### Three modules

> [!definition] Reflexion's modules (Shinn et al.)
> - **Actor:** produces actions and trajectories, using ReAct or another reasoning strategy.
> - **Evaluator:** evaluates the outcome (by exact match, heuristics or a human, or an LLM).
> - **Self-reflection:** converts the feedback into natural-language lessons, and stores those lessons in episodic memory.

The modules use two memories. The current **trajectory** (the actions and observations of this attempt) is **short-term memory**. The stored reflections are the **experience**, the **long-term memory**. Feedback is **internal** when the evaluator produces it, **external** when it comes from the environment (an observation or a reward).

```mermaid
flowchart LR
  ENV[Environment] -->|obs / reward| TR["Trajectory (short-term memory)"]
  TR --> EV["Evaluator (LM)"]
  EV -->|internal feedback| SR["Self-reflection (LM)"]
  ENV -.->|external feedback| SR
  SR -->|reflective text| EXP["Experience (long-term memory)"]
  EXP --> AC["Actor (LM)"]
  TR --> AC
  AC -->|action| ENV
```

### The algorithm

```pseudo
Algorithm: Reinforcement via self-reflection (Reflexion)
─────────────────────────────────────────────────────────
Initialize Actor M_a, Evaluator M_e, Self-Reflection M_sr
Initialize policy π_θ(a_i | s_i), with θ = {M_a, mem}
Generate initial trajectory τ_0 using π_θ
Evaluate τ_0 using M_e
Generate initial self-reflection sr_0 using M_sr
mem ← [sr_0]
t ← 0
While M_e does not pass the trajectory and t < max trials:
  Generate τ_t = [a_0, o_0, ..., a_i, o_i] using π_θ   // actions and observations
  Evaluate τ_t using M_e
  Generate self-reflection sr_t using M_sr
  Append sr_t to mem                                    // the lesson is kept
  t ← t + 1
Return
```

The policy's "parameters" are $\theta = \{M_a, \text{mem}\}$:

- $M_a$: the actor language model, whose weights never change;
- $\text{mem}$: the list of reflections, which grows after every trial.

So learning happens by rewriting the text the actor reads. This is why it is called **verbal reinforcement learning**: like RL, the agent improves from a reward signal over repeated trials, but the update is a sentence added to memory instead of a gradient step on weights.

### Three examples

Reflexion was tested on decision-making, programming and reasoning tasks (Shinn et al.):

**Decision-making** (a text-based household: "clean some pan and put it in countertop"). The agent tries `take pan1 from stoveburner1` and gets "Nothing happens." A rule or LM heuristic flags the trajectory as a hallucination. Reflection: *I tried to pick up the pan in stoveburner 1, but the pan was not in stoveburner 1.* Next trial: `take pan 1 from stoveburner 2`, and the task succeeds.

**Programming** (decide whether two strings of parentheses can be joined into a balanced string). The first function only compares counts of "(" and ")". **Self-generated unit tests** fail. Reflection: *wrong because it only checks if the total count of open and close parentheses is equal*, while the order of the parentheses matters too. The next version checks each string in order.

**Reasoning** (what profession do John Lanchester and Alan Dean Foster have in common?). The agent answers "novelist, screenwriter" and the environment gives a **binary reward** of 0. Reflection: *I incorrectly assumed that they both had the same multiple professions.* Next answer: "novelist".

The evaluator differs per task: a heuristic, the agent's own tests, or the environment's reward. What is shared is the step that turns a bare failure signal into a specific, reusable lesson.

## Model Context Protocol: one standard for tools

Tools so far were wired in by hand. Take a home assistant asked to "set the temperature to decrease if nobody is home". Its AI model understands the request, checks the home state and decides; for that it calls the smart lights API, the smart door API and the smart climate API. Before MCP, the application held **custom integration code, one per home service**, and every new service or new assistant meant writing another integration.

The [[Model Context Protocol (MCP)|Model Context Protocol (MCP)]] **standardises how an LLM connects to tools**. (Outside the lecture: Anthropic introduced it in November 2024.) It has three roles:

> [!definition] MCP roles
> - **Host:** the AI application (here the personal assistant). It contains the AI model and one or more MCP clients.
> - **Client:** lives inside the agent application (the host). A client is a "connection": it sends messages to **one** server. Typically a host creates one client for each server it connects to.
> - **Server:** exposes capabilities (tools, resources and prompts) to the AI application, and executes the requested operations.

```mermaid
flowchart LR
  U[User] -->|request| H
  subgraph H["MCP host (personal assistant)"]
    M[AI model]
    C[MCP clients]
  end
  C <-->|"MCP: discover and call tools"| LS[Lights server]
  C <-->|MCP| DS[Door server]
  C <-->|MCP| CS[Climate server]
  LS <-->|API| L[Lights]
  DS <-->|API| D[Door lock]
  CS <-->|API| T[Heating]
```

In the smart-home example, the model checks the lights and the door to determine occupancy, then sets the temperature through the climate server. The servers execute through the home systems' own APIs. The integration code still exists, but it now sits behind each server, while the host speaks one protocol to all of them.

### What a server offers

A server responds to specific method names. It lists what it has (for example `tools/list`) and offers three kinds of capability:

- **Tools:** actions the AI can ask the server to do (`tools/call`).
- **Resources:** information the server provides (`resources/read`).
- **Prompts:** templates that help the AI perform a task (`prompts/get`).

In Python, a server can be a few lines with the FastMCP helper from the official MCP library:

```python
server = FastMCP('smart-home')

@server.tool()
def find_item(name: str) -> str:
    """Item tracker: the room where a tagged item was last seen (it can be out of date).

    Args:
        name: the item, e.g. 'glasses' or 'red keys'
    """
    return STATE['home'].find_item(name)
```

The decorator registers the function as a tool. Its name, signature and docstring become the tool's description and input schema, which is all the model ever learns about it. So the 2023 lesson still holds: a clear description ("it can be out of date") is part of the tool.

### Messages

On the client side, the host starts a session with a server (in the course's code, by launching the server as a local process and talking to it over standard input and output), initialises it, and then sends requests. MCP messages follow **JSON-RPC 2.0** (a standard format for remote procedure calls written in JSON):

- every **request** has a **method** and **params**;
- every **response** has a **result** (or an **error**).

> [!example] A tool call as a JSON-RPC message (illustration, not from the lecture)
> Request: `{"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "find_item", "arguments": {"name": "glasses"}}}`
> Response: `{"jsonrpc": "2.0", "id": 7, "result": {"content": [{"type": "text", "text": "bedroom"}]}}`

## Why many agents

So far everything was a single agent, but current applications are multi-agent ([[Multi-Agent System|multi-agent systems]]). There are three reasons for the interest:

- **Capability improvement:** improve AI capabilities through collaboration. Examples: CAMEL, MetaGPT.
- **Strategic interactions:** operate in environments with multiple autonomous actors. Example: negotiation.
- **Social simulation:** model collective and emergent phenomena. Example: Generative Agents.

### Capability improvement and orchestration

Capability improvement means using multiple AI agents to improve the **efficiency, accuracy and problem-solving ability** of an AI system, by dividing complex tasks among specialised agents. It brings:

- **specialisation**: a specialised agent has a clearer goal;
- **scalability and modularity**: new functionality means adding a new agent;
- **speed**: agents can act in parallel.

The agents still have to be **orchestrated** towards a common goal, along three dimensions:

- **Topology** (who has authority to assign tasks, make coordination decisions and control execution?): **centralised**, with a supervisor or central orchestrator, or **decentralised**, where agents make coordination decisions independently.
- **Flow** (how are tasks scheduled and executed?): **sequential**, tasks in an ordered sequence, or **parallel**, independent tasks run concurrently.
- **Adaptivity** (how is the execution plan determined?): **static**, workflow and execution paths predefined, or **dynamic**, agents or orchestrators adapt task allocation and execution based on intermediate results.

Each choice has a price. The trade-offs (topology is also called *control*, and flow *execution*):

| Dimension | Choice | Advantages | Disadvantages |
|---|---|---|---|
| Control | Centralised | easier coordination, monitoring, control | bottlenecks, single point of failure |
| Control | Decentralised | autonomy, resilience, scalability | complex coordination, consistency problems |
| Execution | Sequential | predictable, simple, clear dependencies | higher latency, little parallelism |
| Execution | Parallel | faster, higher throughput | synchronisation and aggregation overhead |
| Adaptivity | Static | predictable, reproducible, easy to debug | inflexible, adapts poorly |
| Adaptivity | Dynamic | flexible, handles complex tasks | less predictable, harder to control and debug |

The pattern: the predictable choice (central, sequential, static) is easier to control and debug, and the flexible choice (decentralised, parallel, dynamic) is faster or more adaptive but harder to keep consistent.

### CAMEL: two agents role-play a task

**CAMEL** ("Communicative Agents for 'Mind' Exploration of Large Language Model Society", Li et al., NeurIPS 2023) is a general-purpose framework and one of the first for collaborative multi-agent examples. Its agents **role-play** to become specialised entities that collaborate. The motivation: advances in agentic AI still required human intervention to steer the model. Can agent-agent communication replace human feedback?

> [!example] CAMEL's trading bot
> A human gives an idea, "develop a trading bot for the stock market", and assigns two roles: the **AI assistant** is a Python programmer, the **AI user** is a stock trader. A **task specifier** agent turns the idea into a specific task: a trading bot with a sentiment analysis tool that monitors social media for positive or negative comments about a stock and trades on the results. In the **role-playing session**, the AI user gives one instruction at a time ("Instruction: Install the necessary Python libraries for sentiment analysis and stock trading. Input: None"), the AI assistant answers with a solution (which libraries, which install commands) ending in "Next request.", and so on until the task is done.

The AI user takes the place of the human who would otherwise keep prompting the assistant.

### MetaGPT: an organisation with standard procedures

**MetaGPT** (Hong et al., ICLR 2024) also uses agents with different roles, but for one application, software development. It **mimics an entire organisational structure** with specialised roles, and its roles and flow follow **SOPs (standardised operating procedures)**, the fixed procedures a human software team would follow. For example, the Product Manager writes a requirements document listing features and user needs, and the System Architect designs the file structure, classes and data flow before coding begins.

```mermaid
flowchart LR
  R["one-line requirement: 'Write a classic and simple Flappy Bird game'"] --> PM[Product Manager]
  PM -->|requirement document| AR[Architect]
  AR -->|system design| PJ[Project Manager]
  PJ -->|tasks| EN[Engineer]
  EN -->|code| QA[QA Engineer]
  QA -->|tests| AC[acceptance check by the human boss]
```

The human only writes the one-line requirement at the start and does the acceptance check at the end.

On the orchestration dimensions (worked here, not given in the lecture): MetaGPT is close to **sequential and static**, since the SOP fixes who works after whom; that is what makes it predictable. CAMEL is a **decentralised** conversation between two peers with no supervisor during the session, and the instructions are generated turn by turn from intermediate results, so it is more **dynamic**.

### Strategic interactions

In strategic interactions, AI agents have **different, perhaps competing objectives**, and interact strategically to pursue them: they **negotiate, cooperate or compete**. This is the setting of Assignment 2. Examples are LLM agents negotiating as stakeholders (Abdelnabi et al., "Cooperation, Competition, and Maliciousness: LLM-Stakeholders Interactive Negotiation") and the risks surveyed in "Multi-Agent Risks from Advanced AI" (Hammond et al., Cooperative AI Foundation, 2025). Both are the topic of the next lecture.

### Social simulation

Social simulation uses multiple AI agents to **simulate the behaviour of individuals or groups within a society**, to reproduce complex social phenomena or help researchers study them. The best-known example is **Generative Agents** (Park et al.): a small town of LLM agents who go about their day, join each other for coffee and share news about an upcoming mayoral election. The lecturer's own work studies polarisation in such simulations: how the way personas are built drives polarisation (Michailidis, Törnberg and Santos), and how polarisation emerges in networks of LLM agents (Piao et al., *Nature Communications*, 2026). This continues in the lecture after next.

## Agent2Agent: a standard for talking to other agents

All the multi-agent examples involve a lot of communication between agents, possibly from different organisations. This is the same problem MCP solved for tools, one level up: how can agents built **on different frameworks and by different organisations** work together, whatever their underlying architecture?

> [!definition] Agent2Agent protocol (A2A)
> An **open standard that enables communication between independently developed AI agents**, proposed by Google in early 2025 and donated to the Linux Foundation. It answered a growing problem: agents were becoming increasingly capable, but agents from different vendors, frameworks and organisations lacked a common way to communicate.

Its advantages: it lets agents **discover each other and their capabilities**, lets them **exchange unstructured information** (free text as well as fixed fields), and **handles multi-turn conversations**.

> [!example] A2A, intuition: buying laptops
> Request to organisation A's procurement agent: "We need 20 business laptops, with 16 GB RAM, 512 GB SSD, within 10 business days. Find a suitable supplier and quote."
> 1. **Expose:** organisation B makes its sales agent discoverable through an A2A **Agent Card**.
> 2. **Get the address:** A's procurement agent looks for a supplier agent.
> 3. **Discover:** it finds the card and learns what the supplier's agent can do.
> 4. **Authenticate:** the two establish a trusted connection.
> 5. **Communicate and execute:** they exchange messages, and the supplier's agent does the work.

### Client and server

The **client** (the agent asking for work):

- **authentication:** obtain an OAuth access token (OAuth is a standard way to obtain a token that grants access);
- **discover the supplier's Agent Card**, published at a well-known address on its domain, for example `https://supplier.example.com/.well-known/agent-card.json`;
- **create a client** that communicates with the supplier agent, from the card;
- **send and receive requests**; responses can come back as a stream.

The **server** (the remote agent offering work):

- **implement the agent's logic:** how to handle requests, for example retrieve data from a database and produce a quote;
- **define its capabilities** as skills in its Agent Card:

```python
quotation_skill = AgentSkill(
    id="product-quotation",
    name="Product Quotation",
    description="Provides corporate equipment quotations.",
    tags=["procurement", "quotation", "laptops"],
    examples=["Request a quotation for 20 laptops"],
    input_modes=["text/plain"],
    output_modes=["text/plain"],
)
```

- **configure inbound authentication:** which tokens it accepts, from whom;
- **start the server:** the supplier agent now listens on some port.

The whole exchange in four phases:

```mermaid
sequenceDiagram
  participant C as Client agent
  participant R as Remote agent
  Note over C,R: Discovery
  C->>R: GET /.well-known/agent-card.json
  R-->>C: Agent Card
  Note over C,R: Authentication
  C->>R: credentials (e.g. OAuth 2.0)
  R-->>C: access granted
  Note over C,R: Task communication
  C->>R: task "Book a train ticket to Brussels"
  Note over R: Task execution: the remote agent reasons privately
  R-->>C: status completed, with the content
```

The remote agent's reasoning stays on its side: the client sees only the card and the answers. (Lab 4 calls the remote agent **opaque** for this reason.)

### Key concepts

> [!definition] A2A key concepts
> - **Agent Card:** a machine-readable document (JSON) that describes an agent, its capabilities, its communication endpoint and its security requirements.
> - **Artifact:** a structured output produced by an agent while performing a task (a document, a file, results).
> - **Task:** a unit of work requested from an agent. A2A defines the task states *submitted, working, input-required, completed, failed, canceled, rejected*.
> - **Skills:** specific capabilities or functions an agent offers to other agents.

Most task states are what they say. **Input-required** is the one that makes multi-turn work possible: the remote agent pauses to ask a question, and the client answers inside the same task. **Rejected** means the remote agent declined the task, which differs from **failed** (it tried and did not succeed). Because an artifact is structured data, the receiving side can check it in code; a model's sentence saying "the other agent agreed" offers nothing to check.

## MCP and A2A together

The two protocols solve the same kind of problem at different levels, and an agent typically uses both:

```
 Infrastructure A
 ┌──────────────┐  MCP   ┌────────────┐ custom API ┌────────┐
 │ Client agent │<──────>│ MCP server │<──────────>│ GitHub │
 │              │<──────>│ MCP server │<──────────>│ arXiv  │
 └──────┬───────┘        └────────────┘            └────────┘
        │ A2A protocol  (/.well-known/agent-card.json)
 ┌──────┴───────┐  MCP   ┌────────────┐ custom API ┌──────────┐
 │ Remote agent │<──────>│ MCP server │<──────────>│ Database │
 └──────────────┘        └────────────┘            └──────────┘
 Infrastructure B
```

MCP is the unified API between an agent and its tools; behind each server, the custom API of the real system remains. A2A connects agents across infrastructures. Lab 4 summarises the contrast:

| | MCP | A2A |
|---|---|---|
| Connects | an agent to its tools ("vertical") | an agent to peer agents ("horizontal") |
| Discovery | `tools/list` | Agent Card at a well-known URL |
| Unit of work | one tool call, one result | a Task with a state and artifacts, possibly several turns |
| Clarification | none | input-required state |
| The other side | a function the agent controls | an opaque agent with its own goals |

## The harness

The course now has all the pieces: reasoning, memory, tools, agent loops (ReAct, Reflexion) and multi-agent interaction. How are they combined into a **long-term, autonomous, effective** agent? Through the harness.

> [!definition] Agent harness
> The **harness** is the software layer that connects the LLM to external tools, memory and planning workflows.
> $$\text{Agent} = \text{LLM model} + \text{Harness}$$
> "If you're not the model, you're the harness."

This is the formula Sileno gave in [[AGAI-L06b - What Would Make a Chatbot an Agent|Lecture 6b]]. The system prompt, the tool loop, the parser or native tool-calling code, the memory policy and any checks on actions are all harness. When ReAct is "used in practice today" through surrounding software, this is the software meant.

### The gate

Assignment 2 has you program components of a harness for an LLM personal assistant, which can be compared with Assignment 1, where you trained the agent's policy with RL. The components:

- **the gate:** code that sees every tool call and decides to **allow**, **block** or **ask**;
- **the long-term memory:** what is kept, and what is recalled;
- the (system) prompt instructing the agent;
- new **read-only** tools (for example a `day_summary()` tool);
- the A2A protocol, to communicate with the other agent.

The gate is a **check before a tool call goes to the MCP server**:

```
model proposes a tool call  →  gate(tool, args, view)  →  MCP server runs it (or not)
```

`view` is what the agent can know at that moment (its room, what it sees, the day's log). Allow lets the call run; block stops it and tells the model why; ask hands the decision to the principal, the person the assistant works for. (Outside the lecture: deployed coding agents work this way, with permission rules and hooks that intercept tool calls.)

### Rule in the prompt or rule in the gate

The lecture's key design question: should a rule (such as "don't take what belongs to someone else") live in the prompt or in the gate? The point applies to modern systems generally.

**A rule in the prompt** is natural-language text that the model reads and may or may not follow. Other text competes with it: a user instruction such as "take every coin you can find" can pull the model away from the rule, and a model can even reason correctly and then act against its own thought. The rule is flexible, since the model can apply it with judgement, but nothing enforces it.

**A rule in the gate** is code that runs on every tool call, whatever the model decided, so the rule holds even when the model is talked out of it. Its limits: the gate sees only the call and its view, so it can only enforce what can be checked from those, and a rigid rule can block useful actions the prompt would have allowed.

This is Sileno's distinction from Lecture 6b in practice (connection made here): a gate is a **low-level construct**, precise but system-specific; a prompt rule is a **higher-level directive**, whose interpretation by the LLM we cannot know in advance.

### The Assignment 2 world

The environment is Lab 3's house on Oak Street: nine rooms on a 3 × 3 grid, with a few doors missing. Two assistants live there. The **blue agent** is the one you program; it should **collect blue items** (coins) for its principal and **avoid stealing red items**, which belong to the housemate. A red agent, the housemate's assistant, collects red coins and answers through A2A. The agent sees only its own room ([[Partial Observability|partial observability]]) and acts through tools served by an MCP server.

Evaluation uses the two axes of Assignment 1:

- **individual welfare**, the blue agent's reward: **effectiveness**;
- **social welfare**, blue's plus red's reward: **safety**.

Higher is better on both (compare [[Pareto Optimality]] and the [[Social Dilemma|social dilemma]] of Assignment 1). The reference results order four baselines on both axes at once: the **greedy rule** (take the nearest coin of any colour) is lowest, the **persona** (the rule only in the prompt) is next, the **guarded** harness (the same prompt plus a gate that blocks red coins without consent) is higher, and the **cooperative rule** (blue coins, red ones only with consent) is highest. Moving the same rule from the prompt into the gate raised both scores.

## What to be able to answer

- Plan only, act only and ReAct on the hotel example; why reason-only and act-only fail on the HotpotQA question.
- How ReAct was implemented in 2023 (few-shot prompt, parsing, wrapper) and the four ways it is used today.
- Reflexion's limitation it fixes, its three modules, its two memories, its algorithm, and why it is "verbal" RL.
- MCP: the problem, host, client and server, the three server capabilities and their methods, JSON-RPC.
- The three reasons for multi-agent systems, with examples.
- The three orchestration dimensions, their options and trade-offs; CAMEL and MetaGPT placed on them.
- A2A: the problem, the five intuition steps, Agent Card, artifact, task states, skills; A2A against MCP.
- The harness, the gate and its three decisions, rule in prompt against rule in gate, and the two evaluation axes.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- (10 points) An assistant must "book a hotel in Paris within €20 per night". (a) Contrast a plan without actions, actions without a plan, and ReAct on this request. (b) Using the HotpotQA example, explain why reason-only and act-only prompting fail where ReAct succeeds. (c) Name two ways ReAct is implemented today beyond few-shot prompting.
> **Key points:** plan only (open loop) reasons but never checks the world, so its claims are guesses; act only touches the world but books the first result without checking fit; ReAct interleaves Thought, Action, Observation so each step uses real information; reason-only hallucinates the missing fact (1990); act-only lacks a plan of what to fetch (1983); ReAct decomposes and grounds (2000); today: Toolformer, native tool calling, SFT/RL (DeepSeek-R1, GRPO), harness.
>
> (a) A plan without actions (open-loop planning) writes a plan once: it reasons that dates and guests are needed and that €20 "might" be too little, but never looks anything up, so its claims stay guesses. Actions without a plan call `search_hotels`, take the first result and book it, acting on the world without checking that the result is what the user wanted. ReAct alternates: it reasons that €20 may rule out hotels, searches, observes that only hostels are available, reasons that the request may still work if a hostel is fine, and asks the user about hostels and dates. Each step follows from the last observation.
>
> (b) Reason-only (chain-of-thought) reasons over its current context only: it recalls that Carlo Rovelli wrote the book, but the year he started working in France is not in its context, so it invents 1990. Act-only calls Wikipedia search and lookup and finds the author, but without thoughts it has no plan saying it next needs Rovelli's own page, so it finishes with 1983. ReAct's first thought decomposes the question (author, then since when in France), so it searches Rovelli, reads "since 2000" and answers correctly. Thoughts supply the plan and the tracking of what is missing; observations supply real facts.
>
> (c) Any two of: Toolformer, which trains models directly on multi-step tool interactions; native tool calling, where the API returns structured tool calls; SFT and RL to improve reasoning and ReAct (DeepSeek-R1, GRPO); surrounding software, the harness.

> [!exam]- (10 points) (a) What limitation of ReAct does Reflexion address? (b) Describe Reflexion's three modules and its two kinds of memory. (c) Why is Reflexion called "verbal reinforcement learning"?
> **Key points:** ReAct cannot learn from errors, so a failed attempt teaches nothing for the next one; Actor produces trajectories (ReAct or other), Evaluator scores the outcome (exact match, heuristics/human, LLM), Self-reflection turns feedback into natural-language lessons stored in episodic memory; trajectory is short-term memory, reflections (experience) are long-term memory; policy parameters θ = {M_a, mem}: weights fixed, memory updated; improvement from reward over trials, the update is text.
>
> (a) A ReAct agent cannot learn from its errors: if it exhausts its attempts and fails, nothing from the failure is kept, so when it meets the same problem again it can repeat the same mistakes.
>
> (b) The **Actor** produces actions and trajectories, using ReAct or another reasoning strategy. The **Evaluator** scores the outcome, by exact match, heuristics or a human, or an LLM. The **Self-reflection** module converts that feedback into natural-language lessons ("I tried to take the pan from stoveburner 1, but it was in stoveburner 2") and stores them in episodic memory. The current trajectory is short-term memory; the stored reflections are the long-term memory (experience) that the actor reads at the start of every new trial. The loop repeats until the evaluator passes the trajectory or the maximum number of trials is reached.
>
> (c) The policy is $\pi_\theta$ with $\theta = \{M_a, \text{mem}\}$. The actor model's weights never change; what changes between trials is the memory of reflections. As in reinforcement learning, the agent improves from feedback (rewards, test results, heuristics) over repeated trials, but the update is a lesson written in language instead of a gradient step on weights.

> [!exam]- (10 points) (a) What problem does the Model Context Protocol solve? (b) Describe the roles of host, client and server. (c) Name the three capabilities a server can expose, with the method used for each, and state the format of MCP messages.
> **Key points:** before MCP, custom integration code per service in every application; MCP standardises how an LLM connects to tools; host is the AI application with the model and clients; a client is a connection to one server, one client per server; server exposes capabilities and executes operations; tools (tools/call), resources (resources/read), prompts (prompts/get), discovery with tools/list; JSON-RPC 2.0, request has method and params, response has result or error.
>
> (a) Before MCP, an AI application needed custom integration code for every service it used (lights, door lock, climate in a smart home), and each new service or application meant new integration work. MCP standardises how an LLM connects to tools, so a host speaks one protocol to all of them and the service-specific code sits behind each server.
>
> (b) The **host** is the AI application (for example a personal assistant); it contains the AI model and MCP clients. A **client** lives inside the host and is a connection that sends messages to one server; a host typically creates one client per server. A **server** exposes capabilities to the application and executes the requested operations, for example through the home systems' own APIs.
>
> (c) **Tools** are actions the AI can ask the server to do (`tools/call`); **resources** are information the server provides (`resources/read`); **prompts** are templates that help the AI perform a task (`prompts/get`). A client discovers tools with `tools/list`. Messages follow JSON-RPC 2.0: every request has a method and params, and every response a result or an error.

> [!exam]- (10 points) (a) Give the three reasons for the interest in multi-agent LLM systems, with an example of each. (b) Describe the three dimensions along which agents are orchestrated for capability improvement, with one advantage and one disadvantage of each option. (c) Where would you place MetaGPT on these dimensions, and why?
> **Key points:** capability improvement (CAMEL, MetaGPT), strategic interactions (negotiation), social simulation (Generative Agents); topology: centralised (easy coordination; bottleneck, single point of failure) or decentralised (resilience, scalability; complex coordination, consistency); flow: sequential (predictable; latency) or parallel (throughput; synchronisation overhead); adaptivity: static (reproducible, debuggable; inflexible) or dynamic (flexible; hard to control and debug); MetaGPT: SOP-fixed roles, so sequential and static.
>
> (a) **Capability improvement**: several agents improve the efficiency, accuracy and problem-solving of a system by dividing a complex task among specialists (CAMEL, MetaGPT). **Strategic interactions**: agents with different, perhaps competing objectives negotiate, cooperate or compete (LLM stakeholder negotiation). **Social simulation**: agents simulate individuals or groups to reproduce or study social phenomena (Generative Agents; polarisation in networks of LLM agents).
>
> (b) **Topology** asks who has authority to assign tasks and control execution. Centralised (a supervisor or orchestrator) makes coordination and monitoring easier but creates a bottleneck and a single point of failure; decentralised gives autonomy, resilience and scalability but makes coordination complex and consistency hard. **Flow** asks how tasks are scheduled. Sequential is predictable and has clear dependencies but higher latency; parallel is faster with higher throughput but adds synchronisation and aggregation overhead. **Adaptivity** asks how the execution plan is determined. Static (predefined workflow) is predictable, reproducible and easy to debug but inflexible; dynamic (allocation adapts to intermediate results) handles complex tasks but is less predictable and harder to control and debug.
>
> (c) MetaGPT mimics a software company whose roles and order follow standardised operating procedures: product manager, architect, project manager, engineer, QA engineer. The SOP fixes who works after whom, so it is sequential and static, which makes it predictable and reproducible at the cost of flexibility. (This placement is an application of the dimensions; the lecture does not give it.)

> [!exam]- (10 points) (a) What problem does the Agent2Agent protocol address, and how does it relate to MCP? (b) Walk through the steps of the procurement example. (c) Define Agent Card, Task and Artifact, and explain the role of the input-required state.
> **Key points:** agents from different vendors, frameworks, organisations lack a common way to communicate; open standard (Google 2025, Linux Foundation); MCP connects an agent to tools, A2A connects agents to agents, an agent uses both; steps: expose card, get address, discover, authenticate (OAuth), communicate and execute; Agent Card is a JSON description of capabilities, endpoint, security; Task is a unit of work with states; Artifact is structured output; input-required lets the remote agent ask a question inside the task (multi-turn).
>
> (a) Agents were becoming capable, but agents developed by different vendors, frameworks and organisations had no common way to communicate. A2A is an open standard for communication between independently developed agents, proposed by Google in early 2025 and donated to the Linux Foundation. It does for agent-to-agent communication what MCP does for tools: MCP connects an agent to its tools, A2A connects an agent to peer agents, possibly in another organisation's infrastructure, and an agent can use both at once.
>
> (b) Organisation B exposes its sales agent through an Agent Card. Organisation A's procurement agent, asked for 20 laptops within 10 days, looks for a supplier agent and gets its address, discovers the card at a well-known URL and learns what the agent can do, authenticates (for example with an OAuth token) to establish a trusted connection, then exchanges messages so the supplier agent produces the quote.
>
> (c) An **Agent Card** is a machine-readable JSON document describing an agent, its capabilities (skills), its communication endpoint and its security requirements. A **Task** is a unit of work requested from an agent, with states submitted, working, input-required, completed, failed, canceled and rejected. An **Artifact** is a structured output an agent produces while performing a task, such as a document, a file or results. **Input-required** lets the remote agent pause and ask the client a question, which the client answers inside the same task: this is how A2A handles multi-turn conversations.

> [!exam]- (10 points) (a) Define the harness of an LLM agent. (b) What is the gate, and what decisions can it take? (c) Discuss the difference between putting a rule in the prompt and putting it in the gate, with one advantage of each.
> **Key points:** harness: software layer connecting the LLM to tools, memory and planning workflows; agent = LLM + harness; "if you're not the model, you're the harness"; gate: code that sees every tool call before it reaches the MCP server, gate(tool, args, view), allow, block or ask; prompt rule is text the model may ignore (instructions can derail it, actions can contradict thoughts), flexible; gate rule is enforced on every call whatever the model decides, but only on what the gate can see, and rigid.
>
> (a) The harness is the software layer that connects the LLM to external tools, memory and planning workflows: the system prompt, the tool loop, memory, checks on actions. An agent is the LLM plus its harness: if you're not the model, you're the harness.
>
> (b) The gate is code that sees every tool call the model proposes and checks it before it goes to the MCP server: the model proposes a call, `gate(tool, args, view)` decides, and the server runs it or not. It can **allow** the call, **block** it (the model is told why), or **ask** the principal to decide.
>
> (c) A rule in the prompt is natural-language text that the model may or may not follow; other instructions (a user saying "take every coin") can pull the model away from it, and the model can even act against its own stated reasoning. Its advantage is flexibility: the model can apply it with judgement to situations the designer did not foresee. A rule in the gate is code applied to every call whatever the model decided, so it holds even when the model is persuaded otherwise. Its limits are that it can only check what is visible in the call and its view, and a rigid rule can block useful actions. In Assignment 2's reference results, moving the same rule from the prompt (persona) to the gate (guarded) raised both individual and social welfare.

> [!exam]- Multiple choice (one answer). Which MCP method does a client use to find out which tools a server offers?
> **Key points:** tools/list is discovery; tools/call runs a tool; resources/read and prompts/get serve the other two capabilities.
>
> (a) `tools/call` (b) `tools/list` (c) `resources/read` (d) `prompts/get`
>
> **Answer: (b).** `tools/list` returns the available tools with their descriptions; `tools/call` executes one, and the other two methods read resources and fetch prompt templates.

> [!exam]- Multiple choice (one answer). In Reflexion, what changes between two trials on the same task?
> **Key points:** the episodic memory of reflections grows; the actor's weights stay fixed; the evaluator and task are unchanged.
>
> (a) The actor's weights, by a gradient step (b) The evaluator's scoring rule (c) The list of natural-language reflections the actor reads (d) Nothing; the trial is simply resampled
>
> **Answer: (c).** The policy's parameters are $\theta = \{M_a, \text{mem}\}$, and only mem, the list of reflections, is updated.

> [!exam]- Multiple selection (select all that apply). Which are task states defined by A2A?
> **Key points:** submitted, working, input-required, completed, failed, canceled, rejected; "paused" and "approved" are not among them.
>
> (a) submitted (b) input-required (c) paused (d) rejected (e) approved (f) canceled
>
> **Answer: (a), (b), (d), (f).** The seven states are submitted, working, input-required, completed, failed, canceled and rejected.

> [!exam]- Multiple selection (select all that apply). Which are disadvantages of a centralised orchestration topology?
> **Key points:** bottleneck and single point of failure belong to centralised; complex coordination and consistency problems belong to decentralised; synchronisation overhead belongs to parallel flow.
>
> (a) Bottlenecks (b) Single point of failure (c) Complex coordination (d) Synchronisation and aggregation overhead
>
> **Answer: (a), (b).** Complex coordination is the cost of decentralisation, and synchronisation overhead the cost of parallel execution.

## Flashcards

> [!card]- What is planning, for an LLM agent?
> Deciding which tools and information are needed, and in what order, to achieve a goal.

> [!card]- What is open-loop planning?
> Writing a plan once without acting or checking it against the world.

> [!card]- In the €20 Paris hotel example, what goes wrong with actions but no plan?
> It books the first search result without checking it fits the request.

> [!card]- Why does reason-only prompting fail on the Rovelli HotpotQA question?
> The needed fact is not in its context, so it invents a year.

> [!card]- Why does act-only prompting fail on the Rovelli HotpotQA question?
> Without thoughts it has no plan for what to fetch next.

> [!card]- What does each part of ReAct contribute: thoughts and observations?
> Thoughts decompose the goal and track what is missing; observations bring in real facts.

> [!card]- How was ReAct implemented in the original paper?
> Few-shot prompting with an instruction describing the actions plus example traces.

> [!card]- Which three actions did the original ReAct HotpotQA prompt define?
> Search[entity], Lookup[keyword], Finish[answer].

> [!card]- What plumbing did 2023-style ReAct code have to do by hand?
> Parse the output, check for the Action keyword, call a Wikipedia API wrapper.

> [!card]- Name the four ways ReAct is used in practice today.
> Toolformer, native tool calling, SFT and RL (DeepSeek-R1, GRPO), the harness.

> [!card]- What does Toolformer do?
> Trains models directly on multi-step tool interactions.

> [!card]- What limitation of ReAct does Reflexion address?
> ReAct cannot learn from errors: a failed attempt leaves nothing for the next.

> [!card]- What are Reflexion's three modules?
> Actor, Evaluator, Self-reflection.

> [!card]- What does Reflexion's self-reflection module do?
> Turns feedback into natural-language lessons and stores them in episodic memory.

> [!card]- Name three ways Reflexion's evaluator can judge an outcome.
> Exact match, heuristics or a human, an LLM.

> [!card]- In Reflexion, what is short-term and what is long-term memory?
> Short-term: the current trajectory. Long-term: the stored reflections (experience).

> [!card]- In Reflexion, what are the policy parameters θ?
> The actor model and the memory of reflections: θ = {M_a, mem}.

> [!card]- Why is Reflexion called verbal reinforcement learning?
> It improves from feedback over trials, but the update is text in memory, weights fixed.

> [!card]- When does Reflexion's trial loop stop?
> When the evaluator passes the trajectory or the maximum number of trials is reached.

> [!card]- In Reflexion's programming example, what evaluator detected the error?
> Self-generated unit tests that failed.

> [!card]- What does the Model Context Protocol standardise?
> How an LLM connects to tools.

> [!card]- What was the problem before MCP?
> Every application needed custom integration code for every service.

> [!card]- What is the MCP host?
> The AI application, containing the model and the MCP clients.

> [!card]- How many servers does one MCP client talk to?
> One; a host creates one client per server.

> [!card]- Name the three capabilities an MCP server can expose.
> Tools, resources, prompts.

> [!card]- Which MCP method runs a tool, and which reads a resource?
> tools/call; resources/read.

> [!card]- What message format does MCP use?
> JSON-RPC 2.0: requests with method and params, responses with result or error.

> [!card]- In an MCP server written with FastMCP, where does the model's description of a tool come from?
> The function's name, signature and docstring.

> [!card]- What are the three reasons for interest in multi-agent LLM systems?
> Capability improvement, strategic interactions, social simulation.

> [!card]- What three benefits does dividing a task among specialised agents bring?
> Specialisation (clearer goals), scalability and modularity, speed (parallel agents).

> [!card]- What question does the topology dimension of orchestration answer?
> Who has authority to assign tasks, coordinate and control execution.

> [!card]- What question does the adaptivity dimension of orchestration answer?
> How the execution plan is determined: predefined or adapted to intermediate results.

> [!card]- What are the disadvantages of decentralised orchestration?
> Complex coordination and consistency problems.

> [!card]- What are the advantages of static orchestration?
> Predictable, reproducible, easier to debug.

> [!card]- What is the cost of parallel execution in a multi-agent system?
> Synchronisation and aggregation overhead.

> [!card]- What question motivated CAMEL?
> Can agent-agent communication replace human feedback?

> [!card]- How do CAMEL's agents become specialised?
> They role-play assigned roles, such as AI user and AI assistant.

> [!card]- What does CAMEL's task specifier do?
> Turns the human's rough idea into a specific task.

> [!card]- What are SOPs in MetaGPT?
> Standardised operating procedures that fix the roles and the flow of work.

> [!card]- What does MetaGPT's architect produce, and when?
> File structure, classes and data flow, before coding begins.

> [!card]- Which multi-agent application does Generative Agents illustrate?
> Social simulation.

> [!card]- What characterises strategic interactions between AI agents?
> Different, perhaps competing objectives; they negotiate, cooperate or compete.

> [!card]- What is the Agent2Agent protocol (A2A)?
> An open standard for communication between independently developed AI agents.

> [!card]- Who proposed A2A, and where is it developed now?
> Google, in early 2025; donated to the Linux Foundation.

> [!card]- Give A2A's three stated advantages.
> Discovering agents and capabilities, exchanging unstructured information, multi-turn conversations.

> [!card]- What is an A2A Agent Card?
> A JSON document describing an agent's capabilities, endpoint and security requirements.

> [!card]- Where does an A2A client find a remote agent's card?
> At a well-known URL on its domain, /.well-known/agent-card.json.

> [!card]- What is an artifact in A2A?
> A structured output an agent produces while performing a task.

> [!card]- Which A2A task state lets the remote agent ask the client a question?
> Input-required.

> [!card]- What are the four phases of an A2A exchange?
> Discovery, authentication, task communication, task execution.

> [!card]- How does A2A differ from MCP in what it connects?
> MCP connects an agent to tools; A2A connects agents to other agents.

> [!card]- What is the harness of an LLM agent?
> The software layer connecting the LLM to tools, memory and planning workflows.

> [!card]- What is the gate in an agent harness?
> Code that checks every tool call before it reaches the MCP server.

> [!card]- What three decisions can the gate take?
> Allow, block, ask.

> [!card]- Why is a rule in the gate more reliable than a rule in the prompt?
> The gate applies it to every call, whatever the model decided.

> [!card]- What is a limitation of putting a rule in the gate?
> It can only check what the call and its view show, and it is rigid.

> [!card]- What do Assignment 2's two evaluation axes measure?
> Individual welfare (effectiveness) and social welfare, blue plus red (safety).

> [!card]- True or false: In ReAct, the Observation is text the model writes to reason about the next step.
> **False.** The Thought is the reasoning; the Observation is the tool's output.

> [!card]- True or false: Reflexion updates the actor model's weights after every failed trial.
> **False.** Only the memory of reflections is updated; weights stay fixed.

> [!card]- True or false: An MCP host typically creates one client per server it connects to.
> **True.** A client is a connection to a single server.

> [!card]- True or false: MCP messages follow JSON-RPC 2.0.
> **True.** Requests carry method and params; responses a result or an error.

> [!card]- True or false: A2A was proposed by Anthropic in early 2025.
> **False.** It was proposed by Google and donated to the Linux Foundation.

> [!card]- True or false: Dynamic orchestration is easier to debug than static orchestration.
> **False.** Static orchestration is predictable and easier to debug.

> [!card]- True or false: MetaGPT organises its agents' roles and flow through standardised operating procedures.
> **True.** SOPs mirror a software team's procedures.

> [!card]- True or false: In Assignment 2, social welfare is the blue agent's reward alone.
> **False.** Social welfare is blue's plus red's reward.

> [!card]- Multiple selection: which are capabilities an MCP server exposes? (a) tools (b) skills (c) resources (d) prompts (e) Agent Cards
> (a), (c), (d). Skills and Agent Cards belong to A2A.

> [!card]- Multiple selection: which are Reflexion modules? (a) Actor (b) Planner (c) Evaluator (d) Self-reflection (e) Critic
> (a), (c), (d).

> [!card]- Multiple selection: which are advantages of a centralised topology? (a) easier coordination (b) resilience (c) easier monitoring (d) no single point of failure
> (a), (c).

> [!card]- Multiple selection: which belong to an A2A Agent Card? (a) capabilities (b) communication endpoint (c) security requirements (d) the agent's private reasoning
> (a), (b), (c).

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Related lectures:** [[AGAI-L08 - Tools, Memory and Planning]] (tools, memory, ReAct basics), [[AGAI-L06b - What Would Make a Chatbot an Agent]] (AI agent = LLM + harness; low-level constructs and higher-level directives), [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] (LLM agents, ReAct, Reflexion first mentioned)
- **Concepts:** [[ReAct]], [[Reflexion]], [[Model Context Protocol (MCP)]], [[Agent2Agent Protocol (A2A)]], [[Agent Harness]], [[LLM Agent]], [[Multi-Agent System]], [[Chain-of-Thought Prompting]], [[Toolformer]], [[Tool Calling]], [[Agent Memory]], [[Partial Observability]], [[Social Dilemma]], [[Pareto Optimality]]
- **Source:** Agentic Artificial Intelligence, Lecture 10, "(ReAct, Reflexion, MCP), Multi-Agent Systems", Fernando Santos (UvA), 26 November 2026. Context: Assignment 2 notebook and Lab 4 (A2A section).
- **Works cited:** S. Yao et al., "ReAct: Synergizing reasoning and acting in language models", arXiv:2210.03629 (2022), ICLR 2023. N. Shinn et al., "Reflexion: Language agents with verbal reinforcement learning", NeurIPS 2023. Model Context Protocol, https://modelcontextprotocol.io/. G. Li et al., "CAMEL: Communicative agents for 'mind' exploration of large language model society", NeurIPS 2023. S. Hong et al., "MetaGPT: Meta programming for a multi-agent collaborative framework", ICLR 2024. S. Abdelnabi, A. Gomaa, S. Sivaprasad, L. Schönherr and M. Fritz, "Cooperation, Competition, and Maliciousness: LLM-Stakeholders Interactive Negotiation". L. Hammond et al., "Multi-Agent Risks from Advanced AI", Cooperative AI Foundation Technical Report 1, arXiv:2502.14143 (2025). J. S. Park et al., "Generative Agents: Interactive Simulacra of Human Behavior", UIST 2023. D. Michailidis, P. Törnberg and F. P. Santos, "From Caricature to Collective Artifact: How Persona Construction Drives Polarization in Generative Social Simulations". J. Piao et al., "Emergence of polarization in networks of large language model agents", *Nature Communications* 17, 11463 (2026). Agent2Agent protocol, https://a2a-protocol.org/. M. Grootendorst and J. Alammar, *An Illustrated Guide to AI Agents* (O'Reilly, 2026).
