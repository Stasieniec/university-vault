---
type: lecture
course: 5204AGAI6Y
week: 4
lecture: 7
date: 2026-11-17
book_sections: ["Russell and Norvig, AIMA, Ch 7", "Russell and Norvig, AIMA, Ch 13"]
topics:
  - "[[Knowledge-Based Agent]]"
  - "[[Rational Agent]]"
  - "[[Intelligent Agent]]"
  - "[[Belief State]]"
  - "[[Partial Observability]]"
  - "[[BDI Model]]"
  - "[[CAES Model]]"
  - "[[LLM Agent]]"
  - "[[Multi-Agent System]]"
status: complete
---

# AGAI-L07a: How Agents Decide

> [!abstract] In short
> How does an agent decide what to do? A symbolic (knowledge-based) agent decides by logical inference over a knowledge base. That works only as far as the knowledge base matches the world, and the frame problem, the qualification problem and grounding show why it never fully does. Under uncertainty the agent switches to probability and utility, and picks the action with the highest expected utility given its belief state. A subsymbolic agent learns its knowledge from data and maps percepts straight to actions. Whether LLMs combine the two, and whether agentic AI is AI agents in a multi-agent setting, are left open.
>
> Guest part by Annet Onnes, examined on the final. The likely questions: knowledge base against inference engine, entailment, model checking against theorem proving, the frame and qualification problems, maximum expected utility, symbolic against subsymbolic agents.

## The question: what do decisions tell us about multi-agent dynamics?

The key question of multi-agent systems is **what dynamics can emerge between agents**. Onnes goes one level down: how each agent decides. Knowing that helps form hypotheses about what happens when many agents interact.

She builds on [[AGAI-L06b - What Would Make a Chatbot an Agent|Lecture 6b]]. A symbolic AI agent has a **body**, which provides percepts to the mind and realises actions in the environment, and a **mind**, which controls the body using memory and some form of purpose. Her picture of the mind is the [[BDI Model|BDI]] loop: percepts come in, a reasoning step draws on goals, beliefs, intentions and a **plan library** (the agent's stock of ready-made plans), and actions go out. The [[CAES Model]] from Lecture 6b is the updated framework.

She also reopens the question **"Agentic AI or AI agent: two opposite approaches or not?"**

- **Autonomous agent**: the workflow is governed by the agents. Pictured as a single **AI agent** with its tools.
- **Agentic workflow**: the workflow governs the agents. Pictured as **agentic AI**: several agents around an orchestrator.

She does not answer directly. The last section comes back to it.

## Rational decisions as logic

On the classical view (Aristotle), thinking rationally means following irrefutable reasoning processes. So **a rational decision is a conclusion about what to do that follows from given premises**, and logic is the tool for reaching it.

> [!definition] Rational agent (Russell and Norvig)
> "A **rational agent** is one that acts so as to achieve the best outcome, or when there is uncertainty, the best expected outcome."

Logic handles the first half of this definition. Probability and utility handle the "when there is uncertainty" clause.

## Knowledge-based agents

A **knowledge-based** (symbolic) agent (see [[Knowledge-Based Agent]]) uses logic to be rational. Its central design choice is to **separate the knowledge base from the inference engine**:

- The **knowledge base (KB)** consists of **sentences**, also called **axioms**: statements in a formal language about the world. This is **domain-specific content**.
- The **inference engine** holds **domain-independent algorithms** that work out what follows from the sentences. The agent **queries** what it knows to figure out what to do.

Why separate them: the designer "only" needs to specify **what the agent knows and what its goals are**, and the same inference engine works for any domain. The scare quotes are Onnes's: writing down what the agent knows is the hard part.

Done well, a knowledge-based agent can:

1. **deduce**, to the extent possible, **the state of the world** from its **percept history**;
2. **keep track** of the world efficiently, without going back through the whole percept history for each inference;
3. use **logical inference** to construct **plans** that are **guaranteed** to achieve its **goals**.

Onnes is doubtful about the third. A guarantee derived by logic is only as good as the knowledge base it comes from, and the sections below show why that knowledge base is never quite right.

## Logic: syntax, semantics and entailment

- **Syntax**: the rules for writing sentences, so knowledge can be represented in them.
- **Semantics**: gives sentences meaning **with respect to possible worlds**. A possible world (also called a **model**) is one complete way things could be; semantics says in which worlds a sentence is true.
- **Entailment**: one sentence **follows logically** from another.

> [!definition] Entailment
> A knowledge base KB **entails** a sentence $\alpha$, written $KB \models \alpha$, if and only if $\alpha$ is true in **all worlds where KB is true**.

**Logical inference** is applying the definition of entailment to derive conclusions. The algorithms that do it are the **inference engines**.

> [!example] Example from outside the course material: entailment by listing worlds
> KB: "if it rains, the grass is wet" ($Rain \Rightarrow Wet$) and "it rains" ($Rain$). Two propositions give four worlds:
>
> | $Rain$ | $Wet$ | KB true? | $Wet$ true? |
> |---|---|---|---|
> | F | F | no | no |
> | F | T | no | yes |
> | T | F | no | no |
> | T | T | **yes** | **yes** |
>
> KB is true in one world only, and $Wet$ is true there, so KB entails $Wet$. A KB with only $Rain \Rightarrow Wet$ does not entail $Wet$: it is also true in the first world (no rain, dry grass).

## Inference engines

**Model checking** enumerates all possible models (worlds) and checks that the sentence is true in every model in which KB is true. It is the definition of entailment applied by brute force, which is what the table above does. Its weakness is size (from outside the course material: $n$ propositions give $2^n$ worlds).

**Theorem proving** searches for a **proof**: a chain of inference steps from the sentences in the KB to the query. Russell and Norvig:

> "Finding a proof can be more **efficient** because the proof can ignore irrelevant propositions, no matter how many of them there are."

For example (outside the course material): add a thousand unrelated facts to the rain KB. Model checking now faces $2^{1002}$ worlds, while the proof is still one step (from $Rain$ and $Rain \Rightarrow Wet$, conclude $Wet$).

## Planning by inference

The agent turns planning into an inference problem:

1. **Construct a sentence** that includes the **initial state**, the **possible actions** and the **goal**.
2. **Present the sentence and the KB to an inference engine** (a **solver**).
3. **Distil the plan from the resulting model.**

(From outside the course material: the solver returns a world where the KB and the sentence both hold. Actions are written as propositions with a time step, such as $Move_1$, so the actions true in that world, in time order, are the plan.)

This only works with **a carefully constructed knowledge base**.

## Representing the world

> [!definition] The knowledge representation challenge (Onnes)
> Representing **all relevant** aspects of the agent's environment needed for an agent to decide, but **no more**.

Too little, and the agent cannot derive what it needs. Too much, and inference drowns in irrelevant detail. Representing the environment and how it changes requires **generalising**: axioms describe in general terms how actions change the world. Two things resist being written that way.

**The frame problem: what remains unchanged is not represented.** An axiom says "moving to the kitchen puts the robot in the kitchen". It says nothing about what the move leaves alone (the lights stay on, the cup stays on the table). Unless the KB also says that moving does not change the lights, the agent can no longer conclude the lights are on after it moves, and writing that for every action and every fact is impractical. (Example from outside the course material.)

**The qualification problem: specifying all exceptions is not feasible.** "Turning the key starts the car" fails with a flat battery, an empty tank, a broken starter, and so on without end. The exceptions never run out, so the problem persists however careful the designer is. (Example from outside the course material.)

The difference: the frame problem is about what an action **leaves unchanged**; the qualification problem is about the **exceptions** to what an action does.

So designers have to use **good judgement** about how detailed to make the model. A logical guarantee holds inside the model; whether the model fits the world is a separate question.

Because the agent perceives only part of the world, it rarely knows the exact current state. It keeps a **belief state** instead:

> [!definition] Belief state (Onnes's wording)
> A representation of the **set of all possible current states** of the world.

For a logical agent this is literally the set of states consistent with what it has perceived so far. (From outside the course material: under uncertainty it becomes a probability distribution over states, the [[Belief State]] of POMDPs, partially observable Markov decision processes.)

### Grounding

A deeper question: **how do we know that what is in the agent's KB is true in the real world?** What connects what is in the "mind" to what is out there? Onnes offers two candidates as questions: **the agent's sensors**, or **learning rules** (revising knowledge from experience). This is the **grounding** problem. Valid inference from a KB that does not match the world still gives wrong conclusions.

## Deciding under uncertainty

Real agents need to handle **uncertainty**, for two reasons:

- **[[Partial Observability|Partial observability]]**: the agent is unable to represent the environment fully, because it cannot observe all of it.
- **Nondeterminism**: an action will not always have the planned effect.

So a plan "guaranteed to achieve the goal" usually does not exist: the agent does not know exactly where it starts, and its actions may not do what it planned. Russell and Norvig:

> "The right thing to do, the **rational decision**, therefore depends on both the relative importance of various **goals** and the **likelihood** that, and degree to which, they will be achieved."

Two theories supply the two halves:

- **Probability theory** represents and reasons about **degrees of belief** in relevant sentences (the likelihood half).
- **Utility theory** represents and reasons about **preferences** between the possible **outcomes** of plans (the importance half).

> [!definition] Decision theory and the maximum expected utility principle
> **Decision theory = probability theory + utility theory.**
>
> **Maximum expected utility (MEU) principle:** "An agent is rational if and only if it chooses the action that yields the highest expected utility, averaged over all the possible outcomes of the action."

So an agent **decides depending on the probabilistic predictions about action outcomes, given the belief state.** In symbols (standard form, from outside the course material):

$$EU(a \mid b) = \sum_{s'} P(s' \mid a, b)\, U(s')$$

$b$ is the belief state, $a$ an action, $s'$ a possible outcome, $P(s' \mid a, b)$ its probability, $U(s')$ how much the agent prefers it. The rational action has the highest $EU$.

> [!example] Example from outside the course material: taking an umbrella
> Rain has probability 0.3. Utilities: umbrella and rain 7, umbrella and no rain 8, no umbrella and rain 0, no umbrella and no rain 10.
>
> - $EU(\text{take}) = 0.3 \cdot 7 + 0.7 \cdot 8 = 7.7$
> - $EU(\text{leave}) = 0.3 \cdot 0 + 0.7 \cdot 10 = 7.0$
>
> It takes the umbrella. With rain at 0.1 the numbers become 7.9 and 9.0, and it leaves it: same preferences, different beliefs, different decision.

### Probabilistic inference

Where do the probabilistic predictions come from? The symbolic picture stays, with one change: **the knowledge base is a probability distribution** (over possible worlds), and the inference engine uses **Bayes' rule and other rules of probability to compute queries**. (Bayes' rule is how a new percept updates the agent's beliefs.)

## Taking stock: how symbolic agents decide

- Symbolic AI agents **decide what to do through reasoning**. They are **rational** by reasoning logically, and **reasoning in symbolic AI is inference in a knowledge base**.
- The two challenges of deciding this way:
  - **representing the environment sufficiently well to reason about it** (frame, qualification, grounding);
  - **finding efficient inference algorithms that result in workable plans** (model checking against theorem proving).

## Subsymbolic agents

**Are rational agents always symbolic AI agents?** No. An AI agent is still the perceive-act box of [[Intelligent Agent|Russell and Norvig]]: percepts come in through sensors, actions go out through actuators, and something in between decides. That something can be **symbolic** or **subsymbolic**.

> [!definition] Subsymbolic AI agents (Onnes)
> - **Represent knowledge implicitly** by **learning from experience or data**: information is encoded in numerical parameters or distributed patterns, which are adjusted to improve performance.
> - **Map inputs to actions**: they often use learned functions, such as neural networks, to turn percepts into actions.
> - The agent **decides** based on the **output of its function** given some input (percepts about the state of the world).

There is no knowledge base to query and no explicit inference: the decision is whatever the learned function outputs. (An example from the course, not from Onnes: the deep RL policy networks of Lecture 4.)

### Representing the world through data: better grounding?

For a subsymbolic agent, the connection between the "mind" and the world is **based on percepts**: the parameters were fitted to data the agent perceived, not written by a designer. That looks like an answer to the grounding question. Onnes's caveat: **perceiving the world through data is not trivial**.

## Hybrid agents

AI research has swung between symbolic and subsymbolic approaches. Each is strong where the other is weak:

| | Symbolic | Subsymbolic |
|---|---|---|
| Knowledge | explicit, in a KB | implicit, learned |
| Decides by | inference in the KB | output of a learned function |
| Strengths | strong **reasoning**, **interpretable** | **generalises well**, **less knowledge engineering** |
| Weakness | **fragile in new settings** | **hard to interpret** |
| Grounding | open (sensors? learning rules?) | via percepts, not trivial |

Why symbolic agents are fragile (an explanation from outside the course material): their axioms cover only what the designer anticipated, and a new situation leaves the inference engine with nothing to work from.

The obvious move is a **hybrid agent** combining the two. Onnes asks: **are LLMs the step we needed to combine symbolic and subsymbolic approaches?** She leaves it open. Arguments either way (outside the course material): for, an LLM is subsymbolic inside (learned parameters) but works with symbols outside (language, code, reasoning written as text); against, its reasoning has none of the guarantees of an inference engine, and it is as hard to interpret as any neural network.

## Agentic AI: AI agents in a multi-agent setting?

Onnes ends by asking whether **agentic AI could be AI agents in a multi-agent setting**: several AI agents around an orchestrator, each an agent in Russell and Norvig's sense. She leaves the agent box (sensors, program, actuators, environment) blank as an exercise. One way to fill it in for an LLM-based agent (outside the course material):

- **Sensors:** text that reaches it: user messages, tool results, messages from the orchestrator and other agents.
- **Agent program:** the LLM plus its harness (prompt, memory, planning, guardrails).
- **Actuators:** tool calls, generated text, messages to other agents.
- **Environment:** the user, tools and files, and **the other agents**, which it cannot fully observe or predict.

If agentic AI is a [[Multi-Agent System|multi-agent system]], the key question from the start applies: what dynamics emerge between the agents? How each one decides (symbolically, subsymbolically or as a hybrid) is what lets us hypothesise about them. A reading of her opening question that fits this framing (not hers): the single AI agent is the building block and agentic AI is several of them with an orchestrator, so the two are not opposites.

## What to be able to answer

- Why how individual agents decide matters for multi-agent dynamics; the autonomous agent against the agentic workflow.
- A knowledge-based agent: KB against inference engine, what each holds, why they are separated, the three things it enables.
- Syntax, semantics, entailment; the definition of entailment; why a KB does or does not entail a sentence.
- Model checking against theorem proving, and why proofs can be more efficient.
- The three steps of planning by inference.
- The knowledge representation challenge; the frame and qualification problems and how they differ; belief state; grounding.
- The two sources of uncertainty; decision theory; the MEU principle; why beliefs alone can change a decision.
- Subsymbolic agents; symbolic against subsymbolic strengths and weaknesses; whether LLMs are hybrids.
- Agentic AI as AI agents in a multi-agent setting.

Full model answers are in the exam questions below.

## Exam questions

> [!exam]- (a) Describe the architecture of a knowledge-based agent and say what is domain-specific and what is domain-independent. (b) Define entailment. (c) Compare model checking and theorem proving as inference engines.
> **Key points:** KB of sentences (axioms), domain-specific, separated from a domain-independent inference engine; designer "only" specifies knowledge and goals; KB entails α iff α is true in all worlds where KB is true; model checking enumerates all models; theorem proving builds a proof that can ignore irrelevant propositions, so it can be more efficient.
>
> (a) A knowledge-based agent separates a knowledge base from an inference engine. The knowledge base holds sentences (axioms) in a formal language: domain-specific content about this environment and task. The inference engine is a set of domain-independent algorithms that derive what follows from the sentences; the agent queries what it knows to decide what to do. The designer then "only" specifies what the agent knows and what its goals are. Such an agent can deduce the state of the world from its percept history, keep track of the world efficiently, and use logical inference to construct plans guaranteed to achieve its goals.
>
> (b) A knowledge base KB entails a sentence α if and only if α is true in all worlds where KB is true. Logical inference is applying this definition to derive conclusions.
>
> (c) Model checking enumerates all possible models and checks that the sentence is true in every model where KB is true: a direct use of the definition, but the number of models grows with every proposition. Theorem proving searches for a chain of inference steps from the KB to the sentence. A proof can be more efficient because it can ignore irrelevant propositions, no matter how many there are.

> [!exam]- A knowledge-based agent is promised plans "guaranteed to achieve its goals". (a) Describe planning by inference. (b) Explain the frame problem and the qualification problem, with an example of each. (c) Why do these problems, and the grounding question, weaken the guarantee?
> **Key points:** sentence with initial state, actions and goal, given with the KB to a solver, plan distilled from the resulting model; frame problem: what stays unchanged is not represented; qualification problem: listing all exceptions is infeasible; representing the world requires generalising, which runs into both, so designers must judge the level of detail; grounding asks whether the KB is true in the world, an open question.
>
> (a) The agent constructs a sentence with the initial state, the possible actions and the goal, presents it with the KB to an inference engine (a solver), and distils the plan from the resulting model. This needs a carefully constructed knowledge base.
>
> (b) The frame problem: axioms describe what actions change, but what remains unchanged is not represented. After "move to the kitchen", the agent cannot conclude that the lights are still on unless the KB says moving does not affect them, and that would be needed for every action and fact. The qualification problem: specifying all exceptions to a rule is not feasible. "Turning the key starts the car" fails with a flat battery, an empty tank and endless other cases.
>
> (c) The guarantee holds inside the model. Representing the world in axioms requires generalising, and generalising runs into both problems, so designers must judge how detailed to be (all relevant aspects, no more) and the model never fits the world exactly. Grounding goes further: how do we know that what is in the KB is true in the real world at all? Onnes leaves it open, pointing at sensors or learning rules. A plan guaranteed by the KB can still fail in the world.

> [!exam]- (a) Name the two sources of uncertainty an agent must handle, and say why they make purely logical planning insufficient. (b) State decision theory and the maximum expected utility principle. (c) An agent believes it will rain with probability 0.4. Utilities: umbrella, rain 6; umbrella, no rain 8; no umbrella, rain 0; no umbrella, no rain 10. What does a rational agent do?
> **Key points:** partial observability (cannot represent the environment fully) and nondeterminism (actions do not always have the planned effect) rule out guaranteed plans; decision theory = probability theory (degrees of belief) + utility theory (preferences over outcomes); MEU: rational iff it chooses the action with the highest expected utility; EU(take) = 7.2 > EU(leave) = 6.0, take the umbrella.
>
> (a) Partial observability: the agent is unable to represent the environment fully. Nondeterminism: an action will not always have the planned effect. Together they mean a guaranteed plan usually does not exist, so the rational decision depends on both the relative importance of the goals and the likelihood that, and degree to which, they will be achieved.
>
> (b) Probability theory represents degrees of belief; utility theory represents preferences between possible outcomes. Decision theory combines them. MEU principle: an agent is rational if and only if it chooses the action with the highest expected utility, averaged over all possible outcomes. The agent decides from probabilistic predictions of action outcomes given its belief state.
>
> (c) $EU(\text{take}) = 0.4 \cdot 6 + 0.6 \cdot 8 = 7.2$. $EU(\text{leave}) = 0.4 \cdot 0 + 0.6 \cdot 10 = 6.0$. The rational agent takes the umbrella.

> [!exam]- (a) How does a subsymbolic agent represent knowledge and decide? (b) Compare symbolic and subsymbolic agents. (c) Discuss whether LLMs could be the step that combines the two.
> **Key points:** knowledge implicit, learned from data, in numerical parameters adjusted to improve performance; decides by the output of a learned function (neural network) on percepts; symbolic: strong reasoning, interpretable, fragile in new settings; subsymbolic: generalises, less knowledge engineering, hard to interpret; whether LLMs combine the two is left open, and an answer argues one side.
>
> (a) A subsymbolic agent represents knowledge implicitly by learning from experience or data, in numerical parameters or distributed patterns adjusted to improve performance. It maps percepts to actions with a learned function, such as a neural network, and decides by that function's output. There is no knowledge base and no explicit inference.
>
> (b) Symbolic agents have strong reasoning and are interpretable, but are fragile in new settings. Subsymbolic agents generalise well and need less knowledge engineering, but are hard to interpret. Their knowledge is tied to the world through percepts, which looks like better grounding, but perceiving the world through data is not trivial.
>
> (c) Onnes leaves this open. For: an LLM is subsymbolic inside (learned parameters) yet works with symbols outside (language, code, written reasoning), so it might combine learning with something like explicit reasoning. Against: its reasoning carries no guarantee of following from what it knows, unlike an inference engine, and it is as hard to interpret as other neural networks.

> [!exam]- Onnes asks whether agentic AI is "AI agents in a multi-agent setting". (a) Describe one LLM-based agent in an agentic AI system in terms of sensors, agent program, actuators and environment. (b) Why does this framing matter for the key question of multi-agent systems? (c) Are the autonomous agent and the agentic workflow two opposite approaches?
> **Key points:** sensors: incoming text; program: LLM plus harness; actuators: tool calls, text, messages; environment: users, tools and the other agents; key question: what dynamics emerge, and knowing how each agent decides helps hypothesise about them; autonomous agent: agents govern the workflow (one AI agent with tools); agentic workflow: the workflow governs the agents (several agents around an orchestrator); Onnes leaves it open, one reading: agentic AI is built from AI agents.
>
> (a) Sensors: the text that reaches the agent (user messages, tool results, messages from the orchestrator and other agents). Agent program: the LLM with its harness (prompt, memory, planning, guardrails). Actuators: tool calls, generated text and messages to other agents. Environment: the user, tools and files, and the other agents.
>
> (b) If agentic AI is a multi-agent system, its key question applies: what dynamics can emerge between agents? Knowing how each agent decides, by logical inference, by expected utility or by a learned function, helps form hypotheses about those dynamics.
>
> (c) In the autonomous agent the workflow is governed by the agents, pictured as a single AI agent with tools; in the agentic workflow the workflow governs the agents, pictured as several agents around an orchestrator. Onnes does not answer directly. A reading that fits her closing framing: the single AI agent is the building block of agentic AI, so they are not opposites.

> [!exam]- Multiple choice (one answer): Which problem is described by "specifying all exceptions is not feasible"? (A) The frame problem (B) The grounding problem (C) The qualification problem (D) Partial observability
> **Key points:** C.
>
> **C.** The qualification problem. The frame problem is that what remains unchanged is not represented; grounding asks whether what is in the KB is true in the world; partial observability is being unable to represent the environment fully.

> [!exam]- Multiple selection (select all that apply): Which statements are correct? (A) Decision theory combines probability theory and utility theory (B) Theorem proving can be more efficient than model checking because a proof can ignore irrelevant propositions (C) Subsymbolic agents are interpretable but fragile in new settings (D) In a knowledge-based agent, the inference engine holds domain-specific content
> **Key points:** A and B.
>
> **A and B.** C describes symbolic agents; subsymbolic ones generalise well but are hard to interpret. D is reversed: the knowledge base holds domain-specific content, the inference engine domain-independent algorithms.

## Flashcards

> [!card]- Why does Onnes study how individual agents decide, when multi-agent systems are about many agents?
> It helps form hypotheses about the dynamics that emerge between agents.

> [!card]- Give Russell and Norvig's definition of a rational agent.
> One that acts to achieve the best outcome or, under uncertainty, the best expected outcome.

> [!card]- On the logical view, what is a rational decision?
> A conclusion about what to do that follows from given premises.

> [!card]- Why separate the knowledge base from the inference engine?
> The same domain-independent engine works for any domain; only knowledge and goals change.

> [!card]- Sentences or axioms holding domain-specific content: which part of a knowledge-based agent?
> The knowledge base.

> [!card]- Name the three things a knowledge-based agent is meant to do.
> Deduce the world state from percepts; track it efficiently; build plans guaranteed to reach its goals.

> [!card]- Why is the promise of guaranteed plans fragile for a knowledge-based agent?
> The guarantee holds only as far as the knowledge base matches the world.

> [!card]- How does syntax differ from semantics in logic?
> Syntax says how to write sentences; semantics says in which worlds they are true.

> [!card]- Define entailment.
> KB entails α iff α is true in all worlds where KB is true.

> [!card]- Why does a KB containing only "Rain implies Wet" not entail Wet?
> It is also true in a world where it does not rain and the grass is dry.

> [!card]- How does model checking decide entailment?
> It enumerates all models and checks the sentence is true wherever KB is true.

> [!card]- Why can theorem proving be more efficient than model checking?
> A proof can ignore irrelevant propositions, however many there are.

> [!card]- What are the three steps of planning by inference?
> Build a sentence of initial state, actions and goal; give it and the KB to a solver; distil the plan from the model.

> [!card]- What is the knowledge representation challenge, in Onnes's words?
> Representing all relevant aspects of the environment needed to decide, but no more.

> [!card]- What is the frame problem?
> What remains unchanged by an action is not represented.

> [!card]- What is the qualification problem?
> Specifying all exceptions to a rule is not feasible.

> [!card]- How do the frame problem and the qualification problem differ?
> Frame: what an action leaves unchanged. Qualification: the exceptions to what an action does.

> [!card]- Why does the qualification problem persist however careful the designer is?
> The exceptions to a rule about actions never run out.

> [!card]- Define a belief state, in Onnes's wording.
> A representation of the set of all possible current states of the world.

> [!card]- Why does an agent keep a belief state instead of a single state?
> It perceives only part of the world, so several states fit its percepts.

> [!card]- What question does the grounding problem ask?
> How do we know what is in the agent's KB is true in the real world?

> [!card]- Which two candidate links between mind and world does Onnes raise for grounding?
> The agent's sensors and learning rules.

> [!card]- Name the two sources of uncertainty an agent must handle.
> Partial observability and nondeterminism.

> [!card]- Why do partial observability and nondeterminism rule out guaranteed plans?
> The agent does not know exactly where it starts, and actions may not have the planned effect.

> [!card]- Under uncertainty, what does the rational decision depend on (Russell and Norvig)?
> The relative importance of goals and the likelihood and degree they will be achieved.

> [!card]- What does probability theory represent for a decision-making agent?
> Degrees of belief in relevant sentences.

> [!card]- What does utility theory represent for a decision-making agent?
> Preferences between possible outcomes of plans.

> [!card]- What is decision theory?
> Probability theory plus utility theory.

> [!card]- State the maximum expected utility principle.
> An agent is rational iff it chooses the action with the highest expected utility, averaged over outcomes.

> [!card]- With utilities fixed, what can still change an expected-utility agent's decision?
> Its beliefs: the probabilities of the outcomes.

> [!card]- Why is a probabilistic agent still a symbolic agent?
> It still queries a knowledge base, now a probability distribution, with Bayes' rule.

> [!card]- Name the two challenges of making rational decisions with symbolic agents.
> Representing the environment well enough; finding efficient inference that yields workable plans.

> [!card]- How does a subsymbolic agent represent knowledge?
> Implicitly, in numerical parameters or distributed patterns learned from data or experience.

> [!card]- How does a subsymbolic agent decide?
> By the output of a learned function, such as a neural network, given its percepts.

> [!card]- Why might subsymbolic agents have better grounding than symbolic ones?
> Their knowledge is learned from percepts rather than written by a designer.

> [!card]- What are the strengths of symbolic agents?
> Strong reasoning capabilities and interpretability.

> [!card]- What is the weakness of symbolic agents?
> They are fragile in new settings.

> [!card]- What are the strengths of subsymbolic agents?
> They generalise well and need less knowledge engineering.

> [!card]- What is the weakness of subsymbolic agents?
> They are hard to interpret.

> [!card]- What open question does Onnes ask about LLMs and hybrid agents?
> Are LLMs the step needed to combine symbolic and subsymbolic approaches?

> [!card]- How does an autonomous agent differ from an agentic workflow?
> Autonomous: the agents govern the workflow. Agentic workflow: the workflow governs the agents.

> [!card]- What sits in the reasoning loop of Onnes's BDI picture of a symbolic agent's mind?
> Goals, beliefs, intentions and a plan library feeding a reasoning step.

> [!card]- True or false: a knowledge base entails α if α is true in at least one world where the knowledge base is true.
> **False.** α must be true in all worlds where the knowledge base is true.

> [!card]- True or false: the frame problem is that specifying all exceptions to a rule is not feasible.
> **False.** That is the qualification problem; the frame problem is about what stays unchanged.

> [!card]- True or false: subsymbolic agents are interpretable but fragile in new settings.
> **False.** That describes symbolic agents; subsymbolic ones are hard to interpret.

> [!card]- Multiple selection: which are sources of uncertainty for an agent? (A) Partial observability (B) Nondeterminism (C) The frame problem (D) Utility theory
> **A and B.** C is a representation problem; D is a tool for handling uncertainty.

> [!card]- Multiple selection: which describe subsymbolic agents? (A) Knowledge learned from data (B) Decide by inference in a knowledge base (C) Map percepts to actions with learned functions (D) Generalise well
> **A, C and D.** B describes symbolic agents.

## Links

- **Course:** [[AGAI - Overview|Course overview]]
- **Earlier lectures:** [[AGAI-L06b - What Would Make a Chatbot an Agent]] (body and mind, BDI, CAES, autonomous agent against agentic workflow), [[AGAI-L01 - Agents, Multiagent Systems and Agentic AI]] (agent definitions, LLM agents)
- **Book notes:** [[AGAI-Book Ch2 - Intelligent Agents]] (rational agents, utility-based agents and expected utility)
- **Concepts:** [[Knowledge-Based Agent]], [[Rational Agent]], [[Intelligent Agent]], [[Belief State]], [[Partial Observability]], [[BDI Model]], [[CAES Model]], [[LLM Agent]], [[Multi-Agent System]]
- **Source:** Agentic Artificial Intelligence, Lecture 7 part 1, Annet Onnes, "How do agents decide?", guest lecture, 17 November 2026
- **Works cited:** S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, chapter 7 (logical agents) and chapter 13 (quantifying uncertainty).
