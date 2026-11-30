---
type: concept
aliases: [harness, agent harness, scaffolding, agent scaffolding, tool-call gate]
course: [AGAI]
tags: [agents, llm, safety]
status: complete
---

# Agent Harness

## Definition

> [!definition] Agent harness
> The **harness** is the software layer that connects an LLM to external tools, memory and planning workflows. An agent is the model plus its harness: "if you're not the model, you're the harness".

$$\text{Agent} = \text{LLM model} + \text{Harness}$$

## Intuition

> [!intuition] Everything that is not the model
> An LLM on its own maps text to text. The system prompt, the loop that runs tool calls and feeds results back, the code that keeps or trims context, the long-term memory, the protocols for tools and other agents, and the checks on what the model may do are all written around it. That code decides what the model sees and which of its proposed actions actually happen, so two agents with the same model can behave very differently.

Typical components:

- the **system prompt** (persona, rules, an instruction to reason before acting);
- the **tool loop** ([[ReAct]]-style Thought, Action, Observation), with native [[Tool Calling|tool calling]] or hand parsing;
- **short- and long-term memory**: what is kept between steps and between episodes, and what is recalled (see [[Agent Memory]], [[Reflexion]]);
- **tools**, often served over the [[Model Context Protocol (MCP)]], and communication with other agents over [[Agent2Agent Protocol (A2A)|A2A]];
- **guardrails**, such as a gate on tool calls.

## Key Properties / Variants

- **The gate:** code that sees every tool call before it reaches the MCP server and decides to **allow** it, **block** it (the model is told why) or **ask** the principal (the person the agent works for):
  ```
  model proposes a tool call → gate(tool, args, view) → MCP server runs it (or not)
  ```
  `view` is what the agent can know at that moment. Deployed coding agents use the same idea, with permission rules and hooks (background beyond the lecture).
- **Rule in the prompt or rule in the gate:** the lecture poses this question without answering it; the points here draw on Assignment 2's failure modes (task derailment, reasoning-action mismatch) and on reasoning. A rule in the prompt is text the model may or may not follow (other instructions can pull it away; actions can contradict its own reasoning), but it can be applied with judgement. A rule in the gate is enforced on every call whatever the model decided, but it can only check what the call and its view show, and it is rigid.
- **Connection to CAES:** in Sileno's terms, a gate is a low-level construct (precise, system-specific) and a prompt rule a higher-level directive whose interpretation by the LLM is unknown in advance.
- **Assignment 2:** the student programs the gate, the long-term memory, the system prompt and optional read-only tools of a personal assistant; the agent is scored on individual welfare (effectiveness) and social welfare (safety).

## Connections

- The non-model part of an: [[LLM Agent]]
- Introduced as "LLM + harness" in: [[AGAI-L06b - What Would Make a Chatbot an Agent]] (see [[CAES Model]])
- Contains: [[ReAct]] loop, [[Agent Memory]], [[Model Context Protocol (MCP)]] clients, [[Agent2Agent Protocol (A2A)]]

## Appears In

- [[AGAI-L10 - ReAct, Reflexion, MCP and Multi-Agent Systems]]
- [[AGAI-L06b - What Would Make a Chatbot an Agent]]
