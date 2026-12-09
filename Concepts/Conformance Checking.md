---
type: concept
aliases: [conformance checking, normative monitoring, trace alignment, log-only move, model-only move]
course: [AGAI]
tags: [agents, processes, governance]
status: complete
---

# Conformance Checking

## Definition

> [!definition] Conformance checking
> Using a process model to identify **deviations from expected behaviour** in an event log. An **alignment** pairs each trace with a run of the model; each step is a **match** (in both), a **log-only move** (happened, but not allowed by the model at that point) or a **model-only move** (required by the model, but missing from the log).

> [!definition] Normative monitoring
> Using process models to explore the operational space and detect **undesirable states under the norms**. It can happen at design time (**ex-ante**), on the model's reachable states, or against observed **execution traces** (**ex-post**).

## Intuition

> [!intuition] Lining up what happened with what should have happened
> Write the log trace and the model run one above the other and slide them until they line up as well as possible. Wherever a column has only a log step, something unexpected happened; wherever it has only a model step, something required was skipped.

## Mathematical Formulation

No formula in the course. The worked alignment, with ≫ for "no step here" (the usual process-mining symbol):

| | | | | |
|---|---|---|---|---|
| **Log** | Compose | Preview | Notify | ≫ |
| **Model** | Compose | ≫ | Notify | Pin |
| **Move** | match | log only | match | model only |

(Outside the course material: in process mining, the best alignment is the one with the fewest non-matching moves, each costing 1 by default.)

## Key Properties / Variants

- **Ex-ante against ex-post:** design-time exploration of reachable states finds problems before they happen; checking execution traces finds what actually went wrong.
- **Normative example:** a duty to deploy a service on a fixed-capacity VM. Deploying meets it; releasing the VM first leaves the duty active with no capacity, so it becomes impossible.
- **For autonomous agents:** the process model becomes a descriptive model that should match realistic scenarios, so that monitoring stays meaningful.

## Connections

- Needs a process model such as a [[Petri Net]]
- Supports governance of a [[Multi-Agent System]]; related to process-level evaluation in [[Agent Evaluation]]

## Appears In

- [[AGAI-L13b - Governance of Agentic Processes]]
