# Design Patterns for LLM Agents

An LLM agent is a system where a language model decides which actions to take, observes the results, and continues until a goal is reached. A plain chatbot produces one reply per message; an agent runs a loop of reasoning, acting with tools, and observing.

## The ReAct loop

The most common pattern is ReAct (Reason + Act). The model writes a short reasoning step, chooses a tool and its arguments, receives the tool's output, and repeats. The loop ends when the model produces a final answer or when a step limit is reached. Step limits matter: without them, an agent that keeps failing can loop forever and run up cost.

## Tool calling

Modern LLM APIs support function calling: the developer describes each tool with a name, a description and a JSON schema for its arguments. The model returns a structured request to call a tool, and the application code actually runs it. Good tool design is a large part of agent quality. Tools should do one thing, have clear names, validate their inputs, and return concise, informative errors so the model can recover.

## Single agent versus multiple agents

A single agent with a few tools is simpler to build, debug and evaluate. Multi-agent systems split work across specialised agents, each with its own prompt and tools, coordinated by a supervisor or a fixed graph. They help when sub-tasks need very different instructions, when work can run in parallel, or when one agent should check another's output. They also add cost, latency and new failure modes such as agents passing errors to each other. A good rule is to start with one agent and split only when there is a clear reason.

## Common multi-agent topologies

- **Supervisor:** a coordinator agent assigns tasks to worker agents and combines their results.
- **Pipeline or graph:** agents run in a fixed order defined in code, for example planner, researcher, writer.
- **Reflection or critic loop:** one agent produces work and another reviews it, sending it back with feedback until it passes or a revision limit is reached.
- **Parallel fan-out:** independent sub-tasks are sent to several workers at once, and the results are gathered before the next step.

## Human in the loop

For high-impact steps, agents should pause and ask a person to approve, edit or reject the proposed action. Typical checkpoints are approving a plan before expensive work starts, and confirming irreversible actions such as sending email, making payments or changing production systems. Frameworks such as LangGraph support this with interrupts and checkpoints that save the agent's state while it waits.

## Guardrails

Guardrails are checks in code that limit what an agent can do, independent of what the model says. Examples include allow-lists of tools, read-only database credentials, maximum spending or step limits, validation of tool arguments, filtering of model output, and defences against prompt injection, where text inside a document or web page tries to give the agent new instructions. Rule-based checks are valuable because the model cannot argue its way past them.
