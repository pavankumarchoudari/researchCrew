# Evaluating LLM Applications and Agents

Evaluation answers the question every team eventually asks: how do we know the system works, and how do we know a change made it better? Because LLM outputs vary, evaluation relies on test sets and repeated measurement rather than a few manual checks.

## Building a test set

Start with 30 to 100 realistic inputs with known good answers or clear grading criteria. Include easy cases, hard cases, and inputs the system should refuse or say it cannot answer. Keep the test set fixed so that results from different versions can be compared fairly. Add new cases whenever a bug is found in production.

## What to measure

- **Correctness:** does the answer match the reference or satisfy the criteria?
- **Faithfulness or groundedness:** is every claim supported by the retrieved sources? This is the main hallucination check for RAG.
- **Retrieval quality:** did the system retrieve the passages that contain the answer? Common metrics are recall at k and mean reciprocal rank.
- **Tool-call accuracy for agents:** did the agent pick the right tool with valid arguments, and did it finish the task within the step limit?
- **Cost and latency:** tokens used, number of model calls, and time per task. A small accuracy gain may not be worth doubling cost.

## LLM as a judge

A strong model can grade outputs against a rubric, which scales better than human review. Judges should receive the question, the sources and the answer, and should return a structured score with a reason. Their grades should be checked against a sample of human grades, because judges can be biased toward longer answers or toward their own style.

## Rule-based checks

Some properties are best checked with code: valid JSON, citations that match real sources, no forbidden content, answers within a length limit, and SQL that is read-only. These checks are cheap, fast and deterministic, and they complement model-based grading.

## Observability

In production, tracing tools record each step an agent takes: prompts, tool calls, outputs, time and cost. Traces make it possible to debug failures, find slow or expensive steps, and turn real failures into new test cases. Popular tools include Langfuse, LangSmith and Arize Phoenix.
