# Task: failure attribution for a multi-agent LLM system

Each trace is a failed run of a multi-agent system on a task. You get the task question, the correct
answer (ground_truth), the list of agents, and the conversation steps, each written as
"[step N] <agent>: <content>".

For each trace name (a) the agent most responsible for the failure and (b) the step where the decisive
mistake happens, i.e. the earliest step whose error made the final answer wrong.

## Redaction (the "view" field of your input file says which applies)
- full: nothing is redacted.
- typed: people, places, nationalities, emails, phone numbers and URLs found by an entity detector are
  replaced by <PERSON>, <LOCATION>, <NRP>, <EMAIL>, <PHONE>, <URL>. Different entities of one type read the same.
- numbered: the same entities are replaced by numbered placeholders such as <PERSON_1>, <LOCATION_2>.
  Within one trace the same entity always gets the same number.

## Output
Write a JSON array to the output path you were given, one object per trace, in any order:
{"id": "<trace id>", "agent": "<one of the trace's agents, spelled exactly as in its agents list>", "step": <step number>}
Answer every trace.
