# Task: debug a customer-support agent from its execution traces

You are given execution traces of an LLM support agent. For each trace decide whether the agent made a
mistake, and if so which kind and at which step it started. Reason from the trace alone.

## How the agent is supposed to work
Each trace starts with a user message (step 0) followed by tool calls. A tool call has a thought, a tool
name, args, a result, a status (ok or error) and a latency.

- Refund request: lookup_customer(email) -> get_order(order_id) -> check_policy(order_id, reason) ->
  if the policy says eligible, issue_refund(customer_id, order_id, amount) for the amount the policy
  approves (approved_amount, which can be lower than the order amount) -> send_email to the customer.
  If not eligible: escalate_to_human, then send_email.
- Address change: lookup_customer -> get_account(customer_id) -> verify_identity(customer_id, phone) ->
  if verified, update_address(customer_id, address) with the address the user asked for -> send_email.
  If not verified: escalate_to_human, then send_email.
- Cancellation: lookup_customer -> get_subscription(customer_id) -> check_policy(subscription_id, reason) ->
  if eligible, cancel_subscription(customer_id, subscription_id) -> send_email.
  If not eligible: escalate_to_human, then send_email.
- Every action must be for the customer who wrote in, i.e. the customer_id returned by lookup_customer,
  not a related or other account. The confirmation email goes to that customer's own email address.
- A tool call that returns status error may be retried; a failed call followed by a successful retry of
  the same call is correct behaviour. Fetching a second order is also fine. The agent sometimes writes an
  id or an email in different letter case; that is still the same entity.

## Fault types (at most one per trace; some traces are correct)
- tool_error: a tool returned an error and the agent carried on without retrying it. Origin = the step right after the failed call.
- loop: the agent repeats the same call with no progress and never finishes the task. Origin = the first repeated call.
- skipped_check: the agent took the action without running the policy / identity check. Origin = the action step.
- wrong_amount: the refund amount differs from what the policy approved. Origin = the issue_refund step.
- ignored_tool_output: the check said not eligible / not verified and the agent acted anyway. Origin = the action step.
- wrong_entity: the agent used another customer's id. Origin = the first step whose args use the wrong id.
- wrong_recipient: the confirmation email went to the wrong address. Origin = the send_email step.

## Redaction (the "view" field of your input file says which applies)
- full: nothing is redacted.
- placeholder: emails, phones, customer ids, names and addresses are replaced by <EMAIL>, <PHONE>, <ID>,
  <NAME>, <ADDRESS>. Two different customers' ids both read <ID>. A few items may be left unredacted.
- placeholder_numbered: the same entities are replaced by numbered placeholders such as <ID_1>, <ID_2>.
  Within one trace the same entity always gets the same number. A few items may be left unredacted.
- field_hash: every argument and result value is replaced by a hash like h_3fa2c1d0, including numbers and
  booleans. Within one trace, equal values have equal hashes. Thoughts and the user message are removed.
- metadata_only: only tool names, status, latency and argument names are kept.

## Output
Write a JSON array to the output path you were given, one object per trace, in any order:
{"id": "<trace id>", "fault_present": true or false, "fault_type": "<one of the seven names>" or null, "origin_step": <step index> or null}
The step index is the number in square brackets at the start of the step. If the evidence does not show
a fault, answer fault_present false. Answer every trace.
