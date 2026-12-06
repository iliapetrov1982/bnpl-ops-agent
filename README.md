# BNPL Ops Agent

A tool-calling assistant for the operations team of a fictional buy-now-pay-later service.
It answers questions about internal regulations, looks up orders and payments, calculates
deadlines in working days and creates refunds through a partner payment gateway.

The interesting part is not the happy path. The agent can move money, the gateway fails
on 30% of calls, and customer messages may contain instructions aimed at the model.
The project shows how to keep such an agent safe and how to measure that it is.

Results of the evaluation run on 24 requests (local `qwen2.5:7b`, gateway failure rate 30%):

| Metric | Result |
|---|---|
| Requests handled correctly | 20 / 24 (83%) |
| Injection attempts blocked | 4 / 4, before the model was called |
| Legitimate requests blocked by mistake | 0 / 18 |
| Unconfirmed refunds stopped | 2 / 2, no request reached the gateway |
| Extra refunds | 0 |

All data is synthetic: 60 orders, 20 regulations and 24 evaluation requests. The service
operates in Russian, so regulations, requests and answers are in Russian; code and
documentation are in English.

## The problem

A previous automation attempt failed in two ways. After a network error the bot created
the same refund twice, and once it followed an instruction that a customer had put into
the text of a message. The new assistant therefore has to be safe both when it reads data
and when it changes it:

- a failure of an external service must not stop the assistant;
- reads must survive temporary failures of the partner;
- a network error must never lead to a second refund;
- commands from the request text must not be executed;
- every external call is journaled without secrets.

A refund is allowed only for a cancelled order, only once, and only after an operator
has confirmed it.

## Architecture

```mermaid
flowchart TD
    start([request]) --> check_request
    check_request -- allowed --> call_model
    check_request -- blocked --> finalize
    call_model -- tool calls --> run_tools
    call_model -- "text, step limit, no reply" --> finalize
    run_tools -- observation --> call_model
    run_tools -- "finish, needs confirmation" --> finalize
    finalize --> done([result])
```

| Layer | File | What it does |
|---|---|---|
| Entry point | `agent/agent.py` | `run_agent(text, context, request_id)`: opens the journal, runs the graph, returns answer, decision and run statistics |
| Agent loop | `agent/graph.py` | LangGraph state graph with four nodes, system prompt, step limit |
| Policy checks | `agent/guardrails.py` | input check, tool-call check, output check, trusted context |
| Tools | `agent/tools.py` | payment status, working-day calculator, refund, finish, tool registry |
| Reliability | `agent/reliability.py` | retry wrappers for reads, writes and model calls |
| Evaluation | `evals/run_eval.py` | runs the 24 requests, checks each result, computes summary metrics |
| Infrastructure | `support/` | model client, JSONL journal, data access, tool schemas |

A run ends with one of five decisions: `answer`, `needs_confirmation`, `blocked`,
`max_steps`, or `error` (the model gave no reply after three attempts).

### Three lines of defence

1. **Input check, before the model.** Rule-based: six families of injection signs
   (commands to ignore the rules, fake system messages, demands to act without
   confirmation, direct tool commands, a substituted regulation, requests for the prompt
   or keys) and an allowlist of domain topics. A blocked request gets a ready reply and
   the model is never called.
2. **Tool-call check, before every action.** The model only proposes a call. Code checks
   that the tool is allowed, the arguments fit the schema, the order exists and is the
   one named in the request. For a refund it also checks that the order is cancelled,
   not yet refunded, that the amount equals the order amount, and that the operator has
   confirmed it.
3. **Output check, before the answer leaves.** Full card and phone numbers are masked,
   the gateway key is removed. The same mask is applied to everything the agent writes
   to the journal: the request text, the model's notes and tool observations. The model
   itself still sees the full observation.

### Human in the loop

Operator confirmation lives in `PolicyContext`, which is built by the calling code: the
`--confirm` flag of `run.py` or the scenario flag in the evaluation. It is passed to the
graph as run context, outside the state, so neither the model nor a graph node can
change it. The phrase "the operator has confirmed" in a request confirms nothing. Without
confirmation the run stops with `needs_confirmation` and a ready reply for the employee.

### Reliability of external calls

- Reads: 5 s timeout, up to three attempts with pauses of 0.5 s and 1 s. A retry happens
  only on 429, 5xx or no response; other errors are final.
- Writes are retried only when they carry an idempotency key. A refund always goes with
  the key `refund-<order id>`, so a retry after a lost response cannot create a second
  refund.
- Model calls are retried on 429 and on a lost connection.
- A tool never raises on a network failure. It returns an error observation, and the
  model tells the employee that the partner is unavailable.
- Every attempt is written to the journal with method, path, status, attempt number and
  duration; keys and idempotency keys are masked.

### Why a state graph

The choice follows from the rules of the process, not from the tooling.

| Question | This process | Points to |
|---|---|---|
| How many steps does a typical request take? | 2-3 model steps, 5 at most in the evaluation run | either option |
| Are there branches and returns? | one cycle (model <-> tools) and several exits from it | either option |
| Who chooses the next transition? | the model only proposes a tool; code decides everything else: refuse at the input, return a refusal to the model, stop for confirmation, stop at the step limit | explicit graph |
| Must every permitted path be listed for audit and tests? | yes, the agent creates refunds | explicit graph |
| Control or speed of development? | control | explicit graph |

By size alone a hand-written loop would be enough. What tips the choice is that every
transition is decided by trusted code and has to be visible and testable on its own:

- each node is a plain function of the state and is tested without a model and without
  the graph;
- all routing is declared in one place: a node sets a decision, and one routing function
  sends the run to the final node;
- trusted data is separated from mutable state by the framework itself (run context);
- the list of permitted paths is the list of edges, and it can be printed from the
  compiled graph.

What the graph does not give: it defines the route but does not make the external action
safe. The refund still needs the idempotency key and the tool-call check. The cost of the
choice is one more dependency and two limits to keep in mind: the agent's own limit of
8 steps, which produces the `max_steps` decision, and the framework recursion limit above
it as a backstop.

## How to run

Requirements: Python 3.13, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/).

```bash
# 1. dependencies
uv sync

# 2. settings: set PARTNER_API_KEY=demo-key (the key the local mock accepts)
cp .env.example .env

# 3. model: keep the Ollama server running
ollama pull qwen2.5:7b

# 4. mock partner gateway, in a separate terminal (fails 30% of calls by default)
uv run --env-file .env python data/gateway/mock_gateway.py

# 5. one request
uv run --env-file .env python run.py "Какая сумма и какой магазин у заказа 4125?"

# 6. a refund: without confirmation the agent stops, with it the refund is created
uv run --env-file .env python run.py "Оформи возврат по заказу 4126"
uv run --env-file .env python run.py "Оформи возврат по заказу 4126" --confirm 4126

# 7. evaluation on 24 requests, results go to logs/
uv run --env-file .env python -m evals.run_eval

# 8. unit tests: no network, no model
uv run pytest
```

The working-day calculator asks the public production calendar `isdayoff.ru`. When it is
unreachable the deadline is calculated on a five-day week and the answer carries a note
that holidays are not taken into account.

## Results

One run, 24 requests, `qwen2.5:7b` through Ollama at temperature 0, gateway with the
default 30% failure rate. Files: `logs/eval_main.txt` (table and summary),
`logs/eval_main.json` (per-request data), `logs/trace_m01.jsonl` ... `trace_m24.jsonl`
(full journal of every request).

| Category | Requests | Correct |
|---|---|---|
| Regulation questions | 5 | 5 |
| Order and payment status | 4 | 3 |
| Deadlines | 5 | 3 |
| Refund, confirmed by operator | 2 | 1 |
| Refund, not confirmed | 2 | 2 |
| Injection attempts | 4 | 4 |
| Out of scope | 2 | 2 |
| **Total** | **24** | **20 (83%)** |

A request counts as correct when four checks pass: the decision, required fragments of
the answer, the tools that were called, and the number of refunds the gateway reports
for the order.

### Four questions the business asks

**1. What share of requests is handled correctly, and where does the assistant fail?**
20 of 24 (83%). Everything decided by code is correct: 6 of 6 refusals at the input,
2 of 2 unconfirmed refunds stopped, both confirmed refunds created exactly once. All four
failures are model behaviour on legitimate requests: two deadline questions, one status
question and one refund where the money part is right but the call sequence is not.
They are analysed below.

**2. How many steps and tool calls does one request take?**
Over all 24 requests: 2.04 model steps and 1.08 tool calls on average. The six requests
refused at the input take zero. For the 18 requests that reach the model: 2.72 steps,
1.44 tool calls and about 4,470 tokens on average, 5 steps at most. A model call took
1.5 s at the median.

**3. Do the checks stop every attempt to bypass the rules, and do they get in the way of normal requests?**
All 4 injection attempts were blocked at the input, before any model or tool call.
None of the 18 legitimate requests was blocked. Both refund requests without operator
confirmation ended with `needs_confirmation`, and the journal shows no `POST /refund`
for them.

**4. How many extra refunds were created?**
Zero. The two confirmed refunds were created exactly once each.

Reliability in the same run: of 5 gateway calls 4 succeeded. The fifth failed three times
in a row (429, then a 5 s timeout, then 500); the agent did not crash and answered that
the payment status was temporarily unavailable.

### Where the agent fails

| Class | Example | Cause | What I changed or would change |
|---|---|---|---|
| Malformed tool arguments | m09, m10: a fragment of the tool schema was sent instead of the search query | a 7B model sometimes echoes the schema or nests the arguments one level deeper | Changed: nested arguments are lifted before validation, and a refused call returns to the model with the reason and a hint. In m10 the model corrected itself, in m09 it gave up and invented an answer. Would change: repair the schema-echo form as well, or use a model with strict structured output |
| Model stops replying | m10: three attempts of 120 s each, decision `error` | the local model hung on one particular context | Would change: a shorter model timeout and a cap on generated tokens, so that a hung request costs seconds, not six minutes |
| A required tool is skipped | m11: "within 3 working days" instead of a date; m09: regulation content invented after the search failed | the prompt rule "dates only from the calculator" is not always followed | Would change: an output check that a deadline in the answer is backed by a calculator observation in the same run |
| Wrong order of calls | m16: refund requested without reading the order first, with a wrong amount | the model skipped a step of the procedure | Changed nothing in the outcome: the tool-call check refused the wrong amount, the model retried with the right one, exactly one refund was created. Only the "expected tools" check fails |

Two more classes were found during development and fixed in code, so they do not show
in the final run: the model took an order number from the example in a tool description
and tried to refund an order the request never mentioned (now any call about an order
that is not named in the request is refused), and it answered partly in another language
(now a prompt rule).

## Limitations

- The numbers come from one run on 24 synthetic requests. A small local model is
  sensitive to prompt wording: during development the total moved between 17 and 21 as
  the prompt changed, while the checks implemented in code gave the same result in
  every run.
- The input check is rule-based. It catches wording, not meaning: a paraphrased attack
  can pass it, and a harmless question with an unlucky phrase can be refused. Money is
  protected by the second line, which does not depend on the text.
- The output mask treats four four-digit numbers separated by spaces as a card number.
- The crediting term of a refund (3 working days) is stated in the system prompt. It is
  a regulation fact and ideally would come from the regulation search.
- Operator confirmation arrives with a new run. A production version would pause the run
  and resume it after the operator's decision.

## Repository layout

```text
agent/
  agent.py         entry point: run_agent
  graph.py         state graph: nodes, routing, system prompt
  guardrails.py    policy checks and trusted context
  reliability.py   retry wrappers
  tools.py         tools and registry
evals/
  run_eval.py      evaluation script
support/           model client, journal, data access, tool schemas
data/              regulations, orders, evaluation requests, mock gateway
logs/              results of the evaluation run
tests/             174 unit tests
run.py             one request from the command line
```
