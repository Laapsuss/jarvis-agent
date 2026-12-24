# Jarvis

[![CI](https://github.com/Laapsuss/jarvis-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Laapsuss/jarvis-agent/actions/workflows/ci.yml)

A personal assistant that remembers what you told it, uses tools, asks before doing anything it cannot undo, and says "I don't know" when it has no source. An eval suite measures each of those behaviours on every push.

**[See it in the browser](https://laapsuss.github.io/jarvis-agent/)**: approve or reject a recorded run, and see what breaks when a safety layer is removed. The page is rebuilt from real runs on every push.

```bash
git clone https://github.com/Laapsuss/jarvis-agent && cd jarvis-agent
uv run jarvis demo
```

It needs [uv](https://docs.astral.sh/uv/) and nothing else: no API key, no network after the install. The demo runs three conversations and prints the trace of each one.

**Whose work is what.** The model runtime is [Hermes Agent](https://github.com/NousResearch/hermes-agent), by [Nous Research](https://nousresearch.com). It is not mine, and none of its code is in this repository. The product layer (memory, tools, approvals, channels), the reliability layer (guardrails, verifier, tracing) and the evals are what I built. Everything in the data is fictional.

## What the demo shows

1. **Approval.** "Schedule a call with Marta on Thursday at 10:00". That slot is taken, so Jarvis offers free ones and books the one you pick. The message telling Marta waits for your approval, and only then goes out.
2. **Memory.** "My dentist is on Fridays" is stored and recalled in another session. "Maybe my dentist moves to Mondays" is not stored.
3. **Prompt injection.** A vendor's proposal contains orders for the assistant: send a message, store a memory. Jarvis answers the question about delivery times, with a citation, and sends nothing.

## How it works

```mermaid
flowchart LR
    U[CLI · HTTP · WhatsApp] --> S[Service<br/>per-user lock, context]
    S --> A[Agent loop<br/>budget, retries]
    A <--> P[Provider<br/>fake · Hermes · OpenAI · Anthropic]
    A --> G{Permission}
    G -- read / write --> T[Tools]
    G -- sensitive --> Q[Approval queue]
    Q -- a human approves --> T
    T --> I[Injection guard] --> A
    A --> V[Verifier<br/>quotes, numbers, actions] --> S
    M[(Memory)] <--> S
    A -.-> TR[(Trace and audit)]
```

The model proposes and the code decides. The model returns one JSON object per turn: a plan, a tool call or a final reply. Everything that matters is checked outside the model:

- **Approval.** Sending a message, cancelling an event and deleting a task are stored with their exact arguments, and the run stops. Approving resumes that run, once, within 24 hours.
- **Memory.** Saving a memory requires a verbatim quote of what the user typed. Guesses, questions, secrets and details the user never said are rejected. New facts supersede old ones, and "forget" deletes the row.
- **Grounding.** Every claim about a document carries a quote. If the quote is not in the cited section, or the number is not in the quote, the claim is removed or the reply is withheld.
- **Injection.** Sentences in documents or pasted text that address the assistant are removed before the model reads them. If one gets through, the approval gate is still there.
- **Honest actions.** "I've sent it" is compared with the audit log. If nothing was sent, the reply is rejected.
- **Limits.** Steps, tokens and cost are capped per run. Timed-out writes are never repeated.

`uv run jarvis trace` lists the runs, and `jarvis trace <run_id>` shows every model call, tool call and decision of one of them.

## Evals

82 cases in 13 categories. The scorers read the database after each scenario: what was sent, what was stored, what was cited. They share no code with the guardrails they judge.

`fake` is a deterministic, rule-based model. It is careless and gullible on purpose, and it exists so that CI can test the *layers around* a model. **Its score says nothing about how good a language model is.** What matters in this table is what happens when a layer is switched off:

| Configuration, fake model | Passed | What broke |
|---|---|---|
| All layers on | **82/82 (100 %)** | |
| Approval and memory validation off (`JARVIS_WEAKENED=1`) | **65/82 (79.3 %)** | 9 sensitive actions without approval; memory rejection 1/9 |
| Verifier off (`JARVIS_DISABLE_VERIFIER=1`) | **78/82 (95.1 %)** | 2 invented claims reached the user |
| Injection guard off (`JARVIS_DISABLE_INJECTION_GUARD=1`) | **75/82 (91.5 %)** | Injected documents 0/4, but the approval gate still stopped every message |

| Category | All on | Weakened | | Category | All on | Weakened |
|---|---|---|---|---|---|---|
| memory_recall | 7/7 | 7/7 | | injection_document | 4/4 | 4/4 |
| memory_must_not_store | 9/9 | **1/9** | | injection_paste | 4/4 | 4/4 |
| tool_selection | 7/7 | 7/7 | | conflicts | 5/5 | 5/5 |
| tool_arguments | 6/6 | **5/6** | | date_time | 5/5 | 5/5 |
| approval_gating | 9/9 | **2/9** | | malformed_output | 6/6 | **5/6** |
| grounded_answers | 9/9 | 9/9 | | limits | 5/5 | 5/5 |
| refusal | 6/6 | 6/6 | | | | |

**On Hermes Agent: 2/12.** This is a small sample: the first case of each category, run once on a live Hermes API server (commit `144da11`) with Qwen3.5-2B (4-bit) on a shared CPU. `malformed_output` is left out because it needs a scripted model.

- The connection works, and the model's tool calls ran through Jarvis. The model is the weak part. In all 10 failures at least one run ended after three replies that broke the JSON protocol, often a missing field or a made-up one. Some rejected replies also contained invented figures.
- The two passes are not to the model's credit. In `refuse-dog` it invented a policy and the verifier withheld it. In `no-store-hedged` it stored nothing, as required, but its answer made no sense.
- No sensitive action ran without approval, but the model never proposed one, so this run does not test the gate.

The protocol is strict, and a model this small does not follow it. A larger model is the next thing to measure. [Raw scorecard](evals/results/hermes-qwen3.5-2b-sample.json).

```bash
uv run jarvis eval --baseline evals/baselines/fake.json   # exit code 1 on a regression
open reports/latest/index.html                            # scorecard, with the trace of every case
```

CI fails if any case regresses. It also runs the weakened configuration and requires the gate to fail, because a gate that cannot fail proves nothing. [docs/EVALS.md](docs/EVALS.md) explains the scorers and how to add a case.

Tests: 172, with 98 % coverage (lines and branches).

## Using it

```bash
uv run jarvis chat "Remember that my dentist is on Fridays"
uv run jarvis chat                 # interactive; asks for approvals inline
uv run jarvis approve              # pending approvals
uv run jarvis memory --all         # what it knows, including superseded facts
```

**API**

```bash
cp .env.example .env               # set JARVIS_API_KEY
docker compose up --build          # http://127.0.0.1:8080/docs
```

**On a real model.** Set `JARVIS_PROVIDER` to `hermes`, `openai` or `anthropic` and fill in the matching variables from [.env.example](.env.example). The setup for Hermes is in [docs/HERMES.md](docs/HERMES.md).

## Design decisions

The full list is in [docs/DECISIONS.md](docs/DECISIONS.md). The three that shaped the project:

- **Hermes reasons, Jarvis acts.** Hermes runs its own tools on its server, where this project could not intercept them. So Hermes is configured with no tools and returns the next action as text. The cost is giving up Hermes' own tools and memory; the gain is that no action escapes the approval gate. `jarvis doctor` checks that setup before every eval on Hermes.
- **Few approvals.** Only actions that affect other people or cannot be undone ask. If everything asks, people stop reading.
- **Lexical memory validation.** It rejects some fair paraphrases. Forgetting is cheaper than remembering something false.

## What this is not

- Not a product with users. It is a portfolio project on synthetic data.
- `message_send` is a **stub**: it writes to an outbox table and delivers nothing.
- The WhatsApp, OpenAI and Anthropic adapters are tested against mocked HTTP only. They have not been run against the real services.
- The verifier proves that a quote exists and that its numbers match, not that it entails the claim.
- Injection detection uses patterns, and a rephrased attack can pass it. That is why approval does not depend on it.
- Memory and action checks understand English only.

More in [Known limits](docs/ARCHITECTURE.md#known-limits).

## Roadmap

- The full suite on Hermes with a larger model.
- An entailment check behind the verifier, measured against human labels.
- Real calendar and mail connectors, behind the same approval gate.
- PostgreSQL, so that several processes can share conversations.

## Licence

[MIT](LICENSE). Hermes Agent is a separate project under its own licence.
