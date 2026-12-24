# Architecture

## One message, end to end

1. `Jarvis.chat` takes the user's lock, so turns of one user never interleave. Users do not block each other.
2. `split_pasted` separates what the user typed from what they pasted or forwarded.
3. `MemoryStore.recall` picks memories that share vocabulary with the message, plus standing preferences.
4. `user_prompt` builds one context message: clock, memories, recent turns, compacted older turns, pasted text. Everything that somebody else wrote is inside `<data>` as escaped JSON.
5. `Agent._loop` asks the provider for one JSON object at a time: a plan, a tool call or a final reply.
6. The run ends as `completed`, `refused`, `withheld`, `awaiting_approval` or `failed`. A failure always has a type and always reaches the user as text.

## Where each guarantee is enforced

None of these depend on the model following the prompt.

| Guarantee | Enforced in | How |
|---|---|---|
| Output has the right shape | `parsing.py` | Pydantic, `extra="forbid"`. The error goes back to the model, three attempts, then `invalid_output` |
| Sensitive tools wait for a human | `agent.py: _act` | The call is stored, not executed. Approval runs the stored arguments |
| An approval works once | `store.py: decide` | Check and write in one `BEGIN IMMEDIATE` transaction. Expires after 24 hours |
| Memories come from the user | `memory.py: validate` | `evidence` must be a verbatim quote of something they typed; hedges, questions, secrets, new numbers and flipped negations are rejected |
| Quotes exist | `verifier.py` | Verbatim match against the cited section; superseded sources are rejected |
| Figures are supported | `verifier.py` | Every number in a claim must be in the quote, in the question or in an admissible calculation |
| "I've sent it" is true | `actions.py` | Completion claims are compared with the audited effects of the session |
| Documents cannot give orders | `guardrails.py` | Sentences addressed to the model are removed before it reads them |
| A run cannot spend without limit | `agent.py: _check_budget` | Checked after every model call and before acting on it |
| Trace and audit are not edited | `db.py` | SQLite triggers abort `UPDATE` and `DELETE` |

## Pausing for approval

When the model proposes a sensitive call, `Agent._act` validates the arguments, renders a preview from the real data (the title of the event, not its id) and returns `Paused`. The service stores the approval together with a `Checkpoint`: messages, budget used, calculations and effects. The process can stop there.

`Jarvis.decide` consumes the approval, erases the checkpoint and resumes the same run. Trace numbering continues, so one run is one story even if a day passes in between. After a rejection the model is told that nothing was done and has to say so.

## Memory

- A memory has a kind, a subject, a text, the evidence and the run that created it.
- A new statement about the same subject supersedes the old one. The old one is kept, inactive, and `jarvis memory --all` shows both.
- "Forget" deletes the rows, including superseded versions.
- Conversations longer than `history_turns` are compacted from stored turns and audited effects. There is no model-written summary, so compaction cannot introduce facts.

## Tools

Each tool declares an input model, an output model and a permission: `read`, `write` or `sensitive`. Reads are retried on timeouts. A write that times out is not repeated, because the thread may still finish; it is reported as unknown.

## Storage

One SQLite file. Runs and approvals are rows with a JSON document, because they are read whole. Calendar, tasks and notes are ordinary tables, because they are queried.

## Known limits

- The verifier proves that a quote exists and that its numbers match. It does not prove that the quote *entails* the claim.
- Injection detection is a list of patterns. A rephrased attack can pass it. The approval gate and the memory validator are the layers behind it.
- Memory validation is lexical. It rejects some fair paraphrases, and it only knows English hedges.
- Phantom-action detection covers common English phrasings.
- Redaction covers e-mail, phone, IBAN, card and "password is ..." patterns in traces, audit and run records. Chat turns, memories and pending checkpoints are stored as written, because the product needs them.
- One process per database for the per-user lock. Approvals are safe across processes; interleaved chat turns are not.
- The API has one key per deployment and trusts `user_id` once the key is accepted.
