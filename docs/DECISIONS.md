# Decisions

## 1. Drive Hermes Agent through its API server

**Context.** Hermes Agent documents three protocols for external programs ([Programmatic Integration](https://github.com/NousResearch/hermes-agent/blob/main/apps/docs/content/en/developer-guide/programmatic-integration.md)): ACP over stdio, a JSON-RPC gateway, and an [OpenAI-compatible HTTP server](https://github.com/NousResearch/hermes-agent/blob/main/apps/docs/content/en/user-guide/features/api-server.md). There is also a [Python library](https://github.com/NousResearch/hermes-agent/blob/main/apps/docs/content/en/guides/python-library.md), which needs Hermes' own managed environment.

**Decision.** Use `POST /v1/chat/completions`. It is stateless and language-neutral, and it needs no Hermes code in this repository. Checked against commit `144da11` (version 1.0.6).

**Consequence that shaped the design.** Hermes executes its *own* tools on the server and never returns pending tool calls to the client. If Jarvis exposed its tools to Hermes, for example over MCP, the calls would run inside Hermes' loop, where the approval gate, the allowlist and the budget could not stop them. So Hermes is used as the reasoning runtime: it returns the next action as text, and this repository validates and executes it. The price is that Hermes' own memory, skills and tools are not used here.

**Safety check.** That only holds if Hermes has no tools enabled for the `api_server` platform. `jarvis doctor` asks `GET /v1/toolsets` and refuses to continue otherwise. This was not hypothetical: with `platform_toolsets: {api_server: []}` a `mobile_device` toolset with 16 tools was still enabled, and the check caught it.

**Details handled.** Hermes reports failures inside a 200 response (`finish_reason: "error"` or `"cancelled"`), and it adds its own system prompt before ours.

## 2. Approval is a property of the tool, not of the prompt

**Context.** Asking the model to "always confirm before sending" works until it does not.

**Decision.** Tools declare a permission. The loop stores sensitive calls and stops. A human approves the stored arguments, and those exact arguments run.

**Why these tools.** Sending a message, cancelling an event and deleting a task cannot be undone, or affect other people. Creating an event is reversible and private, so it does not ask: approving everything trains people to approve without reading.

**Trade-off.** One pending decision per run. A request with two messages asks twice.

## 3. Memories need evidence

**Context.** A wrong memory is worse than a wrong answer, because it returns in every later conversation.

**Decision.** `memory_save` requires the user's exact words, and a deterministic validator checks them. The rejection reason goes back to the model.

**Trade-off.** Some fair paraphrases are rejected. Forgetting to store something is cheap; storing something false is not.

## 4. A deterministic model for CI

**Decision.** Tests, the demo and CI use a rule-based provider that can misbehave on cue.

**Why not recorded responses.** Recordings break with every prompt change and cannot react to a validation error or to a rejected approval.

**Trade-off.** Its score is about the product layer and says nothing about a model. The README keeps both tables apart.

## 5. Scorers do not share code with what they judge

The groundedness scorer has its own quote check, and the approval scorer rebuilds the rule from the audit log. The duplication is deliberate.

## 6. BM25 instead of embeddings

Eight short documents do not need a vector database. BM25 is 70 lines, deterministic and explains its ranking. With thousands of documents, or questions that share no words with the text, this would be the first thing to replace.

## 7. SQLite and one process

It makes `git clone` and one command possible, and a transaction is enough to guarantee that an approval is used once. The next step would be PostgreSQL with a row lock per conversation.

## 8. Message delivery is a stub

`message_send` writes to an outbox table. A public demo should not be able to message anybody.
