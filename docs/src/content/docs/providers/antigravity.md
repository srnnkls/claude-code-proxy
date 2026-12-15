---
title: Antigravity
description: Run Claude Code on Antigravity models through Google's official agy CLI, with Claude Code's tools bridged over MCP.
---

The Antigravity provider drives Google's official Antigravity CLI over the Agent Client Protocol (`agy acp`). Claude Code keeps its tools, permissions and transcript; `agy` serves the model. Claude Code's tools reach the model through a loopback MCP server that the proxy runs for each session.

## Setup

Install the [Antigravity CLI](https://antigravity.google/docs/install?tab=cli), run `agy` once and sign in with Google, then check the proxy's view of it:

```sh
claude-code-proxy antigravity auth status
```

The status lists the `agy` binary, its ACP server version, whether it is signed in, and every model the account offers with its effort levels. The proxy stores no Antigravity credentials; sign-in and sign-out stay in `agy`.

## Models

Use `gemini-<model>` directly, or `agy/<model-id>` for any model from `auth status` (including Claude models):

```sh
claude --model gemini-4-neon
claude --model agy/claude-opus-5-5-high
```

A trailing `-low`, `-medium`, `-high` or `-xhigh` selects that effort and wins over the effort Claude Code requests. Without one, Claude Code's `output_config.effort` applies; an effort the model does not offer falls back to the nearest lower level it does. A model or effort the account does not offer fails the request with HTTP 400 instead of being substituted.

`claude-code-proxy models` advertises `gemini-4-neon`, `gemini-4-carbon`, `gemini-4-hydrogen`, `agy/claude-opus-5-5` and `agy/claude-sonnet-5-5`. Any other `gemini-*` or `agy/` ID is passed to `agy`, which decides.

## How a conversation runs

Each Claude Code conversation gets its own `agy` process and session, started in a proxy-owned profile with a restricted agent that disables `agy`'s native tools, rules and skills. Its working directory is an empty folder, so `agy` reads nothing from your project.

- A tool call from the model is held open on the MCP bridge while Claude Code runs the tool. A result of at most 9,000 text bytes returns in place and the same `agy` turn continues. A larger result cancels that turn and arrives as the next prompt, since `agy` truncates MCP results at about 10,000 bytes.
- Between turns, the proxy sends `agy` only the new messages.
- When the transcript no longer matches what the session saw (a rewind, compaction, another system prompt or tool set, a restart of the proxy), the proxy starts a fresh session and replays the transcript as labeled history. Prompts above 180,000 bytes are split into acknowledged parts.
- Claude Code's background forks (summaries, suggestions, `/btw`) run in sessions of their own, closed after the turn.
- Idle sessions close after 15 minutes; at most 12 stay open. Each session runs two `agy` processes.

`agy` keeps its own copy of every conversation. The proxy deletes it when the session closes unless `CCP_AGY_KEEP_TRANSCRIPTS` is set.

## Errors

| Situation | Response |
| --- | --- |
| `agy` not signed in | HTTP 401 |
| Model or effort not offered | HTTP 400 |
| `agy` reports `RESOURCE_EXHAUSTED` or another quota notice | HTTP 429; the `agy` turn is cancelled so Claude Code's retry policy decides the backoff |
| The model calls a tool outside the bridge, or `agy` runs its default agent | The turn fails and the session is closed |
| `agy` exits or stalls for 10 minutes | HTTP 502, or an `error` event after streaming began |

## System prompt

By default the proxy does not forward Claude Code's system prompt to Antigravity: `agy` keeps its own, followed by short notes on the tool bridge. Claude Code's environment, `CLAUDE.md`, skills and output style arrive inside its messages and still reach the model. `"antigravity": {"dropSystemPrompt": false}` in `config.json` forwards it again; see [Configuration](/reference/configuration/).

Antigravity answers `RESOURCE_EXHAUSTED (code 429)` regardless of remaining quota when the system prompt contains certain Claude Code lines, and `agy` 1.5.30 retries that answer silently for about 2.5 minutes before reporting it. A forwarded system prompt loses these lines:

- the identity line, such as `You are a Claude agent, built on Anthropic's Claude Agent SDK.` or `You are Claude Code, Anthropic's official CLI for Claude.` (`agy` 1.5.27, 2026-12-09);
- the paragraph starting `IMPORTANT: Assist with authorized security testing, defensive security, CTF challenges, and educational contexts.` (`agy` 1.5.27, 2026-12-09);
- the Harness line starting `- Text inside <pasted_content> tags was pasted into the message by the user` (`agy` 1.5.30, Claude Code 2.1.346, 2026-12-15).

## Configuration

- `CCP_AGY_BIN` names the `agy` binary; by default the proxy uses `agy` on `PATH`, then `~/.local/bin/agy`.
- `CCP_AGY_HOME` moves the proxy-owned profile, by default `antigravity/` in the proxy's configuration directory.
- `CCP_AGY_KEEP_TRANSCRIPTS` keeps `agy`'s conversation copies for diagnosis.

`agy` runs with an allowlisted environment, so variables such as `GEMINI_API_KEY` or `GOOGLE_APPLICATION_CREDENTIALS` cannot move it off its own sign-in.
