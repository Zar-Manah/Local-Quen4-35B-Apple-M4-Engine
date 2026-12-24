# Security Policy

## Local-First Security Model

- **100% Offline Execution:** Inference, tokenization, prefix caching, and terminal rendering execute entirely on-device with zero cloud calls and zero telemetry.
- **Localhost Server Binding:** `--server` binds to `127.0.0.1` by default. Avoid exposing it directly to untrusted networks without authentication and TLS termination.
- **Optional Local Tools in `--chat`:** Interactive `--chat` enables local `write_file`, `read_file`, and `bash` tool execution by default so the model can act as a coding agent. Use `--no-tools` (or `/tools off` inside the session) when chatting with untrusted prompts or when you want read-only conversation.
- **ChatML Control-Token Isolation:** User messages and tool outputs (`read_file` / `bash`) are encoded with `parse_special = false` so literal `<|im_end|>` or `<tool_call>` payloads cannot spoof system or assistant turns.

## Supported Versions

| Version | Supported |
|---|---|
| `v1.1.x` | Yes |
| `v1.0.x` | Security fixes via upgrade to `v1.1.x` |

## Reporting a Vulnerability

Please report security issues privately through GitHub's **Security Advisories** feature (or open a minimal issue without exploit details requesting a private contact channel). Include the affected version, OS version, and minimal reproduction steps.
