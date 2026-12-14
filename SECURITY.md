# Security Policy

## Threat model at a glance

`qwen38-engine` exposes an OpenAI-compatible HTTP server. **The server has no
authentication, no authorization, and no TLS.** Anyone who can open a TCP
connection to the listening port can:

- send prompts and read completions (full inference access),
- occupy session slots and degrade or deny service for other clients, and
- drive the GPUs continuously.

This is expected for a single-user, on-LAN inference engine, but it means the
network placement of the port **is** the security boundary. Treat the port as
you would treat an unauthenticated remote shell.

## Default vs. shipped configurations

| Configuration | Bind address | Exposure |
|---|---|---|
| `bin/qwen38_server` with no `--host` | `127.0.0.1` | Loopback only — safe by default. |
| `systemd/qwen38.service` | `0.0.0.0:8338` | Reachable from the whole LAN. |
| `docker-compose*.yml` / `Dockerfile` | `0.0.0.0` (published port) | Reachable from wherever the port is published. |

The engine will happily bind `0.0.0.0` if you ask it to. Do not do so on a
network you do not control.

## Safe deployment guidance

- **Keep it on loopback** unless you have a reason not to. Run the server
  without `--host`, or with `--host 127.0.0.1`, and reach it over an SSH tunnel
  (`ssh -L 8338:127.0.0.1:8338 …`).
- **If you must expose it**, put it behind an authenticating, TLS-terminating
  reverse proxy or a private overlay network — for example Tailscale/WireGuard,
  Cloudflare Access/ Tunnel, or nginx/Caddy with auth and TLS in front. Never
  port-forward the raw engine port to the internet.
- **Firewall the port** to the specific hosts that need it if you run the
  systemd unit on a shared LAN.
- The engine reads and writes model weights and KV checkpoints under the repo
  directory and `~/.config/qwen38/`. Run it as an unprivileged user with access
  only to those paths.

## Reporting a vulnerability

Please **do not** open a public issue for a security vulnerability.

Report privately to the maintainer at **berke@beremaran.com** with:

- a description of the issue and its impact,
- steps to reproduce (a minimal request or config is ideal),
- the commit hash or version you tested, and
- any suggested fix, if you have one.

You should receive an acknowledgement as soon as practical. Once the issue is
understood and a fix is ready, the fix and attribution will be published; credit
is yours to choose (real name, handle, or anonymous).

## Scope notes

- This policy covers the engine source in this repository. The `Qwen3.8-27B`
  model weights are downloaded separately and are out of scope.
- Inherent model behaviours (e.g. a prompt causing the model to emit unsafe or
  incorrect text) are properties of the model, not vulnerabilities in this
  engine, and are not in scope here.