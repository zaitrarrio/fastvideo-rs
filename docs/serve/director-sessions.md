# Director sessions over HTTP

A director session (docs/serve/director-chunks.md, director-causal.md) with no
WebRTC peer: the video goes to the session's stream output
(stream-outputs.md), the control messages go over HTTP. Why:
[ADR-0026](../adr/0026-headless-director-story-writer.md). Needs `[protocols]
fal` and `fal_director`, and a build with `webrtc` and `http-client` (every
release image); `fal_apps = []` serves these sessions and no fal app. Native auth, like `/fv/v1/streams`.

| request | what |
|---|---|
| `POST /fv/v1/director/sessions` | open: `{model, max_seconds?, output?, configure: {prompt, …}}` → 201 and the session |
| `GET /fv/v1/director/sessions` | the sessions, ended ones for 10 minutes |
| `GET /fv/v1/director/sessions/{id}?after=N` | the session; with `after`, also `messages` with `seq` > N |
| `POST /fv/v1/director/sessions/{id}/messages` | a client message: `{"type": "prompt", "prompt": "…", "replan": true}` → `{id, answer, session}` |
| `DELETE /fv/v1/director/sessions/{id}` | `stop`, answered once the engine session is released |

- `model` is a served model's id, name or alias. `output` defaults to
  `{"kind": "cloudflare"}`. `configure` takes the fields of the director's
  `configure` message (`upsample`, `style`, `entities`, `resolution`,
  `aspect_ratio`, `chunk_duration`, `image_url`, …); an unknown field is a 400.
- `prompt_version` may be left out: the server numbers messages in order.
- `POST` waits up to 5 s for `configured`. A long premise is digested by the
  LLM first and takes longer: the answer then has `configured: null`; poll.
- `answer` is the session's reply (`prompt_pending`, `prompt_applied`, …), or
  `null` when none came within 2 s; it then shows up in `messages`.
- Errors are `{"error": {kind, message, param}}`: 400 a refused message, in the
  session's words; 404 no such session; 429 the machine is busy, or the session
  has ended.

The session object: `{id, model, causal, max_seconds, status: {state:
starting | publishing | streaming | closed, end_reason, error, output_error},
output, playback, configured, prompt_version, segments, chunk, metrics, seq}`.
`segments` are the last 24 `segment_expanded` messages: what the writer wrote.

A session ends on `DELETE`, at `max_seconds`, when its output ends, and after
120 s without a request: poll while someone watches.
