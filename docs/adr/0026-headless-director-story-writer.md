# ADR-0026: Director sessions without a peer, and Story's writing rules

- Status: Accepted (2026-12-31). Run on a GPU the same day (fastvideo-studio
  `docs/runs/2026-12-31-runpod-pro6000-live-director`); decision 6 follows from it.
- Date: 2026-12-31
- Decision-id: FVID-2026-12-31-headless-director
- Source: owner request, 2026-12-31 ("Rebuild Live on the Director engine with
  Story's writer"; fastvideo-studio's Live mode)
- Code: `crates/fastvideo-upsampler/src/director.rs`,
  `crates/fastvideo-fal/src/director/headless.rs`,
  `crates/fastvideo-serve/src/director_sessions.rs`; usage in
  `docs/serve/director-sessions.md`

## Context

fastvideo-studio's Live mode ran on `/fv/v1/streams`: a queue of clips, or a
causal rollout, that repeats the prompt it was given. The fal director already
does what Live was meant to be (a premise, a writer planning segments ahead,
directions that replan or append, chunks anchored on the last frame), but a
director session needs a WebRTC peer, and the studio's hosts sit behind a proxy
that carries HTTP and no UDP. The director's media already has a way out that
needs no peer: the output copy (`x_fv_output`), a WHIP push to Cloudflare
Stream.

The studio's Story mode and the director each have a writer on the same local
LLM (Qwen3-VL-4B). In a blind comparison (one judge, one round, the 4B model at
Q4 on a CPU, prompts only and no video) Story's prompts scored higher on every
axis, and 11 of the director's 30 segments never finished their JSON within
1536 tokens; none of Story's 60 failed.

## Decision

1. **The director's writer takes Story's rules.** The system prompt, the
   `opening` (the first moment, mid-motion) and `cut` (a scene jump) fields,
   bounded strings and lists in the schema, a token cap, only the newest
   segment in full in the history, a repeated beat asked for again (at most
   twice, within the same timeout) with the story's next turn, and a fallback
   prompt that names who and where before the direction. The premise digest, the
   deck, vision and the token budgets stay the director's. The bounds are sent
   to a local LLM only: hosted strict modes may refuse `maxLength`.
2. **A cut is a cut.** On a clip model a segment with `cut` starts from its
   prompt, not from the last frame. A causal model has one rollout: its prompt
   switches as before.
3. **A session's client is a peer or a mailbox** (`session::Client`). The
   session task, control state machine and deck are the same code. A headless
   session gets the same events a peer would send, encodes nothing itself, and
   collects its messages for a reader.
4. **`/fv/v1/director/sessions`**, native API and auth: open (with the
   `configure`), read, message, stop. An output is required, Cloudflare Stream
   by default.
5. **Nobody connected needs other ends.** A headless session ends when its
   output ends (a peer's session goes on without its copy) and after
   `headless_idle` (120 s) without a request.
6. **A dry stream takes the answer there is.** On the GPU a local writer took
   4-5 s a segment beside the video model and 8-9 s when a repeated beat was
   asked for again, for 5 s of film. When the next chunk waits for its segment
   and nothing is queued behind the one playing, a repeated beat is not asked
   for again, and asking already begun is given up (`set_hurry`). A bounded
   (local) writer is also told one sentence a field and 40 words of action
   instead of 60; a hosted one keeps the longer rule.

## Consequences

- The writer changes for every director session with `upsample`, WebRTC ones
  included. `docs/serve/upsampler-spec.ts` is no longer the prompt's source;
  it stays as the design's origin.
- The admission limit is shared: a headless session and a browser's count as
  the same `max_sessions`.
- A peer-only feature stays peer-only: media latency through Cloudflare is the
  output's, not WebRTC's.
- Whether better prompts make better video is not shown here: it needs a GPU
  run.

## Tests

`crates/fastvideo-upsampler` (unit, `tests/http.rs`): schema bounds, repeats,
turns, cast, fallback. `crates/fastvideo-fal/tests/director_headless.rs`:
causal and clip sessions into a fake output, the cut, refusals, a dead output,
idle. `crates/fastvideo-serve/tests/output_copies.rs`
(`headless_director_session_over_http`): the routes, with video and audio
arriving at an in-process WHIP endpoint.
