# ADR 0003 · Money moves only after the user confirms

- **Status:** accepted
- **Context:** prompt injection can reach the model through user text and, later, documents and
  images. Filters reduce but cannot eliminate it, so no model output on its own may move money.
- **Decision:** split transfers into `prepare` (a model tool that creates a pending draft) and
  `commit` (code only, not a tool). After `prepare`, the graph pauses with `interrupt()` and the UI
  shows a confirmation card; only the user's Confirm, sent to `/confirm` by the UI, resumes the
  graph into `execute`, which calls `commit`. The wallet re-checks the draft's owner, status,
  balance, limits and recipient risk at commit time.
- **Consequences:** injection can at most create a draft the user sees and can cancel; every
  transfer costs the user one tap. The confirmation is only as trustworthy as the request that
  carries it: here the user comes from the simulated `X-User-Id` login, and a real wallet would bind
  the confirmation to an authenticated session with strong customer authentication (PIN,
  biometrics, OTP).
