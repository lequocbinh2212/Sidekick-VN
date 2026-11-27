# ADR 0003 · Money moves only with a UI-minted approval token

- **Status:** accepted (Tier 1)
- **Context:** prompt injection can reach the model through user text and, later, documents and
  images. Filters reduce but cannot eliminate it.
- **Decision:** split transfers into `prepare` (a model tool) and `commit` (code only). `commit`
  requires an HMAC over draft id, user, account and amount, signed with a server secret when the
  user taps Confirm.
- **Consequences:** injection cannot complete a transfer by construction; every transfer costs the
  user one tap; the secret must be managed like any credential.
