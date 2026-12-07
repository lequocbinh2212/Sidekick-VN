# ADR 0003 · Money moves only with a signature from the user's device

- **Status:** accepted
- **Context:** prompt injection can reach the model through user text and, later, documents and
  images. Filters reduce but cannot eliminate it. The approval must therefore come from something
  the agent cannot produce, and be checked by the component that moves money.
- **Decision:** split transfers into `prepare` (a model tool) and `commit` (code only). Each device
  registers an Ed25519 public key with the wallet; the private key stays on the device. On Confirm
  the device signs the details shown on the card, and `commit` verifies that signature against the
  wallet's own draft record. The API and the agent only pass the signature through.
- **Consequences:** injection cannot complete a transfer by construction, and the server holds no
  key that can approve one; every transfer costs the user one tap; a compromised agent can create
  drafts but not confirm them. Device enrolment becomes the trust anchor and, in production, needs
  strong authentication (eKYC, OTP). The same design carries over unchanged when the wallet becomes
  a separate service.
- **History:** the first version used an HMAC token signed by the API with a server secret and
  verified by the wallet. Both ran in the same process with the same secret, so the token could not
  catch anything the graph wiring did not already prevent; it was replaced by the device signature.
