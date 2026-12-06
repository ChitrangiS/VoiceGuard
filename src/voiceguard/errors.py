"""Error taxonomy.

Strategy (see docs/DESIGN.md):
* Bad *input* is never an exception that escapes the pipeline: it is converted to a
  recorded REJECTED outcome (InvalidInputError, non-retryable).
* Environmental hiccups (locked DB, timeouts) are TransientError: retryable, the job
  goes back to PENDING until attempts are exhausted, then FAILED (recorded, recoverable).
* InvariantViolationError means *our code* is wrong. It is never swallowed or retried.
"""


class VoiceGuardError(Exception):
    code = "voiceguard_error"
    retryable = False


class ConfigurationError(VoiceGuardError):
    code = "configuration_error"


class InvalidInputError(VoiceGuardError):
    """The submitted record is malformed or violates input limits. Not retryable."""

    code = "invalid_input"


class TransientError(VoiceGuardError):
    """Temporary failure; the operation may succeed if retried."""

    code = "transient_error"
    retryable = True


class InvalidTransitionError(VoiceGuardError):
    """Requested status change is not allowed by the state machine."""

    code = "invalid_transition"


class StaleStateError(VoiceGuardError):
    """Optimistic-concurrency failure: another worker changed the row first."""

    code = "stale_state"


class InvariantViolationError(VoiceGuardError):
    """A system invariant was broken. Indicates a bug; must be loud."""

    code = "invariant_violation"


class AuditIntegrityError(VoiceGuardError):
    code = "audit_integrity"
