from enum import IntEnum, StrEnum


class Role(StrEnum):
    AGENT = "agent"
    CUSTOMER = "customer"
    SYSTEM = "system"


class ProcessingStatus(StrEnum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    PROCESSED = "PROCESSED"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    REJECTED = "REJECTED"
    FAILED = "FAILED"


# State machine. FAILED is recorded and recoverable (-> PENDING); the other three
# terminal outcomes are final for the automated pipeline. NEEDS_REVIEW -> PROCESSED is
# the human-review resolution.
ALLOWED_TRANSITIONS: dict[ProcessingStatus, frozenset[ProcessingStatus]] = {
    ProcessingStatus.PENDING: frozenset({ProcessingStatus.PROCESSING, ProcessingStatus.REJECTED}),
    ProcessingStatus.PROCESSING: frozenset(
        {
            ProcessingStatus.PROCESSED,
            ProcessingStatus.NEEDS_REVIEW,
            ProcessingStatus.FAILED,
            ProcessingStatus.PENDING,  # lease expired / retry
        }
    ),
    ProcessingStatus.FAILED: frozenset({ProcessingStatus.PENDING}),
    ProcessingStatus.NEEDS_REVIEW: frozenset({ProcessingStatus.PROCESSED}),
    ProcessingStatus.PROCESSED: frozenset(),
    ProcessingStatus.REJECTED: frozenset(),
}


class Severity(IntEnum):
    """Ordered so max() and comparisons express escalation."""

    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class Decision(StrEnum):
    COMPLIANT = "COMPLIANT"
    VIOLATION = "VIOLATION"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class Layer(StrEnum):
    DETERMINISTIC = "DETERMINISTIC"
    ML = "ML"
    LLM = "LLM"


class Category(StrEnum):
    # Provisional set; finalised with the policy pack in Phase 3.
    SENSITIVE_DATA_EXPOSURE = "SENSITIVE_DATA_EXPOSURE"
    PROMPT_INJECTION = "PROMPT_INJECTION"
    HARASSMENT_OR_THREAT = "HARASSMENT_OR_THREAT"
    MISLEADING_CLAIM = "MISLEADING_CLAIM"
    MISSING_DISCLOSURE = "MISSING_DISCLOSURE"
    UNVERIFIED_DISCLOSURE = "UNVERIFIED_DISCLOSURE"
    CONTRADICTION = "CONTRADICTION"
