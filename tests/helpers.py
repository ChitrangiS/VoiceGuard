from sqlalchemy import Connection

from voiceguard.domain.enums import ProcessingStatus, Role
from voiceguard.domain.hashing import content_hash, idempotency_key
from voiceguard.domain.models import Conversation, Turn
from voiceguard.storage.repositories import EnqueueResult, enqueue_submission


def make_conversation(
    cid: str = "c1", texts: tuple[str, ...] = ("hello", "hi there")
) -> Conversation:
    roles = (Role.AGENT, Role.CUSTOMER)
    return Conversation(
        conversation_id=cid,
        turns=[Turn(index=i, role=roles[i % 2], text=t) for i, t in enumerate(texts)],
    )


def enqueue(
    conn: Connection,
    conv: Conversation,
    ruleset: str = "0.1.0",
    status: ProcessingStatus = ProcessingStatus.PENDING,
) -> EnqueueResult:
    digest = content_hash(conv)
    return enqueue_submission(
        conn,
        idempotency_key=idempotency_key(conv.conversation_id, digest, ruleset),
        external_conversation_id=conv.conversation_id,
        content_hash=digest,
        ruleset_version=ruleset,
        raw_payload=conv.model_dump_json(),
        initial_status=status,
    )
