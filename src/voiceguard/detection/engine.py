"""LayeredEvaluator: detection layers -> scoring -> enforcement.

Fail closed: if a rule or the ML scorer raises, the exception propagates and the pipeline
records the submission as FAILED. A crashed detector must never silently become COMPLIANT.
"""

from typing import Protocol

from voiceguard.detection.enforcement import enforce
from voiceguard.detection.pack import PolicyPack
from voiceguard.detection.rules import build_rules
from voiceguard.detection.semantic import SemanticJudge
from voiceguard.detection.types import Candidate, PreparedConversation
from voiceguard.domain.models import Conversation, Verdict


class MLScorer(Protocol):
    model_id: str

    def candidates(self, prepared: PreparedConversation, pack: PolicyPack) -> list[Candidate]: ...


class LayeredEvaluator:
    def __init__(
        self, pack: PolicyPack, *, ml: MLScorer | None = None, judge: SemanticJudge | None = None
    ) -> None:
        self._pack = pack
        self._rules = build_rules(pack)
        self._ml = ml
        self._judge = judge
        ml_part = ml.model_id[:8] if ml else "noml"
        # Pack content hash + model id are part of the version: changing either is a new
        # ruleset, hence a distinct, auditable evaluation (see idempotency key).
        self.ruleset_version = f"{pack.version}-{pack.digest()[:8]}-{ml_part}"

    def evaluate(self, conversation: Conversation) -> Verdict:
        prepared = PreparedConversation.prepare(conversation)
        candidates: list[Candidate] = []
        for rule in self._rules:
            candidates.extend(rule.evaluate(prepared))
        if self._ml is not None:
            candidates.extend(self._ml.candidates(prepared, self._pack))
        if self._judge is not None:
            candidates.extend(self._judge.judge(prepared))
        return enforce(candidates, prepared, self._pack, self.ruleset_version)
