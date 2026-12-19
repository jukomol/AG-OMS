"""``DeterministicSafetyEngine``: one frame of masks and keypoints in, one verdict and one 41-dim vector
out. Orchestration only; no state of any kind (identical input → identical output in any call order).

``evaluate`` = ``decide(measure(frame))``. ``measure`` is threshold-independent and ``decide`` is cheap, so the
grid search on the perception training frames measures each frame once and re-decides per grid point.
"""

from __future__ import annotations

import numpy as np

from cabaccess.rules.config import EngineConfig
from cabaccess.rules.evaluators import PersonDecision, RiskEvaluator, Thresholds, primary_operator
from cabaccess.rules.measure import PersonMeasure, measure_frame
from cabaccess.rules.vector import FeatureVectorBuilder
from cabaccess.schemas.perception import FramePerceptionInput
from cabaccess.schemas.verdict import ContextState, FeatureVector41, PersonVerdict, RiskLevel, SafetyVerdict

DEFAULT_REFERENCE = (0.0, 1.0)   # chest toward the camera (cameras are machine-mounted)


class DeterministicSafetyEngine:
    def __init__(self, cfg: EngineConfig, thresholds: Thresholds | None = None):
        self.cfg = cfg
        self.th = thresholds or Thresholds.from_config(cfg)
        self.off_risk = RiskLevel(cfg.rules.person_off_structure_risk)

    # -- facing reference -------------------------------------------------------------------------------------------
    def reference(self, frame: FramePerceptionInput) -> np.ndarray:
        if self.cfg.facing.reference == "zones" and frame.zones and frame.zones.machine_side_vector:
            v = np.asarray(frame.zones.machine_side_vector, float)
        else:
            v = np.asarray(self.cfg.facing_reference.get(frame.camera_id,
                                                         self.cfg.facing_reference.get("_pooled", DEFAULT_REFERENCE)), float)
        return v / max(np.linalg.norm(v), 1e-9)

    # -- pipeline ----------------------------------------------------------------------------------------------------
    def measure(self, frame: FramePerceptionInput) -> list[PersonMeasure]:
        return measure_frame(frame, self.th.kp_min, self.cfg.contact.reach_tolerance)

    def decide(self, frame: FramePerceptionInput, measures: list[PersonMeasure], th: Thresholds | None = None
               ) -> SafetyVerdict:
        th = th or self.th
        if not measures:
            return SafetyVerdict(frame_id=frame.frame_id, camera_id=frame.camera_id, risk=RiskLevel.NOT_APPLICABLE,
                                 context_state=ContextState.NO_PERSON, rule_fired="R1_no_person")
        ref = self.reference(frame)
        decisions: list[PersonDecision] = [RiskEvaluator.evaluate(m, ref, th, self.off_risk) for m in measures]
        prim = primary_operator(measures)
        persons = []
        for m, d in zip(measures, decisions):
            vec = FeatureVectorBuilder.build(m, d, ref, frame.door_open_score)
            persons.append(PersonVerdict(
                person_index=m.index, risk=d.risk, context_state=d.context, rule_fired=d.rule, contacts=d.contacts,
                grip_scores={k: float(min(max(v, 0.0), 1.0)) for k, v in m.grip.items()},
                vector=FeatureVector41.from_array(vec), heuristic_confidence=d.heuristic_confidence))
        # frame verdict = highest risk; its rule/context come from that person (ties → primary operator)
        top = max(p.risk.severity for p in persons)
        cands = [i for i, p in enumerate(persons) if p.risk.severity == top]
        w = prim if prim in cands else cands[0]
        return SafetyVerdict(frame_id=frame.frame_id, camera_id=frame.camera_id, risk=persons[w].risk,
                             context_state=persons[w].context_state, rule_fired=persons[w].rule_fired, persons=persons,
                             primary_person_index=prim, vector=persons[prim].vector,
                             heuristic_confidence=persons[prim].heuristic_confidence)

    def evaluate(self, frame: FramePerceptionInput) -> SafetyVerdict:
        return self.decide(frame, self.measure(frame))
