"""Reader-facing names for figures (no internal codes, no abbreviations). Tables may use the shorter names in
``paper_figures.NAME``; figures must use these."""

NAME_FULL = {
    "B0": "Rule engine (deterministic, no training)",
    "B1": "Previous episode model as trained",
    "B2": "Previous Transformer, retrained",
    "B3": "Gradient boosting on summary features",
    "B4": "Temporal encoder with mean pooling",
    "B5": "Proposed model",
    "B6": "Proposed model with self-supervised pretraining",
    "B5_tcn": "Proposed model (temporal convolution encoder)",
    "B5_gru": "Proposed model (gated recurrent encoder)",
    "B5_tr": "Proposed model (Transformer encoder)",
    "abl_mean": "Proposed model without attention pooling",
    "abl_noaux": "Proposed model without auxiliary heads",
    "abl_noeng": "Proposed model without rule-engine channels",
    "abl_pose": "Proposed model without contact and rule-engine channels",
    "abl_nokp": "Proposed model without raw keypoint channels",
    "B5_mb_frozen": "Proposed model with frozen MotionBERT encoder",
    "B5_mb_ft": "Proposed model with fine-tuned MotionBERT encoder",
    "A1": "Proposed model with per-camera normalization",
    "A2": "Proposed model with per-camera normalization of pose channels only",
    "A3": "Proposed model with camera-mixing augmentation",
    "A4": "Proposed model with within-clip normalization",
    "A5": "Proposed model with per-camera normalization of pose channels and camera mixing",
    "A6": "Proposed model without quality channels (post hoc)",
    "A7": "Proposed model with clipped inputs (post hoc)",
}
MOUNT_FULL = {"holdout_door_A": "Tractor A, door camera", "holdout_door_B2": "Tractor B, door camera", "holdout_mevo_A": "Tractor A, in-cab camera", "holdout_mevo_B": "Tractor B, in-cab camera",
              "door_A": "Tractor A, door camera", "door_B2": "Tractor B, door camera", "mevo_A": "Tractor A, in-cab camera", "mevo_B": "Tractor B, in-cab camera", "door_B1": "Tractor B, second door camera"}
MOUNTS = ["holdout_door_A", "holdout_door_B2", "holdout_mevo_A", "holdout_mevo_B"]
DIRECTION_FULL = {"trainA": "Trained on tractor A, scored on tractor B", "trainB": "Trained on tractor B, scored on tractor A"}
GROUP_FULL = {"keypoints": "Keypoints", "contact": "Contact", "facing": "Facing", "kinematics": "Kinematics", "context": "Context", "quality": "Quality", "engine": "Rule engine"}
ORDER_GROUPS = [("Comparison systems", ["B0", "B3", "B2", "B4"]), ("Proposed", ["B5", "B6"]), ("Camera adaptation", ["A1", "A6"]), ("Large pretrained motion encoder", ["B5_mb_frozen", "B5_mb_ft"])]
ORDER_MAIN = [c for _, cs in ORDER_GROUPS for c in cs]
TUNE_KEY = {"tcn": "B5_tcn", "gru": "B5_gru", "transformer": "B5_tr"}
FAMILY_FULL = {"tcn": "dilated temporal convolution", "gru": "gated recurrent unit", "transformer": "Transformer"}
