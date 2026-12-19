# Synthetic sample

The 20 units in this folder are artificial. No part of them comes from the study's recordings: there are no real
people, keypoints, masks, frames or labels here. `scripts/make_synthetic_sample.py` writes them, and running it again
gives the same files.

Each of the four camera positions (`door_A`, `door_B2`, `mevo_A`, `mevo_B`) gets the same schematic access structure:
four steps between a left and a right railing, a door zone above and a ground zone below, on a 1920 x 1080 frame. Each
unit is one artificial COCO-17 skeleton climbing that structure for 51 frames at 10 frames per second. Its shoulder
line sets its facing against the camera's facing reference (`configs/rule_engine.yaml`), and its wrists rest on the
railings or hang free. The 6 high-risk units face away from the machine for most of the climb; three units add a second
person standing on the ground. There are 18 three-second clips and 2 whole climbs, 10 ingress and 10 egress.

The sample shows the format of the pipeline's input and lets it run end to end. Its labels follow from how the units
were drawn, so the scores it gives say nothing about the method's accuracy. The article's results are rebuilt from
the aggregate results in `results/`.

| Path | Content |
|---|---|
| `perception/<sequence>.jsonl` | Pipeline input, one line per frame: person boxes, 17 keypoints with confidences, track ids, grip scores, step and railing masks (COCO RLE), door score, camera zones |
| `consensus_masks/` | Sequence-consensus and per-camera mount masks of the feature layer (here equal to the fixed structure masks) |
| `geometry/zones.json`, `geometry/sequences.csv` | Camera zones (climbing axis, door and ground zones) and the sequence list |
| `units.csv` | One row per unit: camera, clip or whole climb, slots, climb direction, label, and the operator's track for whole climbs |
