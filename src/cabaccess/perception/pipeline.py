"""Inference wrapper of the frozen perception: one BGR frame -> ``FramePerceptionInput``.

Pipeline (sequential, as benchmarked):
  1. machinery masks: selected segmentation model (Ultralytics), imgsz 1280, retina masks, conf ≥ ``seg_conf``;
  2. persons: YOLO11m person detector (COCO, zero-shot) → ViTPose++ top-down keypoints on 256×192 crops with flip test
     (the evaluated configuration), keypoint confidence = heatmap peak;
  3. door-open score: MobileNetV3-Small on the letterboxed whole frame.
Masks are returned as COCO RLE at full resolution; keypoints in image pixels (COCO-17 order).

Usage::

    from cabaccess.perception.pipeline import PerceptionPipeline
    pipe = PerceptionPipeline.from_weights()
    out = pipe(cv2.imread(path), frame_id="f0001", camera_id="door_A")
"""

from __future__ import annotations

import cv2
import numpy as np
import torch

from cabaccess.paths import weights_dir
from cabaccess.schemas.perception import DerivedZones, DetectionBox, FramePerceptionInput, PersonInstance, PoseKeypoints17, SegmentationMask


class PerceptionPipeline:
    def __init__(self, seg_weights: str, pose_weights: str, det_weights: str, door_weights: str | None = None,
                 seg_imgsz: int = 1280, seg_conf: float = 0.25, det_conf: float = 0.25, seg_half: bool = True,
                 pose_fp16: bool = False, max_persons: int = 10, device: str = "cuda"):
        """``device="cpu"`` runs everything in fp32 on the CPU (same weights; used when the GPU is busy training)."""
        from ultralytics import YOLO

        from cabaccess.perception.vitpose_adapter import _load

        self.dev = torch.device(device)
        gpu = self.dev.type == "cuda"
        self.seg = YOLO(seg_weights)
        self.det = YOLO(det_weights)
        self.pose = _load(pose_weights).to(self.dev).eval()
        ud = 0 if gpu else "cpu"
        self.seg_kw = dict(imgsz=seg_imgsz, conf=seg_conf, retina_masks=True, half=seg_half and gpu, verbose=False, device=ud)
        self.det_kw = dict(imgsz=1280, conf=det_conf, classes=[0], max_det=max_persons, half=gpu, verbose=False, device=ud)
        self.pose_fp16 = pose_fp16 and gpu
        self.door = None
        if door_weights:
            from cabaccess.perception.door_state import build_model

            self.door = build_model().to(self.dev).eval()
            self.door.load_state_dict(torch.load(door_weights, map_location=self.dev))

    @classmethod
    def from_weights(cls, root=None, **kw) -> PerceptionPipeline:
        """The frozen models from the weights folder (``cabaccess.paths.weights_dir``): ``segmentation.pt`` (refitted
        YOLO11-s instance segmentation), ``pose/`` (refitted ViTPose++-B), ``person_detector.pt`` (YOLO11-m, COCO) and
        ``door_state.pt`` (door classifier). The fine-tuned weights were trained on participant frames and are not
        public."""
        root = root or weights_dir()
        return cls(seg_weights=str(root / "segmentation.pt"), pose_weights=str(root / "pose"), det_weights=str(root / "person_detector.pt"),
                   door_weights=str(root / "door_state.pt"), **kw)

    # ------------------------------------------------------------------------------------------------- stages
    def machinery(self, frame: np.ndarray) -> list[SegmentationMask]:
        from cabaccess.perception.coco_io import encode_mask

        r = self.seg.predict(frame, **self.seg_kw)[0]
        if r.masks is None:
            return []
        names = self.seg.names
        masks = r.masks.data.cpu().numpy() > 0.5                                  # (N, H, W) full resolution
        return [SegmentationMask(cls=names[int(c)], score=float(s), rle=encode_mask(m))
                for c, s, m in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), masks)]

    def reset_tracks(self) -> None:
        """Forget the person tracker's state (call at every new sequence)."""
        if getattr(self.det, "predictor", None) is not None and getattr(self.det.predictor, "trackers", None):
            for t in self.det.predictor.trackers:
                t.reset()

    @torch.no_grad()
    def persons(self, frame: np.ndarray, track: bool = False) -> list[PersonInstance]:
        """Detected persons with ViTPose keypoints; ``track=True`` uses ByteTrack (Ultralytics) on the detections
        and fills ``track_id`` (state persists across calls until ``reset_tracks``)."""
        from cabaccess.perception.topdown import IMAGENET_MEAN, IMAGENET_STD, INPUT_HW, affine_matrix, box_to_center_scale, decode_heatmaps, warp_points
        from cabaccess.schemas.perception import COCO_FLIP_INDEX

        if track:
            r = self.det.track(frame, persist=True, tracker="bytetrack.yaml", **self.det_kw)[0]
        else:
            r = self.det.predict(frame, **self.det_kw)[0]
        boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
        scores = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(0)
        ids = (r.boxes.id.cpu().numpy().astype(int).tolist() if (track and r.boxes is not None and r.boxes.id is not None)
               else [None] * len(boxes))
        if not len(boxes):
            return []
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        crops, Ms = [], []
        for x1, y1, x2, y2 in boxes:
            c, s = box_to_center_scale(np.array([x1, y1, x2 - x1, y2 - y1], np.float32))
            M = affine_matrix(c, s, 0.0, INPUT_HW)
            crops.append((cv2.warpAffine(rgb, M, INPUT_HW[::-1]).astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD)
            Ms.append(M)
        t = torch.from_numpy(np.stack(crops).transpose(0, 3, 1, 2)).to(self.dev)  # (N, 3, 256, 192)
        idx = torch.zeros(len(t), dtype=torch.long, device=self.dev)
        with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.pose_fp16):
            hm = self.pose(pixel_values=t, dataset_index=idx).heatmaps.float()
            hf = self.pose(pixel_values=torch.flip(t, [3]), dataset_index=idx).heatmaps.float()
        hm = ((hm + torch.flip(hf, [3])[:, list(COCO_FLIP_INDEX)]) / 2).cpu().numpy()   # (N, 17, 64, 48)
        xy, conf = decode_heatmaps(hm)
        out = []
        for i, (b, s, M) in enumerate(zip(boxes, scores, Ms)):
            pts = warp_points(xy[i] * (INPUT_HW[0] / hm.shape[2]), cv2.invertAffineTransform(M))
            kp = [(float(x), float(y), float(np.clip(c, 0.0, 1.0))) for (x, y), c in zip(pts, conf[i])]
            out.append(PersonInstance(box=DetectionBox(xyxy=tuple(float(v) for v in b), score=float(s), cls="person"),
                                      keypoints=PoseKeypoints17(xyc=kp), track_id=ids[i]))
        return out

    @torch.no_grad()
    def door_open(self, frame: np.ndarray) -> float | None:
        if self.door is None:
            return None
        from cabaccess.perception.door_state import MEAN, STD, whole_frame

        img = whole_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        x = torch.from_numpy(((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)).to(self.dev)[None]
        return float(torch.sigmoid(self.door(x)).item())

    def __call__(self, frame: np.ndarray, frame_id: str, camera_id: str,
                 zones: DerivedZones | None = None) -> FramePerceptionInput:
        return FramePerceptionInput(frame_id=frame_id, camera_id=camera_id, image_size=frame.shape[:2],
                                    persons=self.persons(frame), machinery=self.machinery(frame),
                                    door_open_score=self.door_open(frame), zones=zones)
