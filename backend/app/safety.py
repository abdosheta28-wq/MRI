"""Post-hoc input safety gate. It never changes the classifier weights or labels."""
from pathlib import Path
import numpy as np

class SafetyRejected(RuntimeError): pass

class SafetyGate:
    def __init__(self, profile_path: str):
        self.path=Path(profile_path); self.references=None; self.pixel_references=None; self.threshold=None; self.pixel_threshold=None
    def load(self):
        if self.references is not None: return
        if not self.path.exists(): raise SafetyRejected('Safety profile is not installed; analysis is withheld.')
        profile=np.load(self.path)
        self.references=profile['features'].astype(np.float32)
        self.pixel_references=profile['pixel_features'].astype(np.float32)
        self.threshold=float(profile['distance_threshold'])
        self.pixel_threshold=float(profile['pixel_distance_threshold'])
    def pixel_feature(self, image: np.ndarray):
        import cv2
        gray=cv2.cvtColor(image[0].astype(np.uint8),cv2.COLOR_RGB2GRAY)
        small=cv2.resize(gray,(40,40),interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        small=(small-small.mean())/(small.std()+1e-8)
        return small/(np.linalg.norm(small)+1e-8)
    def evaluate(self, feature: np.ndarray, image: np.ndarray):
        self.load()
        feature=feature/(np.linalg.norm(feature)+1e-8)
        # cosine distance to nearest sampled in-distribution training representation
        distance=float(1-np.max(self.references @ feature))
        pixel_distance=float(1-np.max(self.pixel_references @ self.pixel_feature(image)))
        if distance > self.threshold or pixel_distance > self.pixel_threshold:
            raise SafetyRejected('Image is outside the validated training-image profile; no class result was issued.')
        return {'status':'passed','nearest_reference_distance':distance,'pixel_distance':pixel_distance,'threshold':self.threshold,'pixel_threshold':self.pixel_threshold}
