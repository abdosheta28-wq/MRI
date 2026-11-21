"""Isolated inference adapter preserving the notebook's input/model contract."""
from pathlib import Path
from datetime import datetime
import io, numpy as np
from PIL import Image
from .config import settings
from .safety import SafetyGate, SafetyRejected
CLASSES=['glioma','meningioma','notumor','pituitary']
class InferenceUnavailable(RuntimeError): pass
class MRIClassifier:
    def __init__(self): self.model=None; self.error=None; self.feature_model=None; self.safety=SafetyGate(settings.safety_profile_path)
    def load(self):
        if self.model is not None: return
        path=Path(settings.model_path)
        if not path.exists(): self.error=f'Model weights unavailable at {path}'; return
        try:
            import tensorflow as tf
            self.tf=tf; self.model=tf.keras.models.load_model(path,compile=False)
            self.feature_model=tf.keras.Model(self.model.inputs,self.model.get_layer('global_max_pooling2d').output)
        except Exception as exc: self.error=f'Model failed to load: {exc}'
    @property
    def ready(self): self.load(); return self.model is not None
    def _image(self, raw):
        """Mirror the notebook: BGR threshold/contour crop, then 240x240 RGB.

        The training notebook crops the largest thresholded brain contour before
        writing every train/test image. Its generators apply no rescaling.
        """
        import cv2
        rgb = np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        threshold = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 45, 255, cv2.THRESH_BINARY)[1]
        threshold = cv2.erode(threshold, None, iterations=2)
        threshold = cv2.dilate(threshold, None, iterations=2)
        contours = cv2.findContours(threshold.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contours = contours[0] if len(contours) == 2 else contours[1]
        if contours:
            contour = max(contours, key=cv2.contourArea)
            x, y, width, height = cv2.boundingRect(contour)
            if width > 1 and height > 1: bgr = bgr[y:y+height, x:x+width]
        bgr = cv2.resize(bgr, (240, 240))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return np.expand_dims(rgb.astype(np.float32), 0)
    def analyze(self, raw):
        if not self.ready: raise InferenceUnavailable(self.error or 'Model not loaded')
        # Training/test files supplied with the model are JPEG slices. Reject
        # encodings not validated against that input contract.
        source=Image.open(io.BytesIO(raw))
        if source.format != 'JPEG':
            raise SafetyRejected('Only validated JPEG MRI slices are accepted; this image encoding is withheld from classification.')
        width,height=source.size
        if min(width,height)<96 or max(width,height)/min(width,height)>2.0:
            raise SafetyRejected('Image geometry is outside the validated MRI input range; no class result was issued.')
        image=self._image(raw)
        feature=self.feature_model.predict(image,verbose=0)[0]
        safety=self.safety.evaluate(feature, image)
        pred=self.model.predict(image,verbose=0)[0]; idx=int(np.argmax(pred))
        heatmap=self.gradcam(image, idx)
        return {'label':CLASSES[idx],'class_index':idx,'confidence':float(pred[idx]),'probabilities':{CLASSES[i]:float(v) for i,v in enumerate(pred)},'input_contract':'brain-contour crop then RGB 240x240; preserved from notebook','safety_gate':safety}, heatmap
    def gradcam(self, image, index):
        tf=self.tf
        # The supplied notebook selects the last top-level Conv2D layer.
        layer=next(x for x in self.model.layers[::-1] if isinstance(x,tf.keras.layers.Conv2D))
        grad_model=tf.keras.Model([self.model.inputs],[layer.output,self.model.output])
        with tf.GradientTape() as tape:
            conv,pred=grad_model(image); loss=pred[:,index]
        grads=tape.gradient(loss,conv)[0]; weights=tf.reduce_mean(grads,axis=(0,1)); cam=tf.reduce_sum(conv[0]*weights,axis=-1).numpy()
        cam=np.maximum(cam,0); return cam/(cam.max()+1e-8)
classifier=MRIClassifier()
