"""Network-isolated TensorFlow inference process; never exposed through the public proxy."""
import base64
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .inference import classifier, InferenceUnavailable
from .safety import SafetyRejected
app=FastAPI(title='NEUROSCAN internal inference')
class InferenceRequest(BaseModel): image_base64:str
@app.get('/health')
def health(): return {'ready':classifier.ready,'error':classifier.error}
@app.post('/infer')
def infer(request:InferenceRequest):
    try:
        raw=base64.b64decode(request.image_base64,validate=True)
        result,_=classifier.analyze(raw)
        return {'result':result,'model_version':'notebook-efficientnetb1-240'}
    except InferenceUnavailable as e: raise HTTPException(503,str(e))
    except SafetyRejected as e: raise HTTPException(422,{'code':'safety_gate_withheld','message':str(e)})
    except Exception: raise HTTPException(422,'Image could not be analyzed')
