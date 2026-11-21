from pathlib import Path
import uuid
from fastapi import UploadFile, HTTPException
from .config import settings
class PrivateStorage:
    def __init__(self): self.root=Path(settings.storage_path); self.root.mkdir(parents=True,exist_ok=True)
    async def save_upload(self, upload:UploadFile):
        allowed={'image/jpeg'}
        if upload.content_type not in allowed: raise HTTPException(415,'Safety Gate accepts validated JPEG MRI slices only.')
        data=await upload.read()
        if not data or len(data)>settings.max_upload_mb*1024*1024: raise HTTPException(413,'Invalid or oversized file')
        key=f'{uuid.uuid4()}{Path(upload.filename or "scan").suffix.lower()}'
        (self.root/key).write_bytes(data); return key
    def path(self,key):
        p=(self.root/key).resolve()
        if self.root.resolve() not in p.parents: raise ValueError('Invalid storage key')
        return p
storage=PrivateStorage()
