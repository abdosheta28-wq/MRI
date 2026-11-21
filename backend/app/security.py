from datetime import datetime, timedelta, timezone
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from passlib.context import CryptContext
from sqlalchemy.orm import Session
from .config import settings
from .db import get_db
from .models import User
pwd = CryptContext(schemes=['bcrypt'], deprecated='auto'); bearer=HTTPBearer()
def hash_password(value): return pwd.hash(value)
def verify_password(value, hashed): return pwd.verify(value, hashed)
def token_for(user): return jwt.encode({'sub':user.id,'role':user.role,'exp':datetime.now(timezone.utc)+timedelta(minutes=settings.jwt_expire_minutes)},settings.jwt_secret,algorithm='HS256')
def current_user(c: HTTPAuthorizationCredentials=Depends(bearer), db:Session=Depends(get_db)):
    try: payload=jwt.decode(c.credentials,settings.jwt_secret,algorithms=['HS256']); user=db.get(User,payload['sub'])
    except Exception: user=None
    if not user or not user.active: raise HTTPException(status_code=401,detail='Invalid authentication')
    return user
def require(*roles):
    def check(user=Depends(current_user)):
        if user.role not in roles: raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,detail='Insufficient role')
        return user
    return check
