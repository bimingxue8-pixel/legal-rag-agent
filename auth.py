"""
认证与授权。

- 密码：bcrypt 哈希（加盐），绝不存明文。
- 令牌：JWT（HS256），载荷含 sub(用户 id) / role / exp。
- 依赖：get_current_user（解析 Bearer 并加载用户、校验禁用状态）、
        require_admin（在 get_current_user 基础上校验 role == 'admin'）。
"""
import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

import config as cfg
import db as dbmod
from db import User

security = HTTPBearer(auto_error=False)

# ----------------------------- 密码 -----------------------------
def hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except (ValueError, TypeError):
        return False


# ----------------------------- JWT -----------------------------
def create_token(user: User) -> str:
    payload = {
        "sub": str(user.id),
        "role": user.role,
        "exp": __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
        .timestamp()
        + cfg.JWT_EXPIRE_HOURS * 3600,
    }
    return jwt.encode(payload, cfg.JWT_SECRET, algorithm=cfg.JWT_ALGORITHM)


def decode_token(token: str):
    try:
        return jwt.decode(token, cfg.JWT_SECRET, algorithms=[cfg.JWT_ALGORITHM])
    except jwt.PyJWTError:
        return None


# ----------------------------- 依赖 -----------------------------
def get_current_user(
    creds: HTTPAuthorizationCredentials = Depends(security),
    db=Depends(dbmod.get_db),
) -> User:
    if not creds or not creds.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="未登录或令牌缺失",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload = decode_token(creds.credentials)
    if not payload or "sub" not in payload:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="令牌无效或已过期")
    user = db.query(User).filter(User.id == int(payload["sub"])).first()
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="用户不存在")
    if user.disabled:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="该账号已被禁用")
    return user


def require_admin(user: User = Depends(get_current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="需要管理员权限")
    return user
