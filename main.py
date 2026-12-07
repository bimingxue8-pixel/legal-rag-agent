"""
FastAPI 入口。

端点：
  # 公开
  GET  /api/health                      健康检查（含 mock 标记）
  POST /api/auth/register               自助注册（普通用户，受 OPEN_REGISTER 控制）
  POST /api/auth/login                  登录，返回 JWT
  # 需登录
  GET  /api/auth/me                     当前用户
  POST /api/chat                        SSE 流式问答  body: {session_id, message}
  GET  /api/sessions                     当前用户自己的会话列表
  GET  /api/sessions/{id}                某会话历史（仅限本人）
  DELETE /api/sessions/{id}              删除会话（仅限本人）
  POST /api/sessions/{id}/clear          清空会话记忆（仅限本人）
  PATCH /api/sessions/{id}               重命名（仅限本人）
  POST /api/feedback                     反馈落库
  # 仅管理员
  GET  /api/admin/users                  用户列表（不含历史）
  POST /api/admin/users                  新建用户（可指定角色）
  PATCH /api/admin/users/{uid}           改角色 / 禁用 / 改密码
  DELETE /api/admin/users/{uid}          删除用户（级联删除其会话与历史）

多租户隔离要点：
  - list_sessions / get_history / 删除 / 清空 / 重排 全部按 owner_id 过滤；
  - 即使管理员，也无法读取或操作其他用户的会话历史（管理员只管理学账号本身）；
  - RAG 记忆键为 '{owner_id}:{session_id}'，彻底避免跨用户串话。

运行：
  cd backend
  pip install -r requirements.txt
  # 演示（无需模型）：  MOCK_MODE=true uvicorn main:app --reload --port 8000
  # 真实链路：          MOCK_MODE=false uvicorn main:app --reload --port 8000
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

import config as cfg
import db as dbmod
from db import User, ConversationSession
import legal_service as svc
import legal_tools
from auth import (
    get_current_user, require_admin, create_token,
    hash_password, verify_password,
)
from feedback_store import FeedbackStore

# 启动时建库、建表、种子管理员
dbmod.init_db()

@asynccontextmanager
async def _lifespan(app: FastAPI):
    """真实模式下后台预热 RAG 链路，把约 20s 的模型加载从首次提问挪到启动阶段。

    get_pipeline() 带锁，预热期间到达的请求会等锁后直接复用，不会重复加载。
    """
    # prewarm_pipeline() 内部只投递任务到 RAG 专用线程，本身立即返回
    svc.prewarm_pipeline()
    yield


app = FastAPI(title="劳动法知识库 API", version="1.1.0", lifespan=_lifespan)

# 允许前端（不同端口）跨域调用；开发期可放宽，生产请改为具体域名
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

fb = FeedbackStore(cfg.FEEDBACK_DB_PATH)


# ----------------------------- 请求体 -----------------------------
class RegisterIn(BaseModel):
    username: str
    password: str
    email: str | None = None


class LoginIn(BaseModel):
    username: str
    password: str


class CreateUserIn(BaseModel):
    username: str
    password: str
    role: str = "user"
    email: str | None = None


class UpdateUserIn(BaseModel):
    role: str | None = None
    disabled: bool | None = None
    password: str | None = None


class ToolCallIn(BaseModel):
    name: str
    params: dict = {}


# ----------------------------- 公开接口 -----------------------------
@app.get("/api/health")
def health():
    return {"status": "ok", "mock": cfg.MOCK_MODE, "time": svc._now_iso()}


@app.post("/api/auth/register")
def register(body: RegisterIn, db=Depends(dbmod.get_db)):
    if not cfg.OPEN_REGISTER:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="当前已关闭自助注册，请联系管理员")
    username = body.username.strip()
    if len(username) < 2 or len(body.password) < 6:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="用户名至少 2 位、密码至少 6 位")
    if db.query(User).filter(User.username == username).first():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="该用户名已被占用")
    user = User(
        username=username,
        email=body.email,
        password_hash=hash_password(body.password),
        role="user",
        disabled=False,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return {"id": user.id, "username": user.username, "role": user.role}


@app.post("/api/auth/login")
def login(body: LoginIn, db=Depends(dbmod.get_db)):
    user = db.query(User).filter(User.username == body.username.strip()).first()
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="用户名或密码错误")
    if user.disabled:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="该账号已被禁用")
    return {
        "access_token": create_token(user),
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "username": user.username,
            "role": user.role,
            "email": user.email,
        },
    }


# ----------------------------- 需登录：当前用户 -----------------------------
@app.get("/api/auth/me")
def me(user: User = Depends(get_current_user)):
    return {
        "id": user.id,
        "username": user.username,
        "role": user.role,
        "email": user.email,
        "disabled": user.disabled,
    }


# ----------------------------- 需登录：问答 / 会话 -----------------------------
@app.post("/api/chat")
async def chat(req: dict, user: User = Depends(get_current_user)):
    # 手动解析，保持与原实现一致的字段处理
    session_id = (req.get("session_id") or "").strip() or None
    message = (req.get("message") or "").strip()
    if not message:
        return JSONResponse(status_code=400, content={"error": "消息不能为空"})
    if not session_id:
        import uuid
        session_id = str(uuid.uuid4())
    return StreamingResponse(
        svc.chat_stream(session_id, message, user.id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Session-Id": session_id,
        },
    )


@app.get("/api/sessions")
def list_sessions(user: User = Depends(get_current_user)):
    return {"sessions": svc.list_sessions(user.id)}


@app.get("/api/sessions/{sid}")
def get_session(sid: str, user: User = Depends(get_current_user)):
    # 非本人 → svc 内部抛 403
    return {"id": sid, "messages": svc.get_history(sid, user.id)}


@app.delete("/api/sessions/{sid}")
def delete_session(sid: str, user: User = Depends(get_current_user)):
    svc.delete_session(sid, user.id)
    return {"ok": True}


@app.post("/api/sessions/{sid}/clear")
def clear_session(sid: str, user: User = Depends(get_current_user)):
    svc.clear_session(sid, user.id)
    return {"ok": True}


@app.patch("/api/sessions/{sid}")
async def rename_session(sid: str, req: dict, user: User = Depends(get_current_user)):
    title = (req.get("title") or "").strip()
    if not title:
        return JSONResponse(status_code=400, content={"error": "标题不能为空"})
    svc.rename_session(sid, title, user.id)
    return {"ok": True}


@app.post("/api/feedback")
async def feedback(req: dict, user: User = Depends(get_current_user)):
    fb.add(req)
    return {"ok": True}


# ----------------------------- 需登录：三个计算 / 查询工具 -----------------------------
@app.get("/api/tools")
def list_tools(user: User = Depends(get_current_user)):
    """返回工具元信息（标签、描述、表单字段配置），供前端动态渲染工具箱。"""
    return {"tools": legal_tools.TOOL_META}


@app.post("/api/tool")
def call_tool(body: ToolCallIn, user: User = Depends(get_current_user)):
    """直接执行某个确定性工具（无需 LLM，mock / 真实模式均可）。"""
    fn = legal_tools.TOOL_FUNCS.get(body.name)
    if not fn:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="未知工具")
    meta = legal_tools.TOOL_META.get(body.name, {})
    params = body.params or {}
    casted = {}
    for pname, pconf in meta.get("params", {}).items():
        val = params.get(pname)
        if val is None or val == "":
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": f"缺少参数：{pconf.get('label', pname)}"},
            )
        if pconf.get("type") == "number":
            try:
                val = float(val)
            except (ValueError, TypeError):
                return JSONResponse(
                    status_code=400,
                    content={"ok": False, "error": f"{pconf.get('label', pname)} 必须是数字"},
                )
        casted[pname] = val
    try:
        result = fn(**casted)
    except Exception as e:  # noqa: BLE001
        return JSONResponse(status_code=400, content={"ok": False, "error": str(e)})
    return {"ok": True, "name": body.name, "result": result}


# ----------------------------- 仅管理员：用户管理（不含历史） -----------------------------
@app.get("/api/admin/users")
def admin_list_users(admin: User = Depends(require_admin), db=Depends(dbmod.get_db)):
    rows = db.query(
        User.id, User.username, User.email, User.role, User.disabled, User.created_at,
    ).all()
    out = []
    for r in rows:
        uid = r[0]
        count = db.query(ConversationSession).filter(
            ConversationSession.owner_id == uid).count()
        out.append({
            "id": uid,
            "username": r[1],
            "email": r[2],
            "role": r[3],
            "disabled": r[4],
            "created_at": r[5].isoformat() if r[5] else "",
            "session_count": count,  # 仅数量，绝不包含历史内容
        })
    return {"users": out}


@app.post("/api/admin/users")
def admin_create_user(body: CreateUserIn, admin: User = Depends(require_admin), db=Depends(dbmod.get_db)):
    username = body.username.strip()
    if len(username) < 2 or len(body.password) < 6:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="用户名至少 2 位、密码至少 6 位")
    if body.role not in ("admin", "user"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="role 仅支持 admin / user")
    if db.query(User).filter(User.username == username).first():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="该用户名已被占用")
    user = User(
        username=username,
        email=body.email,
        password_hash=hash_password(body.password),
        role=body.role,
        disabled=False,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return {"id": user.id, "username": user.username, "role": user.role}


@app.patch("/api/admin/users/{uid}")
def admin_update_user(uid: int, body: UpdateUserIn, admin: User = Depends(require_admin), db=Depends(dbmod.get_db)):
    target = db.get(User, uid)
    if not target:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="用户不存在")
    if body.role is not None:
        if body.role not in ("admin", "user"):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="role 仅支持 admin / user")
        # 不允许把唯一的管理员降为普通用户
        if target.role == "admin" and body.role == "user":
            admin_count = db.query(User).filter(User.role == "admin").count()
            if admin_count <= 1:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="至少保留一名管理员")
        target.role = body.role
    if body.disabled is not None:
        if body.disabled and target.role == "admin":
            admin_count = db.query(User).filter(User.role == "admin", User.disabled == False).count()  # noqa: E712
            if admin_count <= 1:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="至少保留一名启用状态的管理员")
        target.disabled = body.disabled
    if body.password:
        if len(body.password) < 6:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="密码至少 6 位")
        target.password_hash = hash_password(body.password)
    db.commit()
    return {"ok": True}


@app.delete("/api/admin/users/{uid}")
def admin_delete_user(uid: int, admin: User = Depends(require_admin), db=Depends(dbmod.get_db)):
    target = db.get(User, uid)
    if not target:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="用户不存在")
    if target.id == admin.id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="不能删除当前登录的账号")
    if target.role == "admin":
        admin_count = db.query(User).filter(User.role == "admin").count()
        if admin_count <= 1:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="至少保留一名管理员")
    db.delete(target)  # 级联删除其会话与历史
    db.commit()
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=cfg.HOST, port=cfg.PORT)
