"""HTTP API and the small web page. Run: uvicorn compliance_rag.api:app"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .access import UserStore
from .config import Settings
from .models import Answer, User
from .pipeline import CompliancePipeline

PAGE = Path(__file__).parent / "static" / "index.html"


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


def current_user(request: Request, x_api_key: Annotated[str, Header()] = "") -> User:
    user = request.app.state.users.authenticate(x_api_key)
    if user is None:
        raise HTTPException(401, "missing or unknown API key")
    return user


def auditor(user: Annotated[User, Depends(current_user)]) -> User:
    if not user.can_read_audit:
        raise HTTPException(403, "your role cannot read the audit log")
    return user


def create_app(settings: Settings | None = None, generator=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg = settings or Settings.from_env()
        app.state.users = UserStore(cfg.users_file)
        app.state.pipeline = CompliancePipeline(cfg, generator)
        yield

    app = FastAPI(title="Compliance RAG", version="0.1.0", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(PAGE)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/ask")
    def ask(body: Question, request: Request, user: Annotated[User, Depends(current_user)]) -> Answer:
        return request.app.state.pipeline.ask(body.question, user)

    @app.get("/audit")
    def audit(
        request: Request,
        user: Annotated[User, Depends(auditor)],
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ):
        log = request.app.state.pipeline.audit
        valid, message = log.verify()
        return {"valid": valid, "message": message, "entries": log.read(limit)[::-1]}

    return app


app = create_app()
