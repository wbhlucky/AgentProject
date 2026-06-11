from fastapi import APIRouter, Depends, Request

from backend.core.auth import require_api_key
from backend.core.rate_limit import limiter
from backend.schemas.knowledge import KnowledgeIngestResponse
from backend.services.knowledge_service import ingest


router = APIRouter(prefix="/v1/knowledge", tags=["knowledge"])


@router.post("/ingest", response_model=KnowledgeIngestResponse, dependencies=[Depends(require_api_key)])
@limiter.limit("5/minute")
def knowledge_ingest(request: Request):
    return ingest()