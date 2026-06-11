from fastapi import APIRouter, Depends, Request

from backend.core.auth import require_api_key
from backend.schemas.rag import RagSummarizeRequest, RagSummarizeResponse
from backend.services.rag_service import summarize
from backend.core.rate_limit import limiter


router = APIRouter(prefix="/v1/rag", tags=["rag"])


@router.post("/summarize", response_model=RagSummarizeResponse, dependencies=[Depends(require_api_key)])
@limiter.limit("30/minute")
def rag_summarize(request: Request, req: RagSummarizeRequest):
    return RagSummarizeResponse(answer=summarize(req.query))

