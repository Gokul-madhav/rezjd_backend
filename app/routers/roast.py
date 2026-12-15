import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException

from app import config
from app.ai.engine import AITaskDisabled
from app.ai_access import limit_reached
from app.deps import get_store_dep
from app.models import RoastRequest, RoastResponse
from app.rate_limit import public_daily_limit, public_rate_limit
from app.services.gpt_service import generate_roast
from app.services.store import AppStore, UsageLimitReached

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/roast", tags=["roast"])

_roast_rate_limit = public_rate_limit("roast", config.RATE_LIMIT_ROAST_PER_MINUTE)
_roast_daily_limit = public_daily_limit("roast", config.ROAST_DAILY_PER_VISITOR)


@router.post(
    "/",
    response_model=RoastResponse,
    dependencies=[Depends(_roast_rate_limit), Depends(_roast_daily_limit)],
)
async def roast(payload: RoastRequest, store: AppStore = Depends(get_store_dep)):
    """
    Resume Roast — a free, non-billable critique in one of three tones.

    Unlike /analyze this does not require auth or spend a credit: it is a
    standalone, shareable feature, not part of the paid tailoring flow.  Daily
    limits per visitor and for the whole site keep its cost bounded.
    """
    if not payload.resume_text.strip():
        raise HTTPException(status_code=400, detail="resume_text is empty.")
    try:
        await asyncio.to_thread(store.use_public_roast)
    except UsageLimitReached as exc:
        raise limit_reached(exc) from exc

    try:
        return await asyncio.to_thread(generate_roast, payload.resume_text, payload.mode)
    except HTTPException:
        raise
    except AITaskDisabled:
        raise HTTPException(status_code=404, detail="Resume Roast is currently unavailable.")
    except Exception:
        logger.exception("Roast generation failed")
        raise HTTPException(
            status_code=502,
            detail="The roast service is temporarily unavailable. Please try again.",
        )
