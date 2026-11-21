import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException

from app import config
from app.ai.engine import AITaskDisabled
from app.models import RoastRequest, RoastResponse
from app.rate_limit import public_rate_limit
from app.services.gpt_service import generate_roast

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/roast", tags=["roast"])

_roast_rate_limit = public_rate_limit("roast", config.RATE_LIMIT_ROAST_PER_MINUTE)


@router.post("/", response_model=RoastResponse, dependencies=[Depends(_roast_rate_limit)])
async def roast(payload: RoastRequest):
    """
    Resume Roast — a free, non-billable critique in one of three tones.

    Unlike /analyze this does not require auth or spend a credit: it is a
    standalone, shareable feature, not part of the paid tailoring flow.
    """
    if not payload.resume_text.strip():
        raise HTTPException(status_code=400, detail="resume_text is empty.")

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
