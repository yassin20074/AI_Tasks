from fastapi import APIRouter

from schemas.chat import ChatRequest

from services.llm_service import generate_answer

router = APIRouter()

@router.post("/chat")

def chat(request:ChatRequest):

    answer = generate_answer(

        request.message

    )

    return {

        "response":answer

    }