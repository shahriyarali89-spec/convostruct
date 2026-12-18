
import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from pathlib import Path

from generation.generator import answer_question

PROJECT_DIR = Path(__file__).resolve().parent
# Change this line if your conversation file is stored somewhere else
SOURCE_FILE = PROJECT_DIR / "data" / "conversation_30_days.txt"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ConvoStruct API",
    description="Ask questions about project conversations using RAG",
    version="1.0.0",
)

# Serve CSS and JavaScript from the static directory.
app.mount(
    "/static",
    StaticFiles(directory=PROJECT_DIR / "static"),
    name="static",
)

# Render HTML pages from the templates directory.
templates = Jinja2Templates(directory=PROJECT_DIR / "templates")


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Question about project conversations",
    )


class AnswerResponse(BaseModel):
    question: str
    answer: str


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/ask", response_model=AnswerResponse)
def ask_question(payload: QuestionRequest):
    question = payload.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Please enter a question.",
        )

    try:
        logger.info("Received question: %s", question)

        # Call the existing RAG generation pipeline.
        answer = answer_question(question)

        if not isinstance(answer, str) or not answer.strip():
            raise HTTPException(
                status_code=502,
                detail="The generation pipeline returned no answer.",
            )

        return AnswerResponse(
            question=question,
            answer=answer.strip(),
        )

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Failed to answer the question")

        error = str(exc)

        if "503" in error or "UNAVAILABLE" in error:
            raise HTTPException(
                status_code=503,
                detail="The model is busy right now. Wait a moment, then ask again.",
            ) from exc

        if "429" in error or "RESOURCE_EXHAUSTED" in error:
            raise HTTPException(
                status_code=429,
                detail="The API rate limit was reached. Wait a minute, then ask again.",
            ) from exc

        raise HTTPException(
            status_code=500,
            detail="Answer generation failed. Check the backend logs.",
        ) from exc


@app.get("/api/source")
def get_source():
    if not SOURCE_FILE.is_file():
        raise HTTPException(
            status_code=404,
            detail="The original conversation file was not found.",
        )

    content = SOURCE_FILE.read_text(encoding="utf-8")

    return {
        "filename": SOURCE_FILE.name,
        "size_bytes": SOURCE_FILE.stat().st_size,
        "content": content,
    }
