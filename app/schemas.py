from pydantic import BaseModel, Field


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=3000)


class SentimentResponse(BaseModel):
    label: str
    confidence: float


class ChatResponse(BaseModel):
    intent: str
    response: str
    confidence: float
    experiment_variant: str | None = None


class ChatRequest(TextRequest):
    session_id: str | None = Field(default=None, max_length=100)
    variant: str | None = Field(default=None, pattern="^[AB]$")


class ChatFeedback(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    variant: str = Field(pattern="^[AB]$")
    rating: int = Field(ge=1, le=5)
