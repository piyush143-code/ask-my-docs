from fastapi import FastAPI
from pydantic import BaseModel, Field
from core import answer

app = FastAPI(title="Ask My Docs")

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask(req: AskRequest):
    return answer(req.question)