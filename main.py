from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, Field
from core import answer, pool
import os

@asynccontextmanager
async def lifespan(app):
    yield                 # app runs here; code before yield = startup, after = shutdown
    pool.close()          # runs when the server stops (Ctrl+C, or Render redeploying)

app = FastAPI(title="Ask My Docs", lifespan=lifespan)

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask(req: AskRequest):
    return answer(req.question)

@app.get("/version")
def version():
    return {"commit": os.getenv("RENDER_GIT_COMMIT", "local")}