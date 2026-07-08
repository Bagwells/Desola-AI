import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
 
load_dotenv()
 
from crew import run_solar_crew
 
app = FastAPI(
    title="Alchemist Solar AI",
    description="CrewAI-powered solar assistant backend",
    version="1.0.0",
)
 
# Allow requests from your Next.js dev server and production domain
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        os.getenv("NEXT_PUBLIC_APP_URL", "https://alc-solar.vercel.app",),
    ],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)
 
 
 
class ChatMessage(BaseModel):   
    role:    str   # "user" | "assistant"
    content: str
 
 
class ChatRequest(BaseModel):
    messages:      list[ChatMessage]
    systemContext: str
    city:          str 
 
 
class ChatResponse(BaseModel):
    reply: str
 
 
@app.get("/health")
def health():
    return {"status": "ok", "service": "Alchemist Solar AI"}
 
 
@app.post("/agent/chat", response_model=ChatResponse)
async def agent_chat(req: ChatRequest):
    
    user_messages = [m for m in req.messages if m.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="No user message found.")
 
    latest_query = user_messages[-1].content
 
    try:
        reply = run_solar_crew(
            query=latest_query,
            system_context=req.systemContext,
            city=req.city,
        )
        return ChatResponse(reply=reply)
 
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"CrewAI pipeline error: {str(e)}"
        )
 
 
@app.post("/agent/rebuild-index")
async def rebuild_index(secret: str):
    """
    Trigger a fresh scrape and re-embedding of PVEducation.org.
    Protect with a secret token in production.
    """
    if secret != os.getenv("REBUILD_SECRET", "alchemist-rebuild"):
        raise HTTPException(status_code=403, detail="Invalid secret.")
 
    from agents.pveducation_agent import build_index
    try:
        _, chunks, _ = build_index(force_rebuild=True)
        return {"status": "rebuilt", "chunks": len(chunks)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))