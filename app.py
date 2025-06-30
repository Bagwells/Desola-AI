# Standard library imports
import os
import warnings
import logging

# Third-party imports
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from crewai import Agent, Crew, Task, LLM
from dotenv import load_dotenv
from crewai_tools import SerperDevTool, ScrapeWebsiteTool, WebsiteSearchTool

# Configure warnings and logging
warnings.filterwarnings("ignore")

load_dotenv()

# Initialize FastAPI with configuration
app = FastAPI(
    title="Travel & Aviation AI Assistant",
    description="AI assistant specialized in travel, aviation, and tourism with weather capabilities",
    version="1.0.0"
)

# Configure CORS for React frontend
origins = [
    "http://localhost:5173",  # Vite default
    "http://localhost:3000",  # React default
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# from langchain.chains import LLMChain
# from langchain.prompts import PromptTemplate

# Initialize Gemini LLM
google=LLM(
    model="gemini/gemini-1.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# API Models
class QueryRequest(BaseModel):
    query: str
    use_weather: bool = False
    use_tools: bool = True

class QueryResponse(BaseModel):
    response: str
    status: str = "success"
    agent_used: str
    tools_used: bool



# Initialize specialized tools
website_search = WebsiteSearchTool()

bing_search = WebsiteSearchTool(
    website_url="https://www.bing.com/",
    name="BingSearch",
    description="Searches Bing for general information and updates"
)

search_tool = SerperDevTool()


# Initialize weather-specific tools
weather_search = ScrapeWebsiteTool(
    name="WeatherSearch",
    description="Searches for weather information across multiple sources",
    website_url="https://www.google.com/"  # Using Google search as a fallback
)

Foreca_search = ScrapeWebsiteTool(
    name="WeatherSearch",
    description="Searches for weather information across multiple sources",
    website_url="https://www.foreca.com/"  # Using Google search as a fallback
)
Msn_search = ScrapeWebsiteTool(
    name="WeatherSearch",
    description="Searches for weather information across multiple sources",
    website_url="https://www.foreca.com/"  # Using Google search as a fallback
)

news_search = WebsiteSearchTool(
    name="NewsSearch",
    description="Searches for weather news and updates",
    website_url="https://news.google.com/"
)

# Initialize Desola-specific tools
desola_search = WebsiteSearchTool(
    name="DesolaSearch",
    description="Searches Desola Travels website",
    website_url="https://www.desolatravels.com/"
)

# Group tools by function
general_tools = [
    website_search,
    bing_search,
    search_tool
]

weather_tools = [
    weather_search,
    news_search,
    bing_search,  # Using bing_search instance for general web searches
    search_tool,
    Foreca_search,
    Msn_search
]

desola_tools = [
    desola_search
]

# Flatten tools for assistant
all_tools = [
    *general_tools,
    *weather_tools,
    *desola_tools
]

assistant = Agent(
    role="AI Conversation Specialist",
    goal="To provide accurate, helpful, and contextually relevant responses to user queries while maintaining a natural conversational flow",
    llm=google,
    backstory="You are the primary AI assistant with expertise in understanding and responding to diverse user queries. "
    "You excel at analyzing queries and either answering them directly or delegating to specialized agents when appropriate. "
    "You have broad knowledge of general topics, travel, geography, culture, and more. You are responsible for ensuring "
    "the most appropriate agent handles each query, and you provide comprehensive answers for general questions.",
    allow_delegation=True,
    verbose=True,
    tools=all_tools, 
    memory=True, 
    memory_window=10,  
    memory_max_tokens=2048 
)

# weather_agent = Agent(
#     role="Weather Forecast Specialist",
#     goal="To provide accurate and up-to-date weather forecasts and information based on user queries",
#     llm=google,
#     backstory="You are a specialized AI assistant focused on providing accurate weather forecasts and information. "
#     "You use multiple reliable weather sources to cross-reference and validate weather data. "
#     "You focus on extracting specific details like temperature, precipitation, and conditions from trusted weather sources.",
#     allow_delegation=False,
#     tools=weather_tools
# )



# desola_agent = Agent(
#     role="Desola Travels Specialist",
#     goal="To provide accurate information about Desola Travels services and offerings",
#     llm=google,
#     backstory="You are a specialized agent for Desola Travels, with deep knowledge of travel services, "
#     "tour packages, and aviation services. You provide detailed, accurate information about travel options, "
#     "bookings, and related services.",
#     allow_delegation=False,
#     tools=desola_tools
# )

# Tasks configuration
conversation_task = Task(
    description=(
        "Engage with the user's query: '{query}' to provide a comprehensive and informative response. "
        "Handle general queries about travel, aviation, geography and general information. "
        "1. Analyze the user's query to understand the core request and context. "
        "2. Research relevant information using available tools when needed. "
        "3. Generate a clear, concise, and accurate response. "
        "4. Provide examples or additional context when it would be helpful."
        "5. You should be as humane as you can be with your responses"
    ),
    expected_output="A well-crafted response that directly addresses the user's query.",
    agent=assistant
)

weather_task = Task(
    description=(
        "Handle weather-related queries only. '{query}' "
        "1. Analyze if the query is weather-related. "
        "2. If not weather-related, delegate to the appropriate agent. "
        "3. For weather queries, provide accurate forecast and conditions."
    ),
    expected_output="Weather information or delegation to appropriate agent",
    agent=assistant,
    tools=weather_tools
)


desola_task = Task(
    description=(
        "Handle Desola Travels specific queries: '{query}' "
        "1. Analyze if the query is related to Desola Travels services. "
        "2. Provide accurate information about travel services, bookings, and packages. "
        "3. For non-Desola queries, allow other agents to handle them."
    ),
    expected_output="Desola Travels specific information or delegation to appropriate agent",
    agent=assistant,
    tools=desola_tools
)

# Create the crew with the AI Conversation Specialist as the primary agent
assistant_crew = Crew(
    agents=[assistant],
    tasks=[conversation_task],
    verbose=True,
    process_type="sequential"
)

# Execute the task through the crew
# Global variable to store the last response
last_response:str = None


# API Endpoints
@app.post("/api/ask", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    try:
        # Let the AI Conversation Specialist handle delegation through the crew
        result = assistant_crew.kickoff(
            inputs={
                "query": request.query,
            }
        )
        
        # Extract the final answer from the result
        result_str = str(result)
        if "Final Answer:" in result_str:
            response_text = result_str.split("Final Answer:")[1].strip()
        else:
            response_text = result_str.strip()
            
        return QueryResponse(
            response=response_text,
            status="success",
            agent_used="AI Conversation Specialist",
            tools_used=True
        )
    except Exception as e:
        logging.error(f"Error in process_query: {str(e)}")
        return QueryResponse(
            response=f"Error processing user's request. Please try again...",
            status="error",
            agent_used="none",
            tools_used=False
        )

@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "agents": [
            "Travel & Aviation Specialist",
            "Weather Specialist",
            "Desola Travels Specialist"
        ],
        "tools_available": {
            "general": len(general_tools),
            "weather": len(weather_tools),
            "travel": len(desola_tools)
        },
        "crew_ready": True
    }

@app.get("/api/tools")
async def list_tools():
    return {
        "general_tools": [tool.__class__.__name__ for tool in general_tools],
        "weather_tools": [tool.__class__.__name__ for tool in weather_tools],
        "travel_tools": [tool.__class__.__name__ for tool in desola_tools]
    }