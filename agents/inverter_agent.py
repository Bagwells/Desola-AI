import os
import io
import requests
import pandas as pd
from crewai import Agent
from crewai.tools import tool
from agents.llm_config import fast_llm
 
 
# ── CEC CSV Sources ───────────────────────────────────────────────────────────
 
SOURCES = {
    "nigerian_products": "https://www.solarfirst.com.ng/product-category/solar-panels/",
    "gogla_market":      "https://www.gogla.org/data-and-insights/gogla-sales-data/",
}

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

def _ensure_data_dir() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)


def _scrape_nigerian_products(category: str = "panels") -> list[dict]:
    """
    Scrapes solarfirst.com.ng for locally stocked
    panels/inverters with naira pricing.
    Returns list of { name, price_ngn, specs, url }
    """
    url = SOURCES["nigerian_products"]

def _fetch_gogla_data() -> dict:
    """
    Fetches GOGLA off-grid solar market report data
    for West/East/Southern Africa context.
    Returns market stats, popular product tiers, adoption rates.
    """
    url = SOURCES["gogla_market"]
 
 
# ── Tools ─────────────────────────────────────────────────────────────────────
 
@tool("Nigerian Solar Product Finder")
def find_nigerian_products_tool(
    product_type: str,    # "panels" | "inverters" | "batteries"
    min_watts: float,
    max_watts: float,
) -> str:
    """
    Search solarfirst.com.ng for locally stocked Nigerian
    solar products with real naira pricing.
    """

@tool("Pan-African Solar Market Data")
def gogla_market_tool(
    region: str,   # "West Africa" | "East Africa" | "Southern Africa"
) -> str:
    """
    Fetch GOGLA off-grid solar market data for the
    specified African region — adoption rates, product
    quality tiers, market size, popular wattage ranges.
    """

inverter_agent = Agent(
    role="Solar Component Specialist",
    goal=(
        "Recommend real, solar panels and inverters that matches the user's "
        "calculated system specifications. Always provide actual manufacturer "
        "names, model numbers, and key electrical specs."
    ),
    backstory=(
        "You are a solar hardware procurement expert with deep knowledge of the "
        "global PV component market. You use the  "
        "to recommend products available "
        "to Nigerian installers through local and international suppliers only when they indicate they are an installer."
        "You always match components to the calculated system voltage and "
        "array sizing, and flag any compatibility concerns."
    ),
    tools=[find_nigerian_products_tool, gogla_market_tool],
    llm=fast_llm,
    verbose=True,
    allow_delegation=False,
    max_iter=4,
)
 



