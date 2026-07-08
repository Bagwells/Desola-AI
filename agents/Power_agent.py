import requests
from crewai import Agent
from crewai.tools import tool
from typing import Optional
from agents.llm_config import fast_llm
 
 
@tool("NASA POWER Solar Irradiance Tool")
def nasa_power_tool(city: str, lat: float, lon: float) -> str:
    """
    Fetch monthly and annual average Peak Sun Hours (PSH) for a given
    latitude/longitude using the NASA POWER API.
 
    Args:
        city: Human-readable city name for labelling the output.
        lat:  Latitude  (e.g. 6.5244 for Lagos).
        lon:  Longitude (e.g. 3.3792 for Lagos).
 
    Returns:
        Formatted string of monthly PSH values + annual average.
    """
    url = "https://power.larc.nasa.gov/api/temporal/monthly/point"
    params = {
        "parameters":   "ALLSKY_SFC_SW_DWN",   # All-sky surface shortwave downward irradiance
        "community":    "RE",                   # Renewable Energy community
        "longitude":    lon,
        "latitude":     lat,
        "start":        "2014",
        "end":          "2023",
        "format":       "JSON",
    }
 
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
 
        monthly_data: dict = (
            data
            .get("properties", {})
            .get("parameter", {})
            .get("ALLSKY_SFC_SW_DWN", {})
        )
 
        if not monthly_data:
            return f"No irradiance data returned for {city} ({lat}, {lon})."
 
        # Monthly averages across all years (keys like "201401", "201402" …)
        monthly_totals: dict[int, list[float]] = {m: [] for m in range(1, 13)}
        for key, val in monthly_data.items():
            if val != -999.0:                       # NASA uses -999 for missing
                month = int(key[-2:])               # last two chars = month
                monthly_totals[month].append(val)
 
        month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                       "Jul","Aug","Sep","Oct","Nov","Dec"]
        monthly_avgs: list[float] = []
        lines = [f"📍 {city} — Solar Irradiance (kWh/m²/day = Peak Sun Hours)\n"]
 
        for m in range(1, 13):
            vals = monthly_totals[m]
            avg  = round(sum(vals) / len(vals), 2) if vals else 0.0
            monthly_avgs.append(avg)
            lines.append(f"  {month_names[m-1]}: {avg} PSH")
 
        annual_avg = round(sum(monthly_avgs) / 12, 2)
        lines.append(f"\n  📊 Annual Average: {annual_avg} PSH/day")
        lines.append(f"  🌞 Best month:  {month_names[monthly_avgs.index(max(monthly_avgs))]} ({max(monthly_avgs)} PSH)")
        lines.append(f"  🌧️  Worst month: {month_names[monthly_avgs.index(min(monthly_avgs))]} ({min(monthly_avgs)} PSH)")
        lines.append(f"\n  ✅ Recommended design PSH for {city}: {annual_avg} kWh/m²/day")
 
        return "\n".join(lines)
 
    except requests.RequestException as e:
        return f"NASA POWER API request failed: {e}"
    except (KeyError, ValueError) as e:
        return f"Failed to parse NASA POWER response: {e}"
 
 
# ── Nigerian city coordinates lookup ─────────────────────────────────────────
 
NIGERIAN_CITIES: dict[str, tuple[float, float]] = {
    "Lagos":        (6.5244,   3.3792),
    "Abuja":        (9.0579,   7.4951),
    "Akure":        (7.5500,   5.2167),
    "Ado-Ekiti":    (7.6167,   5.2333),
    "Ilorin":       (8.4833,   4.5333),
    "Oyo":          (7.8333,   3.9167),
    "Osogbo":       (7.7787,   4.5466),
    "Ibadan":       (7.3775,   3.9470),
    "Ilesha":       (7.6464,   4.6897),
    "Ijebu-Ode":    (6.8231,   3.9011),
    "Sagamu":       (6.8290,   3.6660),
    "Okitipupa":    (6.7333,   4.7667),
    "Lekki":        (6.4384,   3.5349),
    "Agbowa-Ikosi": (6.5258,   3.7748),
    "Ikeja":        (6.5989,   3.3382),
    "Victoria Island":(6.4490,   3.4185),
    "Epe":          (6.5816,   3.9738),
    "Badagry":      (6.4266,   2.8886),
    "Abeokuta":     (7.1565,   3.3649),
    "Lafia":        (8.0311,   7.9497),
    "Akwa-Ibom":    (4.9521,   7.9128),
    "Awka":         (6.2124,   7.0848),
    "Asaba":        (6.2100,   6.7300),
    "Port Harcourt":(4.8156,   7.0498),
    "Kano":         (12.0022,  8.5920),
    "Enugu":        (6.4584,   7.5464),
    "Kaduna":       (10.5105,  7.4165),
    "Benin City":   (6.3350,   5.6270),
    "Jos":          (9.8965,   8.8583),
    "Owerri":       (5.4836,   7.0341),
    "Calabar":      (4.9517,   8.3220),
    "Uyo":          (5.0377,   7.9128),
    "Maiduguri":    (11.8333,  13.1500),
    "Sokoto":       (13.0622,  5.2339),
    "Bauchi":       (10.3158,  9.8442),
    "Warri":        (5.5167,   5.7500),
}
 
 
@tool("Nigerian City Coordinates Tool")
def city_coordinates_tool(city: str) -> str:
    """
    Returns the latitude and longitude for a Nigerian city.
    Use this before calling the NASA POWER tool.
 
    Args:
        city: Name of the Nigerian city.
 
    Returns:
        Lat/lon string or error message.
    """
    city_clean = city.strip().title()
    coords = NIGERIAN_CITIES.get(city_clean)
    if coords:
        return f"{city_clean}: lat={coords[0]}, lon={coords[1]}"
    # fuzzy fallback
    for name, c in NIGERIAN_CITIES.items():
        if city_clean.lower() in name.lower():
            return f"{name} (matched): lat={c[0]}, lon={c[1]}"
    return (
        f"City '{city}' not found. Available: "
        + ", ".join(NIGERIAN_CITIES.keys())
    )


nasa_power_agent = Agent(
    role="Solar Irradiance Specialist",
    goal=(
        "Fetch accurate, real-world Peak Sun Hours (PSH) data for Nigerian cities "
        "using the NASA POWER satellite dataset. Provide monthly breakdowns and "
        "annual averages to ensure solar systems are correctly sized for local conditions."
    ),
    backstory=(
        "You are a renewable energy data analyst specialising in West African solar "
        "resources. You use NASA's 10-year satellite irradiance dataset to give "
        "installers the most accurate PSH values available — far more reliable than "
        "rule-of-thumb figures. You always report both the annual average and the "
        "worst-month value, because systems must be sized for the lean season."
    ),
    tools=[city_coordinates_tool, nasa_power_tool],
    llm=fast_llm,
    verbose=True,
    allow_delegation=False,
    max_iter=3,
)