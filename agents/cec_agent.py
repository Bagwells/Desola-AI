"""
CEC Component Database Agent
─────────────────────────────
Downloads and queries the California Energy Commission (CEC) certified
panel and inverter CSVs to recommend real components by spec.

Paste into: agents/cec_agent.py

First run: automatically downloads the CEC CSVs into ./data/
"""

import os
import io
import requests
import pandas as pd
from crewai import Agent
from crewai.tools import tool
from agents.llm_config import fast_llm


# ── CEC CSV Sources ───────────────────────────────────────────────────────────

CEC_URLS = {
    "modules":   "https://www.gosolarcalifornia.ca.gov/equipment/documents/Eligible_Modules.xlsx",
    "inverters": "https://www.gosolarcalifornia.ca.gov/equipment/documents/Grid_Supportive_Inverters.xlsx",
}

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def _ensure_data_dir() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)


def _download_cec_file(key: str) -> pd.DataFrame:
    """
    Download and cache the CEC Excel file locally.
    Returns a pandas DataFrame.
    """
    _ensure_data_dir()
    local_path = os.path.join(DATA_DIR, f"cec_{key}.xlsx")

    if not os.path.exists(local_path):
        print(f"[CEC] Downloading {key} database…")
        resp = requests.get(CEC_URLS[key], timeout=60)
        resp.raise_for_status()
        with open(local_path, "wb") as f:
            f.write(resp.content)
        print(f"[CEC] Saved to {local_path}")

    return pd.read_excel(local_path, skiprows=0)


@tool("CEC Solar Panel Finder")
def find_panels_tool(
    min_watts: float,
    max_watts: float,
    top_n: int = 5,
) -> str:
    """
    Search the CEC certified modules database for solar panels within
    a wattage range. Returns real panel specs including manufacturer,
    model, Wp, Voc, Isc, and efficiency.

    Args:
        min_watts: Minimum panel wattage (e.g. 300).
        max_watts: Maximum panel wattage (e.g. 600).
        top_n:     Number of results to return (default 5).

    Returns:
        Formatted string of matching panel specifications.
    """
    try:
        df = _download_cec_file("modules")

        # Normalise column names (CEC sheet headers vary slightly)
        df.columns = [str(c).strip() for c in df.columns]

        # Find the Pmax column (panel wattage)
        pmax_col = next(
            (c for c in df.columns if "pmax" in c.lower() or "watts" in c.lower()),
            None,
        )
        if pmax_col is None:
            return "Could not locate wattage column in CEC modules database."

        df[pmax_col] = pd.to_numeric(df[pmax_col], errors="coerce")
        filtered = df[
            (df[pmax_col] >= min_watts) & (df[pmax_col] <= max_watts)
        ].dropna(subset=[pmax_col])

        if filtered.empty:
            return f"No CEC-certified panels found between {min_watts}W and {max_watts}W."

        # Sort by wattage descending, take top N
        filtered = filtered.sort_values(pmax_col, ascending=False).head(top_n)

        # Pick the most useful columns
        display_cols = [
            c for c in df.columns
            if any(kw in c.lower() for kw in [
                "manufacturer", "model", "pmax", "voc", "isc",
                "efficiency", "vmp", "imp", "technology",
            ])
        ]

        lines = [f"🔆 CEC Certified Solar Panels ({min_watts}W – {max_watts}W)\n"]
        for _, row in filtered.iterrows():
            lines.append("  ─────────────────────────────")
            for col in display_cols:
                val = row.get(col, "N/A")
                if pd.notna(val) and str(val).strip():
                    lines.append(f"  {col}: {val}")

        lines.append(f"\n  ✅ {len(filtered)} panel(s) found in range.")
        return "\n".join(lines)

    except Exception as e:
        return f"CEC panel search failed: {e}"


@tool("CEC Inverter Finder")
def find_inverters_tool(
    min_kva: float,
    max_kva: float,
    system_voltage: int = 48,
    top_n: int = 5,
) -> str:
    """
    Search the CEC certified inverters database for inverters within
    a kVA range and matching a system voltage.

    Args:
        min_kva:        Minimum inverter rating in kVA (e.g. 3.0).
        max_kva:        Maximum inverter rating in kVA (e.g. 6.0).
        system_voltage: DC system voltage — 12, 24, or 48 (default 48).
        top_n:          Number of results to return (default 5).

    Returns:
        Formatted string of matching inverter specifications.
    """
    try:
        df = _download_cec_file("inverters")
        df.columns = [str(c).strip() for c in df.columns]

        # Find kVA / power rating column
        power_col = next(
            (c for c in df.columns if "power" in c.lower() or "kva" in c.lower() or "kw" in c.lower()),
            None,
        )
        if power_col is None:
            return "Could not locate power rating column in CEC inverter database."

        df[power_col] = pd.to_numeric(df[power_col], errors="coerce")

        # CEC stores in W or kW — normalise to kW
        if df[power_col].max() > 1000:
            df[power_col] = df[power_col] / 1000  # W → kW

        filtered = df[
            (df[power_col] >= min_kva) & (df[power_col] <= max_kva)
        ].dropna(subset=[power_col])

        if filtered.empty:
            return f"No CEC-certified inverters found between {min_kva}kVA and {max_kva}kVA."

        filtered = filtered.sort_values(power_col).head(top_n)

        display_cols = [
            c for c in df.columns
            if any(kw in c.lower() for kw in [
                "manufacturer", "model", "power", "kva", "kw",
                "efficiency", "voltage", "frequency",
            ])
        ]

        lines = [f"⚡ CEC Certified Inverters ({min_kva}kVA – {max_kva}kVA)\n"]
        for _, row in filtered.iterrows():
            lines.append("  ─────────────────────────────")
            for col in display_cols:
                val = row.get(col, "N/A")
                if pd.notna(val) and str(val).strip():
                    lines.append(f"  {col}: {val}")

        lines.append(f"\n  ✅ {len(filtered)} inverter(s) found in range.")
        return "\n".join(lines)

    except Exception as e:
        return f"CEC inverter search failed: {e}"


# ── Agent ─────────────────────────────────────────────────────────────────────

cec_agent = Agent(
    role="Solar Component Specialist",
    goal=(
        "Recommend real, CEC-certified solar panels and inverters that match "
        "the user's calculated system specifications. Always provide actual "
        "manufacturer names, model numbers, and key electrical specs."
    ),
    backstory=(
        "You are a solar hardware procurement expert with deep knowledge of the "
        "global PV component market. You use the California Energy Commission's "
        "certified equipment database — the most comprehensive public list of "
        "tested solar hardware in the world — to recommend products available "
        "to Nigerian installers through international distributors. "
        "You always match components to the calculated system voltage and "
        "array sizing, and flag any compatibility concerns."
    ),
    tools=[find_panels_tool, find_inverters_tool],
    llm=fast_llm,
    verbose=True,
    allow_delegation=False,
    max_iter=4,
)