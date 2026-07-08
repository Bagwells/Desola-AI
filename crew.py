from crewai import Crew, Task, Process
from agents.Power_agent       import nasa_power_agent
from agents.inverter_agent    import inverter_agent
from agents.pveducation_agent import pveducation_agent
from agents.cec_agent         import cec_agent
from agents.assistant_agent   import assistant_agent

# LLM routing + fallback lives in agents/llm_config.py

_IRRADIANCE_KEYWORDS = (
    "peak sun", "psh", "sun hour", "sun hours", "irradiance", "sunlight",
    "how much sun", "solar resource", "sunshine", "lean season",
)
_PRODUCT_KEYWORDS = (
    "recommend", "panel", "panels", "inverter", "inverters", "size", "sizing",
    "how many", "kit", "buy", "price", "watt", "watts", "kwh", "battery",
    "brand", "model", "cec", "certified", "equipment", "component",
)
_THEORY_KEYWORDS = (
    "what is", "what's", "what are", "explain", "difference", " vs ", " versus ",
    "how does", "how do", "why ", "meaning of", "mppt", "pwm", "dod", "voc",
    "isc", "efficiency", "charge controller", "hybrid", "grid-tie", "off-grid",
)


def _has_system_calc(system_context: str) -> bool:
    ctx = system_context.strip().lower()
    if not ctx:
        return False
    return "has not run a solar calculation" not in ctx


def _classify_request(query: str, system_context: str) -> str:
    """
    Pick the best pipeline for this request.

    Returns one of: theory | irradiance | products | full
    """
    q = query.lower()
    has_calc = _has_system_calc(system_context)

    wants_irradiance = any(w in q for w in _IRRADIANCE_KEYWORDS)
    wants_products = any(w in q for w in _PRODUCT_KEYWORDS)
    wants_theory = any(w in q for w in _THEORY_KEYWORDS)

    if wants_products:
        return "products"
    if wants_irradiance:
        return "irradiance"
    if wants_theory:
        return "theory"
    if has_calc:
        return "full"
    return "theory"


def _task_knowledge(query: str, system_context: str) -> Task:
    """Research task — gathers theory; assistant writes the final reply."""
    return Task(
        description=(
            f"The user asked: '{query}'\n\n"
            f"Their system context: {system_context}\n\n"
            "Search the PVEducation.org knowledge base for content relevant to this question. "
            "Return key facts, definitions, and explanations — not a polished user-facing answer."
        ),
        expected_output=(
            "A concise research brief with: relevant PVEducation facts, "
            "definitions, formulas if applicable, and source-backed notes for the response manager."
        ),
        agent=pveducation_agent,
    )


def _task_irradiance(system_context: str, city: str) -> Task:
    return Task(
        description=(
            f"Fetch the real Peak Sun Hours for '{city}' using the NASA POWER API. "
            f"Return monthly averages, the annual average, and the worst-month value. "
            f"Context about the user's solar system: {system_context}"
        ),
        expected_output=(
            "A formatted report of monthly PSH values for the city, "
            "the annual average PSH, worst-month PSH, and a recommended "
            "design PSH value with brief reasoning."
        ),
        agent=nasa_power_agent,
    )


def _task_components(query: str, system_context: str, context: list[Task]) -> Task:
    return Task(
        description=(
            f"The user has asked: '{query}'. "
            f"Their calculated system: {system_context}. "
            "Search the Nigerian Solar Product Finder for locally available panels and inverters "
            "that match this system's voltage and wattage requirements."
        ),
        expected_output=(
            "A list of 3–5 recommended solar panels and 2–3 inverters with specs. "
            "Flag any compatibility notes."
        ),
        agent=inverter_agent,
        context=context,
    )


def _task_cec(query: str, system_context: str, context: list[Task]) -> Task:
    return Task(
        description=(
            f"The user has asked: '{query}'. "
            f"Their system: {system_context}. "
            "Search the CEC database for certified panels and inverters matching the system specs."
        ),
        expected_output=(
            "A list of 3–5 CEC-certified panels and 2–3 inverters with key electrical specs."
        ),
        agent=cec_agent,
        context=context,
    )


def _task_assistant(
    query: str,
    system_context: str,
    city: str,
    context: list[Task],
) -> Task:
    """Final task — analyzes specialist outputs and delivers the user-facing answer."""
    return Task(
        description=(
            f"Original user question: '{query}'\n"
            f"City: {city}\n"
            f"System context: {system_context}\n\n"
            "You have received outputs from specialist agents (irradiance, products, theory, etc.). "
            "Your job:\n"
            "1) Identify what the user actually asked.\n"
            "2) Select only the specialist data that directly answers that question.\n"
            "3) Ignore or omit irrelevant reports (e.g. skip product lists for pure theory questions).\n"
            "4) Write one clear, helpful reply — answer first, then brief supporting detail.\n"
            "5) Use Nigerian context (NEPA outages, local climate) only when it adds value.\n"
            "6) Do not mention internal agents, tasks, or that you reviewed multiple sources."
        ),
        expected_output=(
            "A single polished reply to the user that directly answers their question in plain "
            "language, under 400 words, with no raw data dumps or off-topic recommendations."
        ),
        agent=assistant_agent,
        context=context,
    )


def _make_tasks(query: str, system_context: str, city: str = "Lagos") -> list[Task]:
    """
    Build the task pipeline best suited to the user's request.
    The assistant agent always runs last — CrewAI returns the final task output.
    """
    intent = _classify_request(query, system_context)
    print(f"[crew] intent={intent} query={query[:80]!r}")

    knowledge = _task_knowledge(query, system_context)

    if intent == "theory":
        assistant = _task_assistant(query, system_context, city, [knowledge])
        return [knowledge, assistant]

    irradiance = _task_irradiance(system_context, city)

    if intent == "irradiance":
        assistant = _task_assistant(query, system_context, city, [irradiance, knowledge])
        return [irradiance, knowledge, assistant]

    if intent == "products":
        cec = _task_cec(query, system_context, [irradiance])
        components = _task_components(query, system_context, [irradiance])
        assistant = _task_assistant(
            query, system_context, city, [irradiance, components, cec, knowledge]
        )
        return [irradiance, components, cec, knowledge, assistant]

    components = _task_components(query, system_context, [irradiance])
    cec = _task_cec(query, system_context, [irradiance])
    assistant = _task_assistant(
        query, system_context, city, [irradiance, components, cec, knowledge]
    )
    return [irradiance, components, cec, knowledge, assistant]


def _build_crew(query: str, system_context: str, city: str = "Lagos") -> Crew:
    tasks = _make_tasks(query, system_context, city)
    return Crew(
        agents=[
            nasa_power_agent,
            inverter_agent,
            pveducation_agent,
            cec_agent,
            assistant_agent,
        ],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
        memory=False,
    )


def run_solar_crew(
    query:          str,
    system_context: str,
    city:           str,
) -> str:
    """
    Run the Alchemist Solar crew and return the assistant's final answer.
    """
    crew   = _build_crew(query, system_context, city)
    result = crew.kickoff()
    return str(result)
