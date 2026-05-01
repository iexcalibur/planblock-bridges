"""End-to-end example: build a PlanBlock plan, run it through LangGraph.

Requires:
    pip install planblock-bridges[langgraph]
    pip install planblock[openai]
    export OPENAI_API_KEY=...

What this shows:
- Define tools once (PlanBlock primitive).
- Let PlanBlock decompose the goal into a dependency graph.
- Resolve known values (e.g., user profile from memory).
- Convert the plan into a LangGraph StateGraph.
- Compile and run via LangGraph's runtime.

The bridge is one function call: `to_langgraph(plan, tool_registry=...)`.
"""

import asyncio

from planblock import PlanBlock
from planblock.engine.tools import Tool
from planblock.llm.openai_provider import OpenAIProvider
from planblock_bridges.langgraph import to_langgraph


# -------- 1. Define tools that the agent can call --------


async def fetch_portfolio(user_id: str) -> dict:
    """Pretend we hit a brokerage API."""
    return {"equity": 0.72, "debt": 0.28, "user_id": user_id}


async def compute_drift(portfolio: dict, target_equity: float) -> dict:
    drift = portfolio["equity"] - target_equity
    return {"drift": drift, "needs_rebalance": abs(drift) > 0.05}


async def execute_rebalance(drift_info: dict) -> str:
    if drift_info["needs_rebalance"]:
        return f"Rebalanced (drift was {drift_info['drift']:.2%})"
    return "No rebalance needed"


tools = [
    Tool(
        name="fetch_portfolio",
        description="Fetch the user's current portfolio allocation",
        handler=fetch_portfolio,
    ),
    Tool(
        name="compute_drift",
        description="Compute drift from target allocation",
        handler=compute_drift,
    ),
    Tool(
        name="execute_rebalance",
        description="Execute rebalance trades",
        handler=execute_rebalance,
    ),
]


async def main() -> None:
    # -------- 2. Decompose the goal with PlanBlock --------
    pb = PlanBlock(
        llm=OpenAIProvider(model="gpt-4o-mini"),
        tools=tools,
    )
    plan = await pb.decompose(
        "Check my portfolio drift and rebalance if needed",
        context={"user_id": "u_123", "target_equity": 0.6},
    )

    # Resolve any remaining gaps
    if plan.gaps():
        plan.resolve(user_id="u_123", target_equity=0.6)

    # -------- 3. Convert to LangGraph --------
    state_graph = to_langgraph(plan, tool_registry=pb.tool_registry)
    compiled = state_graph.compile()

    # -------- 4. Run it through LangGraph's runtime --------
    result = await compiled.ainvoke({"results": {}})
    print("Final state:", result["results"])


if __name__ == "__main__":
    asyncio.run(main())
