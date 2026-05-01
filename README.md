# planblock-bridges

Framework bridges for [PlanBlock](https://github.com/iexcalibur/planblock) — convert dependency-aware plans into LangGraph, CrewAI, AutoGen, and other agent frameworks.

## Why a separate repo?

PlanBlock's core stays lean and stable. Bridges live here because:

- Frameworks change fast (LangGraph has had 2 major API breakages this year).
- Each bridge has its own optional install — no dependency bloat for users who don't need it.
- Independent release cadence: a LangGraph breakage bumps only this repo.

## Install

```bash
pip install planblock-bridges[langgraph]   # LangGraph bridge
pip install planblock-bridges[crewai]      # CrewAI bridge (coming soon)
pip install planblock-bridges[autogen]     # AutoGen bridge (coming soon)
pip install planblock-bridges[all]         # All of the above
```

## Quick Start (LangGraph)

```python
from planblock import PlanBlock
from planblock.engine.tools import Tool
from planblock_bridges.langgraph import to_langgraph

# 1. Build a PlanBlock plan as usual
pb = PlanBlock(llm=your_llm, tools=[Tool(name="fetch", description="...", handler=...)])
plan = await pb.decompose("rebalance my portfolio")
plan.resolve(risk_profile="moderate")

# 2. Convert to a LangGraph StateGraph
state_graph = to_langgraph(plan, tool_registry=pb.tool_registry)
compiled = state_graph.compile()

# 3. Run it through LangGraph's runtime
result = await compiled.ainvoke({})
```

## Status

| Framework | Status | API |
|-----------|--------|-----|
| LangGraph | ✅ Available | `to_langgraph(plan)` |
| CrewAI | 🚧 Planned | `to_crew(plan)` |
| AutoGen | 🚧 Planned | `to_autogen(plan)` |
| LlamaIndex | 🚧 Planned | `to_llamaindex(plan)` |

## License

MIT
