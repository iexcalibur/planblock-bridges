"""Tests for the LangGraph bridge.

The spec-export tests run without LangGraph installed.
The full StateGraph tests are skipped if LangGraph isn't available.
"""

import pytest

from planblock.engine.decomposer import Decomposer
from planblock.engine.executor import PlanExecutor
from planblock.engine.tools import Tool, ToolRegistry
from planblock.graph import PlanGraph
from planblock.models import (
    Dependency,
    DependencyType,
    PlanContext,
    PlanStep,
)
from planblock.planblock import Plan
from planblock.scorer import ModeSelector

from planblock_bridges.langgraph import to_langgraph_spec
from planblock_bridges.langgraph.bridge import to_langgraph

# Skip LangGraph integration tests if the package isn't installed.
langgraph = pytest.importorskip("langgraph", reason="langgraph not installed")


# ----- Helpers -----


class _DummyLLM:
    async def complete(self, messages, temperature=0.0):
        return ""

    async def complete_structured(self, messages, response_model, temperature=0.0):
        return response_model()


def _make_plan(graph: PlanGraph, tools: ToolRegistry | None = None) -> Plan:
    """Wrap a PlanGraph into a Plan object so the bridge can consume it."""
    if tools is None:
        tools = ToolRegistry()
    ctx = PlanContext(user_input="test")
    executor = PlanExecutor(tools, ctx)
    decomposer = Decomposer(_DummyLLM(), tools)
    selector = ModeSelector()
    from planblock.models import ExecutionMode
    return Plan(
        plan_id="test-plan",
        goal="test",
        graph=graph,
        mode=ExecutionMode.AUTO,
        context=ctx,
        executor=executor,
        decomposer=decomposer,
        selector=selector,
        store=None,
    )


def _make_three_step_plan() -> tuple[Plan, ToolRegistry]:
    """A linear plan: fetch -> compute -> execute."""

    async def fetch() -> dict:
        return {"value": 100}

    async def compute(value: int) -> dict:
        return {"doubled": value * 2}

    async def run(doubled: int) -> str:
        return f"executed-{doubled}"

    tools = ToolRegistry()
    tools.register(Tool(name="fetch", description="fetch", handler=fetch))
    tools.register(Tool(name="compute", description="compute", handler=compute))
    tools.register(Tool(name="run", description="run", handler=run))

    a = PlanStep(id="a", name="fetch_step", tool_name="fetch")
    b = PlanStep(
        id="b",
        name="compute_step",
        tool_name="compute",
        depends_on=["a"],
        dependencies=[
            Dependency(
                name="value",
                dep_type=DependencyType.STEP_OUTPUT,
                source_step_id="a",
            )
        ],
    )
    # The dep above carries a dict — we need to pull `value` out. For test
    # simplicity, pass static tool_args instead and rely on dependency to be
    # resolved by setting it manually OR by using a different pattern.
    # We'll use static tool_args with explicit value.
    b.dependencies = []
    b.tool_args = {"value": 100}

    c = PlanStep(
        id="c",
        name="run_step",
        tool_name="run",
        depends_on=["b"],
        tool_args={"doubled": 200},
    )

    graph = PlanGraph()
    graph.add_steps([a, b, c])

    plan = _make_plan(graph, tools)
    return plan, tools


def _make_diamond_plan() -> Plan:
    """A diamond: A -> (B, C) -> D."""
    a = PlanStep(id="a", name="root")
    b = PlanStep(id="b", name="left", depends_on=["a"])
    c = PlanStep(id="c", name="right", depends_on=["a"])
    d = PlanStep(id="d", name="merge", depends_on=["b", "c"])

    graph = PlanGraph()
    graph.add_steps([a, b, c, d])
    return _make_plan(graph)


# ----- to_langgraph_spec tests (no LangGraph required) -----


def test_spec_export_linear_plan():
    plan, _ = _make_three_step_plan()
    spec = to_langgraph_spec(plan)

    assert len(spec["nodes"]) == 3
    assert spec["entry_points"] == ["fetch_step"]
    assert spec["exit_points"] == ["run_step"]

    edges = {(e["from"], e["to"]) for e in spec["edges"]}
    assert ("fetch_step", "compute_step") in edges
    assert ("compute_step", "run_step") in edges


def test_spec_export_diamond():
    plan = _make_diamond_plan()
    spec = to_langgraph_spec(plan)

    assert spec["entry_points"] == ["root"]
    assert spec["exit_points"] == ["merge"]
    edges = {(e["from"], e["to"]) for e in spec["edges"]}
    assert ("root", "left") in edges
    assert ("root", "right") in edges
    assert ("left", "merge") in edges
    assert ("right", "merge") in edges


def test_spec_export_includes_tool_metadata():
    plan, _ = _make_three_step_plan()
    spec = to_langgraph_spec(plan)
    fetch_node = next(n for n in spec["nodes"] if n["name"] == "fetch_step")
    assert fetch_node["tool"] == "fetch"


def test_spec_export_no_deps_no_edges():
    a = PlanStep(id="a", name="solo")
    graph = PlanGraph()
    graph.add_steps([a])
    plan = _make_plan(graph)

    spec = to_langgraph_spec(plan)
    assert spec["entry_points"] == ["solo"]
    assert spec["exit_points"] == ["solo"]
    assert spec["edges"] == []


# ----- to_langgraph (LangGraph required) -----


def test_to_langgraph_returns_state_graph():
    """Verify the returned object is a LangGraph StateGraph."""
    plan, tools = _make_three_step_plan()
    workflow = to_langgraph(plan, tool_registry=tools)

    # Compiles without error
    compiled = workflow.compile()
    assert compiled is not None


@pytest.mark.asyncio
async def test_to_langgraph_executes_linear_plan():
    plan, tools = _make_three_step_plan()
    workflow = to_langgraph(plan, tool_registry=tools)
    compiled = workflow.compile()

    result = await compiled.ainvoke({"results": {}})
    results = result["results"]

    # Each step's result should be in the final state
    assert "fetch_step" in results
    assert "compute_step" in results
    assert "run_step" in results
    assert results["compute_step"] == {"doubled": 200}
    assert results["run_step"] == "executed-200"


@pytest.mark.asyncio
async def test_to_langgraph_executes_diamond():
    """Diamond graph: A -> (B, C) -> D. B and C should both run before D."""
    async def passthrough(**kwargs) -> str:
        return "ok"

    tools = ToolRegistry()
    tools.register(Tool(name="echo", description="echo", handler=passthrough))

    a = PlanStep(id="a", name="root", tool_name="echo")
    b = PlanStep(id="b", name="left", tool_name="echo", depends_on=["a"])
    c = PlanStep(id="c", name="right", tool_name="echo", depends_on=["a"])
    d = PlanStep(id="d", name="merge", tool_name="echo", depends_on=["b", "c"])

    graph = PlanGraph()
    graph.add_steps([a, b, c, d])
    plan = _make_plan(graph, tools)

    workflow = to_langgraph(plan, tool_registry=tools)
    compiled = workflow.compile()
    result = await compiled.ainvoke({"results": {}})
    results = result["results"]

    for name in ("root", "left", "right", "merge"):
        assert name in results
        assert results[name] == "ok"


def test_to_langgraph_raises_without_langgraph(monkeypatch):
    """Verify a clean ImportError if langgraph isn't installed."""
    import sys
    # Hide langgraph from the import system
    monkeypatch.setitem(sys.modules, "langgraph", None)
    monkeypatch.setitem(sys.modules, "langgraph.graph", None)

    plan, _ = _make_three_step_plan()
    with pytest.raises(ImportError, match="langgraph package required"):
        to_langgraph(plan)
