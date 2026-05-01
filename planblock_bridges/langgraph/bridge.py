"""Bridge: PlanBlock Plan → LangGraph StateGraph.

The bridge produces a LangGraph StateGraph where:
- Each PlanStep becomes a node, named after the step.
- depends_on relationships become edges.
- Steps with no upstream → connected from START.
- Steps with no downstream → connected to END.
- The shared state is a dict keyed by step name; each node writes its result.

Usage:
    from planblock_bridges.langgraph import to_langgraph

    state_graph = to_langgraph(plan, tool_registry=pb.tool_registry)
    compiled = state_graph.compile()
    result = await compiled.ainvoke({})
"""

from __future__ import annotations

import asyncio
from operator import or_
from typing import Annotated, Any, Awaitable, Callable, TypedDict

from planblock.engine.tools import ToolRegistry
from planblock.models import DependencyType, PlanStep
from planblock.planblock import Plan


def _merge_results(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Reducer for parallel state writes: merge two result dicts."""
    return {**left, **right}


class PlanBlockState(TypedDict, total=False):
    """State schema for the LangGraph bridge.

    `results` carries each completed step's output keyed by step name. The
    `Annotated[dict, _merge_results]` reducer lets LangGraph merge writes
    from parallel branches without collision errors.
    """

    results: Annotated[dict[str, Any], _merge_results]


# ----- Spec export (no LangGraph dependency required) -----


def to_langgraph_spec(plan: Plan) -> dict[str, Any]:
    """Return a framework-agnostic dict describing the plan as a graph.

    This does NOT import LangGraph — it produces a plain dict that can be
    consumed by LangGraph or any other graph runtime. Useful for inspection,
    serialization, or feeding into other systems.

    Returns:
        {
            "nodes": [{"name": str, "tool": str | None, "args": dict, ...}, ...],
            "edges": [{"from": str, "to": str}, ...],
            "entry_points": [str, ...],
            "exit_points": [str, ...],
        }
    """
    steps = plan.steps
    id_to_name = {s.id: s.name for s in steps}

    nodes = [
        {
            "name": s.name,
            "tool": s.tool_name,
            "args": s.tool_args,
            "owner": s.owner,
            "dependencies": [
                {"name": d.name, "type": d.dep_type.value, "resolved": d.is_resolved}
                for d in s.dependencies
            ],
        }
        for s in steps
    ]

    edges: list[dict[str, str]] = []
    for s in steps:
        for predecessor_id in s.depends_on:
            if predecessor_id in id_to_name:
                edges.append({"from": id_to_name[predecessor_id], "to": s.name})

    successor_ids: set[str] = set()
    for s in steps:
        successor_ids.update(s.depends_on)

    entry_points = [s.name for s in steps if not s.depends_on]
    exit_points = [s.name for s in steps if s.id not in successor_ids]

    return {
        "nodes": nodes,
        "edges": edges,
        "entry_points": entry_points,
        "exit_points": exit_points,
    }


# ----- LangGraph StateGraph construction -----


def to_langgraph(
    plan: Plan,
    tool_registry: ToolRegistry | None = None,
    state_type: type | None = None,
) -> Any:
    """Convert a PlanBlock Plan into an uncompiled LangGraph StateGraph.

    Args:
        plan: A PlanBlock Plan (returned from pb.decompose).
        tool_registry: Tools used to execute step actions. Pass pb.tool_registry.
        state_type: Optional custom TypedDict for the state. Defaults to a
            dict-like state where each step name is a key.

    Returns:
        An uncompiled langgraph.graph.StateGraph. Call .compile() to get an
        executable graph, then .ainvoke() / .invoke() it.

    Raises:
        ImportError: if langgraph is not installed.
    """
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as e:
        raise ImportError(
            "langgraph package required. "
            "Install with: pip install planblock-bridges[langgraph]"
        ) from e

    if state_type is None:
        state_type = PlanBlockState

    workflow = StateGraph(state_type)

    # 1. Add a node for each plan step
    for step in plan.steps:
        node_fn = _build_node(step, plan, tool_registry)
        workflow.add_node(step.name, node_fn)

    # 2. Wire entry points: START -> step (steps with no upstream)
    entry_steps = [s for s in plan.steps if not s.depends_on]
    for entry in entry_steps:
        workflow.add_edge(START, entry.name)

    # 3. Wire dependency edges: predecessor.name -> step.name
    id_to_step = {s.id: s for s in plan.steps}
    for step in plan.steps:
        for predecessor_id in step.depends_on:
            predecessor = id_to_step.get(predecessor_id)
            if predecessor is not None:
                workflow.add_edge(predecessor.name, step.name)

    # 4. Wire exit points: leaf steps -> END
    successor_ids: set[str] = set()
    for s in plan.steps:
        successor_ids.update(s.depends_on)
    exit_steps = [s for s in plan.steps if s.id not in successor_ids]
    for leaf in exit_steps:
        workflow.add_edge(leaf.name, END)

    return workflow


def _build_node(
    step: PlanStep,
    plan: Plan,
    tool_registry: ToolRegistry | None,
) -> Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]:
    """Build an async LangGraph node function for a single PlanStep."""

    id_to_step = {s.id: s for s in plan.steps}

    async def node(state: dict[str, Any]) -> dict[str, Any]:
        """Execute the step. Returns {"results": {step.name: result}}."""

        prior_results: dict[str, Any] = state.get("results", {})

        # Build tool args: start from static args, then resolve dynamic deps
        args: dict[str, Any] = dict(step.tool_args)

        for dep in step.dependencies:
            # Already resolved by PlanBlock (e.g., from user resolve / memory)
            if dep.is_resolved and dep.value is not None:
                args[dep.name] = dep.value
                continue

            # Resolve from upstream step output stored in state["results"]
            if dep.dep_type == DependencyType.STEP_OUTPUT and dep.source_step_id:
                source_step = id_to_step.get(dep.source_step_id)
                if source_step is not None and source_step.name in prior_results:
                    args[dep.name] = prior_results[source_step.name]

        # Execute via the tool registry, if a tool is configured
        if step.tool_name and tool_registry is not None:
            tool = tool_registry.get(step.tool_name)
            if tool is not None:
                result = await tool.execute(**args)
                return {"results": {step.name: result}}

        # No tool — pass through resolved args as the step's "result"
        return {"results": {step.name: args}}

    return node
