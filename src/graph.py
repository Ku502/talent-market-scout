"""Wires the nodes into a LangGraph StateGraph.

Flow:  intake -> check_clarity --(clear?)--> plan_search -> fetch_postings --(enough?)--> analyse -> write_brief
                      |no                                        ^   |too few & retries left
                      v                                          |   v
                   clarify (PAUSE) ----------------------> plan_search <- broaden
"""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import State


def route_after_clarity(state: State) -> str:
    """Conditional edge 1: clarify or skip."""
    return "plan_search" if state.get("is_clear") else "clarify"


def route_after_fetch(state: State) -> str:
    """Conditional edge 2: enough postings, or broaden and fetch again (at most MAX_RETRIES times)."""
    too_few = len(state.get("postings", [])) < nodes.MIN_POSTINGS
    if too_few and state.get("retry_count", 0) < nodes.MAX_RETRIES:
        return "broaden"
    return "analyse"


def build_graph(checkpointer=None):
    g = StateGraph(State)
    g.add_node("intake", nodes.intake)
    g.add_node("check_clarity", nodes.check_clarity)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("fetch_postings", nodes.fetch_postings)
    g.add_node("broaden", nodes.broaden)
    g.add_node("analyse", nodes.analyse)
    g.add_node("write_brief", nodes.write_brief)

    g.add_edge(START, "intake")
    g.add_edge("intake", "check_clarity")
    g.add_conditional_edges("check_clarity", route_after_clarity, {"plan_search": "plan_search", "clarify": "clarify"})
    g.add_edge("clarify", "plan_search")
    g.add_edge("plan_search", "fetch_postings")
    g.add_conditional_edges("fetch_postings", route_after_fetch, {"broaden": "broaden", "analyse": "analyse"})
    g.add_edge("broaden", "plan_search")
    g.add_edge("analyse", "write_brief")
    g.add_edge("write_brief", END)

    # The checkpointer is what lets a paused run (interrupt) resume later on the same thread_id.
    return g.compile(checkpointer=checkpointer or MemorySaver())
