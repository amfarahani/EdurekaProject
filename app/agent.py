from typing import TypedDict

from langgraph.graph import END, StateGraph

from app.safety import normalize_citation_format, validate_grounded_answer


class AgentState(TypedDict, total=False):
    question: str
    history: list[dict[str, str]]
    resolved_question: str
    repair_attempted: bool
    document_id: str | None
    plan: dict[str, object]
    results: list[dict[str, object]]
    answer: str
    sources: list[dict[str, object]]
    validation: dict[str, object]
    trace: list[dict[str, object]]


class AgentTools:
    def rewrite(self, question: str, history: list[dict[str, str]]) -> str:
        return question

    def retrieve(self, question: str, document_id: str | None) -> list[dict[str, object]]:
        raise NotImplementedError

    def generate(self, question: str, results: list[dict[str, object]]) -> dict[str, object]:
        raise NotImplementedError

    def repair(self, question: str, results: list[dict[str, object]], reason: str) -> dict[str, object]:
        return self.generate(question, results)


def build_agent_graph(tools: AgentTools):
    def plan(state: AgentState) -> AgentState:
        trace = list(state.get("trace", []))
        history = state.get("history", [])
        question = state["question"]
        resolved = tools.rewrite(question, history) if history else question
        if not resolved.strip():
            raise ValueError("Question rewriting returned no text.")
        trace.append({"node": "plan", "status": "completed", "history_turns": len(history)})
        return {
            **state,
            "resolved_question": resolved,
            "plan": {
                "action": "retrieve_and_generate",
                "top_k": 3,
                "retrieval_question": resolved,
                "history_turns": len(history),
                "document_id": state.get("document_id"),
            },
            "trace": trace,
        }

    def retrieve(state: AgentState) -> AgentState:
        results = tools.retrieve(state["resolved_question"], state.get("document_id"))
        trace = list(state.get("trace", []))
        trace.append({"node": "retrieve", "status": "completed", "result_count": len(results)})
        return {**state, "results": results, "trace": trace}

    def generate(state: AgentState) -> AgentState:
        generated = tools.generate(state["resolved_question"], state.get("results", []))
        trace = list(state.get("trace", []))
        trace.append({"node": "generate", "status": "completed"})
        return {
            **state,
            "answer": str(generated.get("answer", "")),
            "sources": list(generated.get("sources", [])),
            "trace": trace,
        }

    def validate(state: AgentState) -> AgentState:
        answer = state.get("answer", "")
        sources = state.get("sources", [])
        validation = validate_grounded_answer(answer, len(sources))
        valid = validation["valid"]
        validation["repair_attempted"] = state.get("repair_attempted", False)
        trace = list(state.get("trace", []))
        trace.append({"node": "validate", "status": "completed", "valid": valid})
        return {
            **state,
            "validation": validation,
            "answer": normalize_citation_format(answer) if valid else answer,
            "trace": trace,
        }

    def repair(state: AgentState) -> AgentState:
        reason = str(state.get("validation", {}).get("reason", "missing_citations"))
        generated = tools.repair(state["resolved_question"], state.get("results", []), reason)
        trace = list(state.get("trace", []))
        trace.append({"node": "repair", "status": "completed", "reason": reason})
        return {
            **state,
            "repair_attempted": True,
            "answer": str(generated.get("answer", "")),
            "sources": list(generated.get("sources", [])),
            "trace": trace,
        }

    def after_validation(state: AgentState) -> str:
        if not state.get("validation", {}).get("valid") and state.get("results") and not state.get("repair_attempted"):
            return "repair"
        return "end"

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("validate", validate)
    graph.add_node("repair", repair)
    graph.set_entry_point("plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "validate")
    graph.add_conditional_edges("validate", after_validation, {"repair": "repair", "end": END})
    graph.add_edge("repair", "validate")
    return graph.compile()
