import json
from typing import Any, Dict, List
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
import config
from src.alert_engine import AlertEngine
from src.context_manager import ContextManager
from src.frame_indexer import FrameIndexer


class DroneSecurityAgent:
    def __init__(
        self,
        indexer: FrameIndexer,
        context_mgr: ContextManager,
        alert_engine: AlertEngine,
    ) -> None:
        self.indexer = indexer
        self.context_mgr = context_mgr
        self.alert_engine = alert_engine
        self.llm = self._init_llm()
        self.tools = self._build_tools()
        self.tool_map = {t.name: t for t in self.tools}

    def _init_llm(self):
        if not config.GROQ_API_KEY:
            return None
        try:
            from langchain_groq import ChatGroq

            return ChatGroq(
                model=config.DEFAULT_GROQ_MODEL,
                api_key=config.GROQ_API_KEY,
                temperature=0.1,
            )
        except Exception:
            return None

    def _build_tools(self) -> List[Any]:
        indexer = self.indexer
        alert_engine = self.alert_engine
        context_mgr = self.context_mgr

        @tool
        def search_frames_by_object(object_keyword: str) -> str:
            """Search indexed drone frames by object or vehicle name such as truck, Ford F150, van, person, or dog."""
            rows = indexer.query_by_object(object_keyword)
            return json.dumps(rows[:12], default=str)

        @tool
        def search_frames_by_time(start_time: str, end_time: str) -> str:
            """Search indexed drone frames between start_time and end_time in HH:MM 24-hour format (e.g. '00:00', '01:00')."""
            rows = indexer.query_by_time_range(start_time, end_time)
            return json.dumps(rows[:15], default=str)

        @tool
        def semantic_search_frames(query: str) -> str:
            """Perform semantic similarity search across drone frame captions and zones."""
            rows = indexer.semantic_search(query, top_k=6)
            return json.dumps(rows, default=str)

        @tool
        def get_security_alerts_and_counts() -> str:
            """Return all triggered security alerts and entity sighting counts across the patrol."""
            payload = {
                "alerts": [a.to_dict() for a in alert_engine.alerts],
                "entity_counts": {k: len(v) for k, v in context_mgr.entity_sightings.items()},
            }
            return json.dumps(payload, default=str)

        return [
            search_frames_by_object,
            search_frames_by_time,
            semantic_search_frames,
            get_security_alerts_and_counts,
        ]

    def generate_patrol_summary(self) -> Dict[str, Any]:
        logs = self.indexer.get_all_logs()
        alerts = self.alert_engine.alerts
        counts = {k: len(v) for k, v in self.context_mgr.entity_sightings.items()}

        fallback_one_liner = (
            f"Drone monitored {len(logs)} frames across property zones, detecting "
            f"{counts.get('Blue Ford F150', 0)} Blue Ford F150 sightings and triggering "
            f"{len(alerts)} security/operational alerts including after-hours gate loitering."
        )

        highlights = [
            f"Total frames analyzed & indexed: {len(logs)}",
            f"Entity sighting counts: {counts if counts else 'None'}",
            f"Critical/Warning alerts: {len([a for a in alerts if a.severity in ('CRITICAL', 'WARNING')])}",
        ]
        for alert in alerts:
            highlights.append(f"[{alert.severity}] {alert.message}")

        if self.llm is None or not logs:
            return {"one_sentence_summary": fallback_one_liner, "highlights": highlights, "source": "deterministic"}

        try:
            condensed = "\n".join(
                f"- [{r['timestamp']}] {r['zone']}: {r['caption']}" for r in logs[:25]
            )
            alert_text = "\n".join(f"- [{a.severity}] {a.message}" for a in alerts) or "None"
            prompt = (
                "Write a single crisp executive sentence summarizing this property drone patrol.\n\n"
                f"Logs:\n{condensed}\n\nAlerts:\n{alert_text}"
            )
            res = self.llm.invoke([SystemMessage(content="You are a concise Drone Security Analyst."), HumanMessage(content=prompt)])
            summary = str(res.content).strip().replace("\n", " ")
            return {
                "one_sentence_summary": summary or fallback_one_liner,
                "highlights": highlights,
                "source": config.DEFAULT_GROQ_MODEL,
            }
        except Exception:
            return {"one_sentence_summary": fallback_one_liner, "highlights": highlights, "source": "deterministic_fallback"}

    def _fallback_qa(self, question: str) -> str:
        q = question.lower()
        logs = self.indexer.get_all_logs()

        if "object" in q:
            unique_objs = sorted({obj for row in logs for obj in row.get("detected_objects", [])})
            return f"Detected objects across the patrol: {', '.join(unique_objs)}."

        if "f150" in q or "truck" in q:
            rows = self.indexer.query_by_object("truck")
            details = "; ".join(f"{r['timestamp']} at {r['zone']} ({r['caption']})" for r in rows)
            return f"Found {len(rows)} truck events: {details}."

        if "alert" in q or "loiter" in q or "midnight" in q:
            if not self.alert_engine.alerts:
                return "No security alerts were triggered."
            return "Triggered alerts: " + "; ".join(
                f"[{a.severity}] {a.message}" for a in self.alert_engine.alerts
            )

        matches = self.indexer.semantic_search(question, top_k=4)
        if not matches:
            return "No matching events found in the indexed drone logs."
        return "Most relevant patrol events: " + "; ".join(
            f"[{m['timestamp']}] {m['zone']}: {m['caption']}" for m in matches
        )

    def answer_followup(self, question: str) -> str:
        if not question.strip():
            return "Please enter a question about the patrol logs or alerts."

        if self.llm is None:
            return self._fallback_qa(question)

        try:
            llm_with_tools = self.llm.bind_tools(self.tools)
            messages: List[Any] = [
                SystemMessage(
                    content=(
                        "You are a Drone Security Analyst Agent. Use the provided tools to query indexed "
                        "frames and security alerts before answering accurately with exact timestamps and zones."
                    )
                ),
                HumanMessage(content=question),
            ]

            for _ in range(3):
                ai_msg = llm_with_tools.invoke(messages)
                messages.append(ai_msg)
                tool_calls = getattr(ai_msg, "tool_calls", None) or []
                if not tool_calls:
                    content = str(ai_msg.content).strip()
                    return content if content else self._fallback_qa(question)

                for tc in tool_calls:
                    tool_fn = self.tool_map.get(tc["name"])
                    output = tool_fn.invoke(tc["args"]) if tool_fn else "[]"
                    from langchain_core.messages import ToolMessage

                    messages.append(ToolMessage(content=str(output), tool_call_id=tc["id"]))

            final_msg = self.llm.invoke(messages)
            return str(final_msg.content).strip() or self._fallback_qa(question)
        except Exception:
            return self._fallback_qa(question)