from collections import defaultdict
import re
from typing import Any, Dict, List


class ContextManager:
    def __init__(self) -> None:
        self.history: List[Dict[str, Any]] = []
        self.entity_sightings: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self._last_zone: str | None = None
        self._zone_streak: int = 0

    def _normalize_entities(self, obs: Dict[str, Any]) -> List[str]:
        caption = str(obs.get("caption", "")).lower()
        objects = [str(o).lower() for o in (obs.get("detected_objects") or [])]
        combined = f"{caption} {' '.join(objects)}"

        entities: List[str] = []
        if re.search(r"blue\s+ford\s+f[- ]?150", combined):
            entities.append("Blue Ford F150")
        if "delivery van" in combined or re.search(r"\bwhite\s+delivery\s+van\b", combined):
            entities.append("White Delivery Van")
        if re.search(r"\bperson\b|\bworker\b|\bcourier\b|\bgardener\b", combined):
            entities.append("Person")
        return entities

    def update(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        zone = str(obs.get("zone") or (obs.get("telemetry") or {}).get("zone") or "Unknown")
        timestamp = str(obs.get("timestamp", "00:00"))
        caption = str(obs.get("caption", "")).strip()
        frame_id = str(obs.get("frame_id", "FRM-UNKNOWN"))

        if zone == self._last_zone:
            self._zone_streak += 1
        else:
            self._last_zone = zone
            self._zone_streak = 1

        entities = self._normalize_entities(obs)
        occurrence_counts: Dict[str, int] = {}

        for ent in entities:
            self.entity_sightings[ent].append(
                {
                    "frame_id": frame_id,
                    "timestamp": timestamp,
                    "zone": zone,
                    "caption": caption,
                }
            )
            occurrence_counts[ent] = len(self.entity_sightings[ent])

        log_parts = [f"{caption} at {zone}, {timestamp}"]
        if "Blue Ford F150" in occurrence_counts:
            count = occurrence_counts["Blue Ford F150"]
            log_parts.append(f"(Sighting #{count} today)")

        context_entry = {
            "frame_id": frame_id,
            "timestamp": timestamp,
            "zone": zone,
            "caption": caption,
            "entities": entities,
            "occurrence_counts": occurrence_counts,
            "zone_streak": self._zone_streak,
            "log_line": " ".join(log_parts),
        }
        self.history.append(context_entry)
        return context_entry

    def get_recent_summary(self, limit: int = 8) -> List[str]:
        return [entry["log_line"] for entry in self.history[-limit:]]