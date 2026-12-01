from dataclasses import dataclass, asdict
from typing import Any, Dict, List
import config


@dataclass
class SecurityAlert:
    severity: str
    rule: str
    timestamp: str
    zone: str
    message: str
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AlertEngine:
    def __init__(self) -> None:
        self.loitering_streak = 0
        self.alerts: List[SecurityAlert] = []

    @staticmethod
    def _is_quiet_hours(timestamp: str) -> bool:
        try:
            hour = int(str(timestamp).split(":")[0])
        except (ValueError, IndexError):
            return False
        if config.QUIET_HOURS_START > config.QUIET_HOURS_END:
            return hour >= config.QUIET_HOURS_START or hour < config.QUIET_HOURS_END
        return config.QUIET_HOURS_START <= hour < config.QUIET_HOURS_END

    def evaluate(self, obs: Dict[str, Any], context_entry: Dict[str, Any]) -> List[SecurityAlert]:
        triggered: List[SecurityAlert] = []
        timestamp = str(obs.get("timestamp", "00:00"))
        zone = str(obs.get("zone", "Unknown"))
        caption_lower = str(obs.get("caption", "")).lower()
        objects = [str(o).lower() for o in (obs.get("detected_objects") or [])]
        telemetry = obs.get("telemetry") or {}

        is_person_activity = (
            "person" in objects
            or "loitering" in objects
            or any(word in caption_lower for word in ("person", "loiter", "pacing", "flashlight"))
        )
        is_loitering_phrase = any(word in caption_lower for word in ("loiter", "pacing"))

        if is_person_activity and (is_loitering_phrase or self._is_quiet_hours(timestamp)):
            self.loitering_streak += 1
        else:
            self.loitering_streak = 0

        if self._is_quiet_hours(timestamp) and (
            is_loitering_phrase or self.loitering_streak >= config.LOITERING_FRAME_THRESHOLD
        ):
            triggered.append(
                SecurityAlert(
                    severity="CRITICAL",
                    rule="AFTER_HOURS_LOITERING",
                    timestamp=timestamp,
                    zone=zone,
                    message=f"Person loitering at {zone}, {timestamp}",
                    recommendation="Dispatch on-site guard immediately, turn on perimeter floodlights, and hold drone hover over zone.",
                )
            )

        battery = telemetry.get("battery")
        if battery is not None and float(battery) < config.LOW_BATTERY_THRESHOLD:
            triggered.append(
                SecurityAlert(
                    severity="WARNING",
                    rule="LOW_DRONE_BATTERY",
                    timestamp=timestamp,
                    zone=zone,
                    message=f"Drone battery at {battery}% near {zone}, {timestamp}",
                    recommendation="Return drone to Docking Station for recharge and switch nearby coverage to standby patrol.",
                )
            )

        for entity, count in (context_entry.get("occurrence_counts") or {}).items():
            if "Ford F150" in entity and count >= config.REPEAT_VEHICLE_THRESHOLD:
                triggered.append(
                    SecurityAlert(
                        severity="INFO",
                        rule="REPEAT_VEHICLE_ENTRY",
                        timestamp=timestamp,
                        zone=zone,
                        message=f"{entity} logged {count} times today (latest at {zone}, {timestamp})",
                        recommendation="Verify vehicle authorization log and check entry/exit timestamps if unexpected.",
                    )
                )

        self.alerts.extend(triggered)
        return triggered