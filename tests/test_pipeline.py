import json
import pytest
import config
from src.agent import DroneSecurityAgent
from src.alert_engine import AlertEngine
from src.context_manager import ContextManager
from src.frame_indexer import FrameIndexer
from src.vlm_processor import VLMProcessor


@pytest.fixture
def isolated_pipeline(tmp_path):
    db_file = str(tmp_path / "test_drone_index.db")
    processor = VLMProcessor(mode="simulated")
    indexer = FrameIndexer(db_path=db_file)
    context_mgr = ContextManager()
    alert_engine = AlertEngine()
    return processor, indexer, context_mgr, alert_engine


def test_truck_logged_with_timestamp_and_location(isolated_pipeline):
    processor, indexer, context_mgr, _ = isolated_pipeline
    record = {
        "frame_id": "FRM-T1",
        "timestamp": "12:00",
        "telemetry": {"lat": 17.4478, "lon": 78.3910, "altitude": 13.0, "zone": "Garage", "battery": 80},
        "caption": "Blue Ford F150 spotted at garage",
    }
    obs = processor.process_frame(record)
    indexer.index_frame(obs)
    ctx = context_mgr.update(obs.to_dict())

    assert "blue ford f150" in obs.detected_objects
    assert "truck" in obs.detected_objects
    assert "Blue Ford F150 spotted at garage at Garage, 12:00" in ctx["log_line"]
    assert len(indexer.query_by_object("truck")) == 1


def test_repeat_vehicle_detection_across_timestamps(isolated_pipeline):
    processor, _, context_mgr, alert_engine = isolated_pipeline
    frames = [
        {
            "frame_id": "FRM-1",
            "timestamp": "08:15",
            "telemetry": {"zone": "Main Gate", "battery": 95},
            "caption": "Blue Ford F150 entering main gate",
        },
        {
            "frame_id": "FRM-2",
            "timestamp": "16:40",
            "telemetry": {"zone": "Main Gate", "battery": 72},
            "caption": "Blue Ford F150 entering main gate again",
        },
    ]

    all_alerts = []
    for f in frames:
        obs = processor.process_frame(f).to_dict()
        ctx = context_mgr.update(obs)
        all_alerts.extend(alert_engine.evaluate(obs, ctx))

    assert len(context_mgr.entity_sightings["Blue Ford F150"]) == 2
    assert any(a.rule == "REPEAT_VEHICLE_ENTRY" and "2 times" in a.message for a in all_alerts)


def test_midnight_loitering_triggers_critical_alert(isolated_pipeline):
    processor, _, context_mgr, alert_engine = isolated_pipeline
    record = {
        "frame_id": "FRM-001",
        "timestamp": "00:01",
        "telemetry": {"zone": "Main Gate", "battery": 98},
        "caption": "Person loitering at main gate",
    }
    obs = processor.process_frame(record).to_dict()
    ctx = context_mgr.update(obs)
    alerts = alert_engine.evaluate(obs, ctx)

    assert len(alerts) == 1
    assert alerts[0].severity == "CRITICAL"
    assert alerts[0].rule == "AFTER_HOURS_LOITERING"
    assert alerts[0].message == "Person loitering at Main Gate, 00:01"


def test_daytime_routine_activity_no_critical_alert(isolated_pipeline):
    processor, _, context_mgr, alert_engine = isolated_pipeline
    record = {
        "frame_id": "FRM-DAY",
        "timestamp": "14:40",
        "telemetry": {"zone": "Perimeter South", "battery": 85},
        "caption": "Gardener trimming hedges along south boundary wall",
    }
    obs = processor.process_frame(record).to_dict()
    ctx = context_mgr.update(obs)
    alerts = alert_engine.evaluate(obs, ctx)

    assert not any(a.severity == "CRITICAL" for a in alerts)


def test_low_battery_triggers_warning_alert(isolated_pipeline):
    processor, _, context_mgr, alert_engine = isolated_pipeline
    record = {
        "frame_id": "FRM-BAT",
        "timestamp": "21:15",
        "telemetry": {"zone": "Docking Station", "battery": 15},
        "caption": "Drone approaching docking station pad",
    }
    obs = processor.process_frame(record).to_dict()
    ctx = context_mgr.update(obs)
    alerts = alert_engine.evaluate(obs, ctx)

    assert any(a.severity == "WARNING" and a.rule == "LOW_DRONE_BATTERY" for a in alerts)


def test_indexer_object_time_and_zone_queries(isolated_pipeline):
    processor, indexer, _, _ = isolated_pipeline
    with open(config.SAMPLE_STREAM_PATH, "r", encoding="utf-8") as f:
        stream = json.load(f)

    indexer.index_batch([processor.process_frame(item) for item in stream])

    truck_events = indexer.query_by_object("truck")
    midnight_events = indexer.query_by_time_range("00:00", "01:00")
    garage_events = indexer.query_by_zone("Garage")

    assert len(truck_events) == 3
    assert len(midnight_events) == 4
    assert len(garage_events) >= 3


def test_semantic_search_returns_relevant_frames(isolated_pipeline):
    processor, indexer, _, _ = isolated_pipeline
    with open(config.SAMPLE_STREAM_PATH, "r", encoding="utf-8") as f:
        stream = json.load(f)

    indexer.index_batch([processor.process_frame(item) for item in stream])
    matches = indexer.semantic_search("person loitering near main gate", top_k=3)

    assert len(matches) == 3
    assert all(m["zone"] == "Main Gate" for m in matches)
    assert matches[0]["similarity_score"] >= matches[1]["similarity_score"]


def test_dynamic_and_malformed_input_resilience(isolated_pipeline):
    processor, indexer, context_mgr, alert_engine = isolated_pipeline
    malformed = {"frame_id": "FRM-EMPTY", "caption": ""}
    obs = processor.process_frame(malformed)
    indexer.index_frame(obs)
    ctx = context_mgr.update(obs.to_dict())
    alerts = alert_engine.evaluate(obs.to_dict(), ctx)

    assert obs.zone == "Unknown"
    assert obs.detected_objects == []
    assert alerts == []


def test_summary_and_followup_qa_fallback(isolated_pipeline, monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    processor, indexer, context_mgr, alert_engine = isolated_pipeline
    with open(config.SAMPLE_STREAM_PATH, "r", encoding="utf-8") as f:
        stream = json.load(f)

    for item in stream:
        obs = processor.process_frame(item)
        indexer.index_frame(obs)
        ctx = context_mgr.update(obs.to_dict())
        alert_engine.evaluate(obs.to_dict(), ctx)

    agent = DroneSecurityAgent(indexer, context_mgr, alert_engine)
    summary = agent.generate_patrol_summary()
    qa_objects = agent.answer_followup("What objects were in the video?")
    qa_truck = agent.answer_followup("How many times did the blue Ford F150 appear?")

    assert "Blue Ford F150" in summary["one_sentence_summary"]
    assert "truck" in qa_objects.lower()
    assert "3 truck events" in qa_truck.lower()