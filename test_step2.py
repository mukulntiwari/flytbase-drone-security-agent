import json
import config
from src.context_manager import ContextManager
from src.alert_engine import AlertEngine
from src.frame_indexer import FrameIndexer
from src.vlm_processor import VLMProcessor


def main() -> None:
    with open(config.SAMPLE_STREAM_PATH, "r", encoding="utf-8") as f:
        stream = json.load(f)

    processor = VLMProcessor(mode="simulated")
    indexer = FrameIndexer(db_path=config.DB_PATH)
    context_mgr = ContextManager()
    alert_engine = AlertEngine()

    for record in stream:
        obs = processor.process_frame(record)
        indexer.index_frame(obs)
        ctx = context_mgr.update(obs.to_dict())
        alerts = alert_engine.evaluate(obs.to_dict(), ctx)
        for alert in alerts:
            print(f"[{alert.severity}] {alert.message} -> {alert.recommendation}")

    print("\n--- SAMPLE CONTEXT LOGS ---")
    for line in context_mgr.get_recent_summary(limit=10):
        print(line)


if __name__ == "__main__":
    main()