import json
import config
from src.agent import DroneSecurityAgent
from src.alert_engine import AlertEngine
from src.context_manager import ContextManager
from src.frame_indexer import FrameIndexer
from src.vlm_processor import VLMProcessor


def main() -> None:
    with open(config.SAMPLE_STREAM_PATH, "r", encoding="utf-8") as f:
        stream = json.load(f)

    processor = VLMProcessor(mode="simulated")
    indexer = FrameIndexer(db_path=config.DB_PATH)
    indexer.clear()
    context_mgr = ContextManager()
    alert_engine = AlertEngine()

    for record in stream:
        obs = processor.process_frame(record)
        indexer.index_frame(obs)
        ctx = context_mgr.update(obs.to_dict())
        alert_engine.evaluate(obs.to_dict(), ctx)

    agent = DroneSecurityAgent(indexer, context_mgr, alert_engine)
    summary = agent.generate_patrol_summary()
    print("SUMMARY SOURCE:", summary["source"])
    print("1-SENTENCE SUMMARY:", summary["one_sentence_summary"])

    for q in [
        "What objects were in the video?",
        "How many times did the blue Ford F150 appear and where?",
        "Were there any midnight security alerts?",
    ]:
        print(f"\nQ: {q}")
        print(f"A: {agent.answer_followup(q)}")


if __name__ == "__main__":
    main()