import json
import config
from src.vlm_processor import VLMProcessor
from src.frame_indexer import FrameIndexer


def main():
    with open(config.SAMPLE_STREAM_PATH, "r", encoding="utf-8") as f:
        stream = json.load(f)

    processor = VLMProcessor(mode="simulated")
    indexer = FrameIndexer(db_path=config.DB_PATH)
    indexer.clear()

    observations = [processor.process_frame(item) for item in stream]
    indexer.index_batch(observations)

    print(f"Indexed {len(observations)} frames into {config.DB_PATH}\n")

    print("--- QUERY: object = 'truck' ---")
    for row in indexer.query_by_object("truck"):
        print(f"[{row['timestamp']}] {row['zone']}: {row['caption']} | objects={row['detected_objects']}")

    print("\n--- QUERY: time = '00:00' to '01:00' ---")
    for row in indexer.query_by_time_range("00:00", "01:00"):
        print(f"[{row['timestamp']}] {row['zone']}: {row['caption']}")

    print("\n--- SEMANTIC SEARCH: 'person loitering gate' ---")
    for row in indexer.semantic_search("person loitering gate", top_k=3):
        print(f"[{row['timestamp']}] score={row['similarity_score']} | {row['zone']}: {row['caption']}")


if __name__ == "__main__":
    main()