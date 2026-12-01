import os
import random
import tempfile
import time
import tracemalloc
from src.alert_engine import AlertEngine
from src.context_manager import ContextManager
from src.frame_indexer import FrameIndexer
from src.vlm_processor import VLMProcessor


def build_synthetic_stream(num_frames: int = 1000):
    rng = random.Random(42)
    routine_templates = [
        ("Perimeter North", "Empty north gravel walkway under perimeter lights"),
        ("Perimeter South", "Clear view along south boundary fence line"),
        ("Warehouse", "Closed warehouse loading bay with no movement"),
        ("Garage", "Silver sedan parked outside garage bay one"),
        ("Main Gate", "White delivery van stopped briefly at main gate"),
        ("Docking Station", "Clear landing pad at docking station"),
    ]

    stream = []
    injected_critical = 0

    for i in range(num_frames):
        minute_of_day = (i * 2) % 1440
        hh = minute_of_day // 60
        mm = minute_of_day % 60
        ts = f"{hh:02d}:{mm:02d}"
        battery = max(25, 100 - (i % 75))

        if i in (120, 480, 820):
            zone = "Main Gate" if i != 480 else "Garage"
            caption = "Blue Ford F150 pickup truck spotted near property zone"
        elif i in (5, 302, 710):
            zone = "Main Gate"
            ts = "00:15" if i == 5 else ("01:20" if i == 302 else "23:40")
            caption = "Person loitering near main gate beside closed barrier"
            injected_critical += 1
        else:
            zone, caption = rng.choice(routine_templates)

        stream.append(
            {
                "frame_id": f"FRM-{i + 1:04d}",
                "timestamp": ts,
                "telemetry": {
                    "lat": round(17.447 + rng.uniform(-0.002, 0.002), 5),
                    "lon": round(78.390 + rng.uniform(-0.002, 0.002), 5),
                    "altitude": round(rng.uniform(12.0, 20.0), 1),
                    "zone": zone,
                    "battery": battery,
                },
                "caption": caption,
            }
        )

    return stream, injected_critical


def run_benchmark(num_frames: int = 1000) -> None:
    stream, expected_critical = build_synthetic_stream(num_frames)
    tmp_db = os.path.join(tempfile.gettempdir(), "flytbase_scale_bench.db")
    if os.path.exists(tmp_db):
        try:
            os.remove(tmp_db)
        except PermissionError:
            pass

    processor = VLMProcessor(mode="simulated")
    indexer = FrameIndexer(db_path=tmp_db)
    context_mgr = ContextManager()
    alert_engine = AlertEngine()

    tracemalloc.start()
    t0 = time.perf_counter()

    observations = []
    for record in stream:
        obs = processor.process_frame(record)
        observations.append(obs)
        obs_dict = obs.to_dict()
        ctx = context_mgr.update(obs_dict)
        alert_engine.evaluate(obs_dict, ctx)

    t_process_end = time.perf_counter()
    indexer.index_batch(observations)
    t_index_end = time.perf_counter()

    q_obj_start = time.perf_counter()
    truck_hits = indexer.query_by_object("truck")
    q_obj_ms = (time.perf_counter() - q_obj_start) * 1000

    q_time_start = time.perf_counter()
    night_hits = indexer.query_by_time_range("00:00", "02:00")
    q_time_ms = (time.perf_counter() - q_time_start) * 1000

    q_sem_start = time.perf_counter()
    sem_hits = indexer.semantic_search("person loitering near main gate", top_k=5)
    q_sem_ms = (time.perf_counter() - q_sem_start) * 1000

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    total_sec = t_index_end - t0
    process_sec = t_process_end - t0
    index_sec = t_index_end - t_process_end
    throughput = num_frames / total_sec
    critical_triggered = [a for a in alert_engine.alerts if a.severity == "CRITICAL"]
    recall = (len(critical_triggered) / expected_critical) * 100 if expected_critical else 100.0

    print("\n### FlytBase Scalability & Latency Benchmark (1,000 Frames)\n")
    print("| Metric | Measured Value |")
    print("| :--- | :--- |")
    print(f"| Total Frames Processed | {num_frames} |")
    print(f"| End-to-End Execution Time | {total_sec:.3f} s |")
    print(f"| Pipeline Throughput | {throughput:.1f} frames/sec |")
    print(f"| VLM + Context + Alert Time | {process_sec * 1000:.2f} ms ({(process_sec / num_frames) * 1000:.3f} ms/frame) |")
    print(f"| Batch SQLite Indexing Time | {index_sec * 1000:.2f} ms ({(index_sec / num_frames) * 1000:.3f} ms/frame) |")
    print(f"| SQLite Object Query Latency (`truck`, {len(truck_hits)} hits) | {q_obj_ms:.2f} ms |")
    print(f"| SQLite Time-Window Query (`00:00-02:00`, {len(night_hits)} hits) | {q_time_ms:.2f} ms |")
    print(f"| TF-IDF Semantic Vector Search (top-5, {len(sem_hits)} hits) | {q_sem_ms:.2f} ms |")
    print(f"| Critical Alert Recall on Injected Anomalies | {len(critical_triggered)}/{expected_critical} ({recall:.1f}%) |")
    print(f"| Peak Python Memory Footprint | {peak_bytes / (1024 * 1024):.2f} MB |")

    del indexer
    try:
        if os.path.exists(tmp_db):
            os.remove(tmp_db)
    except PermissionError:
        pass


if __name__ == "__main__":
    run_benchmark(1000)