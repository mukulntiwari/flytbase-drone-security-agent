import os
from dotenv import load_dotenv

load_dotenv()

PROPERTY_ZONES = [
    "Main Gate",
    "Garage",
    "Perimeter North",
    "Perimeter South",
    "Warehouse",
    "Docking Station",
]

QUIET_HOURS_START = 23
QUIET_HOURS_END = 5
LOITERING_FRAME_THRESHOLD = 3
REPEAT_VEHICLE_THRESHOLD = 2
LOW_BATTERY_THRESHOLD = 20

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

VLM_MODES = ("simulated", "api_vlm", "local_blip_clip")
DEFAULT_VLM_MODE = "simulated"

DB_PATH = "data/drone_index.db"
SAMPLE_STREAM_PATH = "data/sample_stream.json"

CLIP_SECURITY_LABELS = [
    "a person loitering near a gate at night",
    "a blue pickup truck or Ford F150",
    "a commercial delivery van",
    "a parked passenger car",
    "an empty driveway or property perimeter",
    "a person carrying a package or object",
    "suspicious activity near a fence or garage",
]