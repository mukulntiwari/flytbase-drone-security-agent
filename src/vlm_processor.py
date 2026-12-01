from dataclasses import dataclass, field, asdict
import re
import time
from typing import Any, Dict, List
import config


@dataclass
class FrameObservation:
    frame_id: str
    timestamp: str
    zone: str
    telemetry: Dict[str, Any]
    caption: str
    detected_objects: List[str] = field(default_factory=list)
    confidence: float = 0.95
    latency_ms: float = 0.0
    mode: str = "simulated"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VLMProcessor:
    def __init__(self, mode: str = config.DEFAULT_VLM_MODE):
        if mode not in config.VLM_MODES:
            raise ValueError(f"Unsupported mode: {mode}. Choose from {config.VLM_MODES}")
        self.mode = mode
        self._blip_processor = None
        self._blip_model = None
        self._clip_processor = None
        self._clip_model = None

    def _extract_objects_from_text(self, caption: str) -> List[str]:
        text = caption.lower()
        found = set()

        patterns = {
            "blue ford f150": [r"blue\s+ford\s+f[- ]?150"],
            "truck": [r"\btruck\b", r"pickup", r"ford\s+f[- ]?150"],
            "delivery van": [r"delivery\s+van"],
            "van": [r"\bvan\b"],
            "sedan": [r"\bsedan\b", r"\bcar\b"],
            "vehicle": [r"ford\s+f[- ]?150", r"\btruck\b", r"\bvan\b", r"\bsedan\b", r"\bcar\b", r"\bsuv\b"],
            "person": [r"\bperson\b", r"\bman\b", r"\bwoman\b", r"\bworker\b", r"\bcourier\b", r"\bgardener\b", r"\bintruder\b"],
            "loitering": [r"loiter", r"pacing", r"standing\s+near"],
            "bicycle": [r"\bbicycle\b", r"\bbike\b"],
            "package": [r"\bpackage\b", r"\bparcel\b"],
            "dog": [r"\bdog\b"],
            "flashlight": [r"flashlight"],
        }

        for label, regex_list in patterns.items():
            for pattern in regex_list:
                if re.search(pattern, text):
                    found.add(label)
                    break

        return sorted(found)

    def _load_local_models(self) -> None:
        if self._blip_model is not None and self._clip_model is not None:
            return
        from transformers import (
            BlipForConditionalGeneration,
            BlipProcessor,
            CLIPModel,
            CLIPProcessor,
        )
        self._blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self._blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        self._clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self._clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")

    def process_simulated(self, record: Dict[str, Any]) -> FrameObservation:
        start = time.perf_counter()
        telemetry = record.get("telemetry") or {}
        zone = str(telemetry.get("zone", "Unknown"))
        caption = str(record.get("caption", "")).strip()
        objects = self._extract_objects_from_text(caption)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 3)

        return FrameObservation(
            frame_id=str(record.get("frame_id", "FRM-UNKNOWN")),
            timestamp=str(record.get("timestamp", "00:00")),
            zone=zone,
            telemetry=telemetry,
            caption=caption,
            detected_objects=objects,
            confidence=0.95 if caption else 0.0,
            latency_ms=elapsed_ms,
            mode="simulated",
        )

    def process_local_blip_clip(
        self,
        image_path: str,
        frame_id: str,
        timestamp: str,
        telemetry: Dict[str, Any],
    ) -> FrameObservation:
        start = time.perf_counter()
        import torch
        from PIL import Image

        self._load_local_models()
        image = Image.open(image_path).convert("RGB")

        blip_inputs = self._blip_processor(image, return_tensors="pt")
        with torch.no_grad():
            blip_output = self._blip_model.generate(**blip_inputs, max_new_tokens=40)
        caption = self._blip_processor.decode(blip_output[0], skip_special_tokens=True)

        clip_inputs = self._clip_processor(
            text=config.CLIP_SECURITY_LABELS,
            images=image,
            return_tensors="pt",
            padding=True,
        )
        with torch.no_grad():
            clip_outputs = self._clip_model(**clip_inputs)
            probs = clip_outputs.logits_per_image.softmax(dim=1)[0]

        best_idx = int(torch.argmax(probs).item())
        best_conf = round(float(probs[best_idx].item()), 4)
        best_tag = config.CLIP_SECURITY_LABELS[best_idx]

        combined_caption = f"{caption} [CLIP match: {best_tag}]"
        objects = self._extract_objects_from_text(combined_caption)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        return FrameObservation(
            frame_id=frame_id,
            timestamp=timestamp,
            zone=str(telemetry.get("zone", "Unknown")),
            telemetry=telemetry,
            caption=combined_caption,
            detected_objects=objects,
            confidence=best_conf,
            latency_ms=elapsed_ms,
            mode="local_blip_clip",
        )

    def process_api_vlm(self, record: Dict[str, Any]) -> FrameObservation:
        start = time.perf_counter()
        telemetry = record.get("telemetry") or {}
        zone = str(telemetry.get("zone", "Unknown"))
        raw_caption = str(record.get("caption", "")).strip()

        if not config.GROQ_API_KEY or not raw_caption:
            obs = self.process_simulated(record)
            obs.mode = "api_vlm_fallback"
            return obs

        try:
            from langchain_groq import ChatGroq

            llm = ChatGroq(
                model=config.DEFAULT_GROQ_MODEL,
                api_key=config.GROQ_API_KEY,
                temperature=0.0,
            )
            prompt = (
                "Rewrite this drone camera frame into one concise security log caption "
                f"(zone: {zone}, time: {record.get('timestamp', '00:00')}): {raw_caption}"
            )
            response = llm.invoke(prompt)
            refined_caption = str(response.content).strip() or raw_caption
        except Exception:
            refined_caption = raw_caption

        objects = self._extract_objects_from_text(f"{raw_caption} {refined_caption}")
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        return FrameObservation(
            frame_id=str(record.get("frame_id", "FRM-UNKNOWN")),
            timestamp=str(record.get("timestamp", "00:00")),
            zone=zone,
            telemetry=telemetry,
            caption=refined_caption,
            detected_objects=objects,
            confidence=0.92,
            latency_ms=elapsed_ms,
            mode="api_vlm",
        )

    def process_frame(self, record: Dict[str, Any]) -> FrameObservation:
        if self.mode == "simulated":
            return self.process_simulated(record)
        if self.mode == "api_vlm":
            return self.process_api_vlm(record)
        return self.process_local_blip_clip(
            image_path=record["image_path"],
            frame_id=str(record.get("frame_id", "FRM-IMG")),
            timestamp=str(record.get("timestamp", "00:00")),
            telemetry=record.get("telemetry") or {},
        )