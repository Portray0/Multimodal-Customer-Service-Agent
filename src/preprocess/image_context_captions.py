"""Build image caption records from nearby manual text."""
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional


SUPPORTED_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp")


def _clean_context_text(text: str) -> str:
    text = re.sub(r"\[IMG:[^\]]+\]", " ", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _find_image_file(image_dir: str, image_id: str) -> Optional[Path]:
    root = Path(image_dir)
    for ext in SUPPORTED_IMAGE_EXTS:
        candidate = root / f"{image_id}{ext}"
        if candidate.exists():
            return candidate
    matches = list(root.rglob(f"{image_id}.*"))
    for match in matches:
        if match.suffix.lower() in SUPPORTED_IMAGE_EXTS:
            return match
    return None


def build_image_context_captions(
    chunks_path: str,
    image_dir: str,
    output_path: str,
    max_chars_per_image: int = 1400,
) -> List[Dict]:
    """Create caption-like records from chunks that reference each image."""
    by_image: Dict[str, Dict] = {}
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            source = item.get("source") or ""
            image_ids = item.get("related_images") or []
            if isinstance(image_ids, str):
                try:
                    image_ids = json.loads(image_ids)
                except json.JSONDecodeError:
                    image_ids = []
            if not image_ids:
                continue

            context = _clean_context_text(item.get("content") or "")
            if not context:
                continue

            for image_id in image_ids:
                image_id = str(image_id)
                entry = by_image.setdefault(
                    image_id,
                    {
                        "image_id": image_id,
                        "manual_source": source,
                        "contexts": [],
                    },
                )
                if source and not entry.get("manual_source"):
                    entry["manual_source"] = source
                if context not in entry["contexts"]:
                    entry["contexts"].append(context)

    records: List[Dict] = []
    for image_id in sorted(by_image):
        entry = by_image[image_id]
        chunks: List[str] = []
        used = 0
        for context in entry["contexts"]:
            remaining = max_chars_per_image - used
            if remaining <= 0:
                break
            snippet = context[:remaining]
            chunks.append(snippet)
            used += len(snippet)

        image_file = _find_image_file(image_dir, image_id)
        image_filename = image_file.name if image_file else f"{image_id}.jpg"
        image_path = str(image_file) if image_file else os.path.join(image_dir, image_filename)
        caption = "\n".join(chunks).strip()
        if not caption:
            continue
        records.append(
            {
                "image_id": image_id,
                "image_filename": image_filename,
                "image_path": image_path,
                "manual_source": entry.get("manual_source", ""),
                "caption": caption,
                "caption_source": "manual_context",
            }
        )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"Built {len(records)} image context captions -> {output_path}")
    return records
