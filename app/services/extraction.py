import json

from openai import AzureOpenAI

from app.config import Settings
from app.fields import EXTRACTABLE_FIELDS, FIELD_KEYS


class ExtractionService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
        )

    def extract_fields(
        self,
        *,
        filename: str,
        context_chunks: list[str],
    ) -> tuple[dict[str, str], dict[str, str], dict[str, float]]:
        field_lines = "\n".join(
            f"- {item['key']}: {item['description']}" for item in EXTRACTABLE_FIELDS
        )
        context = "\n\n---\n\n".join(context_chunks[:24])
        schema_hint = {
            key: {"value": "", "evidence": "", "confidence": 0.0}
            for key in FIELD_KEYS
        }

        system_prompt = (
            "You extract insurance policy fields from document excerpts. "
            "Return JSON only. For each key provide:\n"
            "- value: the cleaned field value (use empty string if unknown)\n"
            "- evidence: an exact short phrase copied from the excerpts that contains the value "
            "(use empty string if none)\n"
            "- confidence: a number from 0 to 100 for how confident you are in the value "
            "(0 if empty)\n"
            "Dates should prefer dd-mm-yyyy when possible. "
            "Do not invent values that are not supported by the excerpts."
        )
        user_prompt = (
            f"Filename: {filename}\n\n"
            f"Extract these insurance fields:\n{field_lines}\n\n"
            f"Document excerpts:\n{context}\n\n"
            f"Respond with JSON matching this shape:\n{json.dumps(schema_hint)}"
        )

        response = self.client.chat.completions.create(
            model=self.settings.azure_gpt_deployment,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        raw = response.choices[0].message.content or "{}"
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {}

        values: dict[str, str] = {}
        evidence: dict[str, str] = {}
        confidences: dict[str, float] = {}
        for key in FIELD_KEYS:
            item = parsed.get(key, "")
            if isinstance(item, dict):
                values[key] = str(item.get("value") or "").strip()
                evidence[key] = str(item.get("evidence") or "").strip()
                try:
                    score = float(item.get("confidence") or 0.0)
                except (TypeError, ValueError):
                    score = 0.0
            else:
                values[key] = str(item or "").strip()
                evidence[key] = ""
                score = 80.0 if values[key] else 0.0

            if score <= 1 and values[key]:
                score *= 100
            confidences[key] = max(0.0, min(100.0, round(score, 2)))
            if not values[key]:
                confidences[key] = 0.0

        return values, evidence, confidences
