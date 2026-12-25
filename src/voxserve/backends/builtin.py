"""The backends that ship with voxserve."""

from voxserve.backends.registry import Registry
from voxserve.backends.types import Leg

_PACKAGE = "voxserve.backends"

BUILTIN = {
    (Leg.ASR, "onnx"): "asr_onnx:OnnxAsr",
    (Leg.ASR, "transformers"): "asr_transformers:TransformersAsr",
    (Leg.ASR, "vllm"): "vllm_pending:VllmAsr",
    (Leg.LLM, "openai_compatible"): "llm_openai:OpenAiCompatibleLlm",
    (Leg.LLM, "vllm"): "vllm_pending:VllmLlm",
    (Leg.TTS, "onnx"): "tts_onnx:OnnxTts",
    (Leg.TTS, "transformers"): "tts_transformers:TransformersTts",
}


def default_registry() -> Registry:
    registry = Registry()
    for (leg, name), target in BUILTIN.items():
        registry.register(leg, name, f"{_PACKAGE}.{target}")
    return registry
