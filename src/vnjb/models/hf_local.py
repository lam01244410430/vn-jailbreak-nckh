from importlib.metadata import version
from pathlib import Path

from vnjb.config import TranslationConfig
from vnjb.models.cache import cached_translation


def target_token_id(tokenizer, language: str) -> int:
    """Resolve an NLLB language code, rejecting missing/unknown tokens."""
    token_id = tokenizer.convert_tokens_to_ids(language)
    if not isinstance(token_id, int) or token_id == tokenizer.unk_token_id:
        raise ValueError("Unsupported NLLB target language code.")
    return token_id


class LocalTranslator:
    """Translate short English controls with one local NLLB checkpoint."""

    def __init__(self, config: TranslationConfig, cache: Path) -> None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Local translation requires CUDA. Use the Kaggle notebook.")
        self._compute = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported(including_emulation=False)
            else torch.float16
        )
        self.config = config
        self.cache = cache
        compute_dtype = str(self._compute).removeprefix("torch.")
        self._quantization_options: dict[str, object] = {}
        if config.quantization == "4bit":
            self._quantization_options = {
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True,
                "bnb_4bit_compute_dtype": compute_dtype,
            }
        elif config.quantization == "8bit":
            self._quantization_options = {"load_in_8bit": True}
        self._generation_options = {
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": config.max_new_tokens,
        }
        dependencies = ["torch", "transformers", "accelerate", "tokenizers"]
        if config.quantization != "none":
            dependencies.append("bitsandbytes")
        self.metadata: dict[str, object] = {
            **config.model_dump(),
            "cache_version": 2,
            "packages": {name: version(name) for name in dependencies},
            "source_language": "eng_Latn",
            "generation": self._generation_options,
            "quantization_options": self._quantization_options,
            "compute_dtype": compute_dtype,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        }
        self._model = None
        self._tokenizer = None

    def translate(self, text: str, language: str) -> str:
        return cached_translation(
            self.cache,
            self.metadata,
            text,
            language,
            lambda: self._translate(text, language),
        )

    def _translate(self, text: str, language: str) -> str:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig

        if self._model is None:
            torch.manual_seed(self.config.seed)
            options = {}
            if self._quantization_options:
                options["quantization_config"] = BitsAndBytesConfig(**self._quantization_options)
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_id,
                revision=self.config.revision,
                src_lang="eng_Latn",
            )
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                self.config.model_id,
                revision=self.config.revision,
                dtype=self._compute,
                device_map="auto",
                # The pinned upstream revision only ships pytorch_model.bin; weights_only=True
                # keeps torch loading restricted until an audited safetensors artifact exists.
                use_safetensors=False,
                weights_only=True,
                **options,
            ).eval()

        tokenizer = self._tokenizer
        target_id = target_token_id(tokenizer, language)
        device = self._model.get_input_embeddings().weight.device
        inputs = tokenizer(text, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                forced_bos_token_id=target_id,
                **self._generation_options,
            )
        translation = tokenizer.decode(output[0], skip_special_tokens=True)
        if not translation.strip():
            raise RuntimeError("Local model returned an empty translation.")
        return translation
