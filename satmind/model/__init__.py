# Modified by the SatMind project from VideoRefer-VideoLLaMA3.
# Updated model registration and checkpoint loading for SatMind.

# Adopted from https://github.com/haotian-liu/LLaVA. Below is the original copyright:
#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


import os
import warnings
import shutil

import torch
from transformers import PretrainedConfig, AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
from transformers.utils import is_flash_attn_2_available

from .projector import load_mm_projector
from .videollama3_qwen2 import Videollama3Qwen2ForCausalLM, Videollama3Qwen2Config


class SatMindConfig(Videollama3Qwen2Config):
    """Public SatMind configuration with legacy-checkpoint compatibility."""

    model_type = "satmind"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model_type = "satmind"


class SatMindForCausalLM(Videollama3Qwen2ForCausalLM):
    """Public SatMind causal language model class."""

    config_class = SatMindConfig


AutoConfig.register("satmind", SatMindConfig, exist_ok=True)
AutoModelForCausalLM.register(SatMindConfig, SatMindForCausalLM, exist_ok=True)


VLLMs = {
    "satmind": SatMindForCausalLM,
    "videollama3_qwen2": Videollama3Qwen2ForCausalLM,
}

VLLMConfigs = {
    "satmind": SatMindConfig,
    "videollama3_qwen2": Videollama3Qwen2Config,
}

def get_default_attn_implementation():
    return "flash_attention_2" if is_flash_attn_2_available() else "sdpa"


def normalize_vllm_model_type(model_type):
    if model_type == "videollama3":
        return "videollama3_qwen2"
    return model_type


def get_vllm_model_class(model_type):
    model_type = normalize_vllm_model_type(model_type)
    if model_type not in VLLMs:
        raise ValueError(f"Unsupported SatMind model type: {model_type}. Available: {', '.join(VLLMs.keys())}")
    return VLLMs[model_type]


def reload_vision_modules_if_needed(model, torch_dtype):
    if not getattr(model.config, "reload_vision_modules_after_load", False):
        return
    model.get_model().initialize_vision_modules(model.config)
    module_device = next(model.parameters()).device
    module_dtype = getattr(model, "dtype", torch_dtype)
    model.get_vision_encoder().to(dtype=module_dtype, device=module_device)
    model.get_mm_projector().to(dtype=module_dtype, device=module_device)
    model.get_model().region_encoder.to(dtype=module_dtype, device=module_device)


def prepare_vllm_config_for_vision(config, model_type, vision_encoder=None, mm_projector_type=None):
    model_type = normalize_vllm_model_type(model_type)
    if model_type not in VLLMs or vision_encoder is None:
        return

    needs_bootstrap = not (hasattr(config, "mm_vision_encoder") or hasattr(config, "vision_encoder"))
    config.mm_vision_encoder = vision_encoder
    config.vision_encoder = vision_encoder
    if mm_projector_type is not None:
        config.mm_projector_type = mm_projector_type
    if not hasattr(config, "mm_vision_select_layer"):
        config.mm_vision_select_layer = -2
    if not hasattr(config, "mm_vision_select_feature"):
        config.mm_vision_select_feature = "patch"
    if not hasattr(config, "pretrain_mm_projector"):
        config.pretrain_mm_projector = None
    if not hasattr(config, "spatial_merge_size"):
        config.spatial_merge_size = 1
    if not hasattr(config, "mm_max_length"):
        config.mm_max_length = 9477
    if not hasattr(config, "use_token_compression"):
        config.use_token_compression = True

    if not hasattr(config, "mm_hidden_size"):
        vision_config = PretrainedConfig.from_pretrained(vision_encoder)
        mm_hidden_size = getattr(vision_config, "hidden_size", None)
        if mm_hidden_size is None:
            raise ValueError(f"Cannot infer hidden_size from vision encoder config: {vision_encoder}")
        config.mm_hidden_size = mm_hidden_size
        needs_bootstrap = True
    if needs_bootstrap:
        config.reload_vision_modules_after_load = True


def load_pretrained_model(model_path, model_base, model_name, load_8bit=False, load_4bit=False, device_map="auto", **kwargs):
    if 'token' in kwargs:
        token = kwargs['token']
    else:
        token = None

    requested_model_type = kwargs.pop("model_type", None)
    requested_model_type = normalize_vllm_model_type(requested_model_type) if requested_model_type is not None else None
    vision_encoder = kwargs.pop("vision_encoder", None)
    mm_projector_type = kwargs.pop("mm_projector_type", None)

    # NOTE: auto device_map by default
    # if want to put model into a single device, you can set device_map={"": "cuda:0"}
    kwargs = {"device_map": device_map, **kwargs}

    if requested_model_type in VLLMConfigs:
        config = VLLMConfigs[requested_model_type].from_pretrained(model_path)
    else:
        config = AutoConfig.from_pretrained(model_path)
    config._attn_implementation = kwargs.pop('attn_implementation', get_default_attn_implementation())
    if not hasattr(config, "mm_attn_implementation"):
        config.mm_attn_implementation = config._attn_implementation
    model_type = requested_model_type or (config.model_type if hasattr(config, "model_type") else "videollama3_qwen2")
    prepare_vllm_config_for_vision(config, model_type, vision_encoder=vision_encoder, mm_projector_type=mm_projector_type)

    torch_dtype = config.torch_dtype if hasattr(config, "torch_dtype") else kwargs.pop('torch_dtype', torch.float16)

    if load_8bit:
        kwargs['load_in_8bit'] = True
    elif load_4bit:
        # NOTE: High-version Transformers will report: """ValueError: You can't pass `load_in_4bit`or `load_in_8bit` as a kwarg when passing `quantization_config` argument at the same time."""
        # kwargs['load_in_4bit'] = True
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
    else:
        kwargs['torch_dtype'] = torch_dtype

    # judge model type
    model_type = normalize_vllm_model_type(model_type)

    # judge pretrain/finetune
    is_alignment = getattr(config, "tune_mm_mlp_adapter", False) or getattr(config, "is_alignment", False)

    # NOTE: lora/qlora model loading
    if (
        'lora' in model_name.lower()
        or 'qlora' in model_name.lower()
        or os.path.exists(os.path.join(model_path, "adapter_config.json"))
    ):
        from peft import PeftConfig

        adapter_config = PeftConfig.from_pretrained(model_path)
        # NOTE: AutoConfig will modify `_name_or_path` property to `model_path` if `model_path` is not None.
        # cfg_pretrained = AutoConfig.from_pretrained(model_path, token=token)
        model_base = model_base if model_base is not None else adapter_config.base_model_name_or_path

        # NOTE: remove qlora training quantization config 
        if hasattr(config, 'quantization_config'):
            del config.quantization_config
        tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False, token=token)
        print('Loading SatMind from the base model...')

        if model_type in VLLMs and (getattr(config, "mm_vision_encoder", None) or getattr(config, "vision_encoder", None)):
            config.reload_vision_modules_after_load = True
        model_cls = get_vllm_model_class(model_type)
        model = model_cls.from_pretrained(model_base, low_cpu_mem_usage=True, config=config, **kwargs)
        reload_vision_modules_if_needed(model, torch_dtype)

        token_num, tokem_dim = model.lm_head.out_features, model.lm_head.in_features
        if model.lm_head.weight.shape[0] != token_num:
            model.lm_head.weight = torch.nn.Parameter(torch.empty(token_num, tokem_dim, device=model.device, dtype=model.dtype))
            model.model.embed_tokens.weight = torch.nn.Parameter(torch.empty(token_num, tokem_dim, device=model.device, dtype=model.dtype))

        print('Loading additional SatMind weights...')
        if os.path.exists(os.path.join(model_path, 'non_lora_trainables.bin')):
            non_lora_trainables = torch.load(os.path.join(model_path, 'non_lora_trainables.bin'), map_location='cpu')
        else:
            # this is probably from HF Hub
            from huggingface_hub import hf_hub_download
            def load_from_hf(repo_id, filename, subfolder=None):
                cache_file = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    subfolder=subfolder)
                return torch.load(cache_file, map_location='cpu')
            non_lora_trainables = load_from_hf(model_path, 'non_lora_trainables.bin')
        non_lora_trainables = {(k[11:] if k.startswith('base_model.') else k): v for k, v in non_lora_trainables.items()}
        if any(k.startswith('model.model.') for k in non_lora_trainables):
            non_lora_trainables = {(k[6:] if k.startswith('model.') else k): v for k, v in non_lora_trainables.items()}
        model.load_state_dict(non_lora_trainables, strict=False)

        from peft import PeftModel
        print('Loading LoRA weights...')
        model = PeftModel.from_pretrained(model, model_path)
        print('Merging LoRA weights...')
        model = model.merge_and_unload()
        print('Model is loaded...')
    elif model_base is not None or '-base' in model_name.lower() or is_alignment:
        # NOTE: Base/Pretrain model loading
        print('Loading SatMind from the base model...')
        cfg_pretrained = PretrainedConfig.from_pretrained(model_path, token=token)
        # NOTE: AutoConfig will modify `_name_or_path` property to `model_path` if `model_path` is not None.
        # cfg_pretrained = AutoConfig.from_pretrained(model_path, token=token)
        model_base = model_base if model_base is not None else cfg_pretrained._name_or_path

        tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False, token=token)

        model_cls = get_vllm_model_class(model_type)
        model = model_cls.from_pretrained(model_base, low_cpu_mem_usage=True, config=config, **kwargs)

        # NOTE; loading vision-language projector
        # * old codes for loading local mm_projector.bin
        # mm_projector_weights = torch.load(os.path.join(model_path, 'mm_projector.bin'), map_location='cpu')
        # mm_projector_weights = {k: v.to(torch.float16) for k, v in mm_projector_weights.items()}
        # model.load_state_dict(mm_projector_weights, strict=False)
        # * new codes which supports loading mm_projector.bin both offline and online 
        mm_projector_weights = load_mm_projector(model_path, token=token)
        model.load_state_dict(mm_projector_weights, strict=False)
    elif model_type in VLLMs:
        # NOTE: SFT model loading
        print(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, token=token)

        model_cls = get_vllm_model_class(model_type)
        model = model_cls.from_pretrained(model_path, low_cpu_mem_usage=True, config=config, **kwargs)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, token=token)
        model = AutoModelForCausalLM.from_pretrained(model_path, config=config, **kwargs)

    processor = None

    if model_type in VLLMs:
        reload_vision_modules_if_needed(model, torch_dtype)
        vision_encoder = model.get_vision_encoder()
        processor = vision_encoder.image_processor

    if hasattr(model.config, "max_sequence_length"):
        context_len = model.config.max_sequence_length
    else:
        context_len = 2048

    return tokenizer, model, processor, context_len
