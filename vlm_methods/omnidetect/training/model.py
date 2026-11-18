"""Word classifier adapted with the bundled ms-swift LoRA interface."""
from pathlib import Path
import sys
import torch
from torch import nn
from omnidetect.shared.model import WordDetector

def build(model_path, config, device, checkpoint=None):
    vendor = Path(__file__).resolve().parents[3]/'third_party/ms-swift'
    assert (vendor/'swift').is_dir(), vendor
    sys.path.insert(0, str(vendor))
    import swift
    from swift import Swift
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import Qwen3_5Model
    assert Path(swift.__file__).resolve().is_relative_to(vendor.resolve())
    backbone, info = Qwen3_5Model.from_pretrained(model_path, dtype=torch.bfloat16,
        device_map={'': device}, local_files_only=True, attn_implementation='sdpa', output_loading_info=True)
    assert not any(info.get(k) for k in ['missing_keys', 'mismatched_keys', 'error_msgs']), info
    assert all(k.startswith(('lm_head.', 'mtp.')) for k in info.get('unexpected_keys', [])), info
    backbone.requires_grad_(False)
    backbone.config.use_cache = False
    backbone.config.text_config.use_cache = False
    backbone.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model = WordDetector(backbone)
    targets = [n for n, m in model.named_modules()
               if n.startswith('backbone.language_model.layers.') and isinstance(m, nn.Linear)]
    assert {int(n.split('.')[3]) for n in targets} == set(range(backbone.config.text_config.num_hidden_layers))
    lora = LoraConfig(r=config['lora_rank'], lora_alpha=config['lora_alpha'],
        lora_dropout=config['lora_dropout'], target_modules=targets,
        modules_to_save=['word_head'], bias='none', task_type=None)
    model = Swift.prepare_model(model, lora)
    if checkpoint:
        state = load_file(str(Path(checkpoint)/'adapter_model.safetensors'))
        set_peft_model_state_dict(model, dict(state))
        actual = get_peft_model_state_dict(model)
        assert state.keys() == actual.keys(), 'Checkpoint architecture differs'
        assert all(torch.equal(v.cpu(), state[k]) for k, v in actual.items()), 'Checkpoint load mismatch'
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all('lora_' in n or 'word_head.modules_to_save' in n for n in trainable)
    assert any('word_head' in n for n in trainable)
    inference = dict(backbone=Path(model_path).name,
        hidden_size=backbone.config.text_config.hidden_size,
        num_hidden_layers=backbone.config.text_config.num_hidden_layers,
        lora_rank=config['lora_rank'], lora_alpha=config['lora_alpha'], lora_dropout=0.,
        threshold=config['threshold'], max_image_pixels=config['max_image_pixels'],
        max_sequence_length=config['max_sequence_length'])
    return model, inference
