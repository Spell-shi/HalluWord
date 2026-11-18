"""Inference-only Qwen backbone with LoRA and a word-level binary head."""
from pathlib import Path
import json
import torch
from torch import nn

class WordDetector(nn.Module):
    def __init__(self,backbone):
        super().__init__();self.backbone=backbone;self.config=backbone.config
        self.word_head=nn.Linear(self.config.text_config.hidden_size,1,dtype=torch.float32,device=next(backbone.parameters()).device)
    def get_input_embeddings(self):return self.backbone.get_input_embeddings()
    def forward(self,word_positions,**kwargs):
        h=self.backbone(**kwargs,use_cache=False,return_dict=True).last_hidden_state
        assert h.shape[0]==1
        return self.word_head(h[0,word_positions].float()).squeeze(-1).float()

def load_model(model_path,weights,config,device):
    from transformers import Qwen3_5Model
    from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
    from safetensors.torch import load_file
    backbone,info=Qwen3_5Model.from_pretrained(model_path,dtype=torch.bfloat16,device_map={'':device},local_files_only=True,attn_implementation='sdpa',output_loading_info=True)
    assert not info.get('missing_keys') and not info.get('mismatched_keys') and not info.get('error_msgs'),info
    assert all(k.startswith(('lm_head.','mtp.')) for k in info.get('unexpected_keys',[])),info
    assert backbone.config.text_config.hidden_size==config['hidden_size']
    assert backbone.config.text_config.num_hidden_layers==config['num_hidden_layers']
    backbone.requires_grad_(False);backbone.config.use_cache=False;backbone.config.text_config.use_cache=False
    model=WordDetector(backbone)
    targets=[n for n,m in model.named_modules() if n.startswith('backbone.language_model.layers.') and isinstance(m,nn.Linear)]
    assert {int(n.split('.')[3]) for n in targets}==set(range(config['num_hidden_layers']))
    adapter=LoraConfig(r=config['lora_rank'],lora_alpha=config['lora_alpha'],lora_dropout=0.,target_modules=targets,modules_to_save=['word_head'],bias='none',task_type=None)
    model=get_peft_model(model,adapter)
    state=load_file(str(Path(weights)/'adapter_model.safetensors'))
    set_peft_model_state_dict(model,dict(state));actual=get_peft_model_state_dict(model)
    assert state.keys()==actual.keys(),'Adapter/head keys do not match'
    assert any('word_head' in k for k in state)
    assert all(torch.equal(v.detach().cpu(),state[k]) for k,v in actual.items()),'Adapter/head load mismatch'
    del state,actual
    model.requires_grad_(False);model.eval()
    return model
