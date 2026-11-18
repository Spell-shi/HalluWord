import torch
from torch import nn

RESNET_CONFIG = {'depths': [3, 4, 6, 3],
 'downsample_in_bottleneck': False,
 'downsample_in_first_stage': False,
 'embedding_size': 64,
 'hidden_act': 'relu',
 'hidden_sizes': [256, 512, 1024, 2048],
 'layer_type': 'bottleneck',
 'num_channels': 3,
 'out_features': ['stage4'],
 'out_indices': [4]}

VISUALBERT_CONFIG = {'attention_probs_dropout_prob': 0.1,
 'bos_token_id': 0,
 'bypass_transformer': False,
 'eos_token_id': 2,
 'hidden_act': 'gelu',
 'hidden_dropout_prob': 0.1,
 'hidden_size': 768,
 'initializer_range': 0.02,
 'intermediate_size': 3072,
 'layer_norm_eps': 1e-12,
 'max_position_embeddings': 512,
 'num_attention_heads': 12,
 'num_hidden_layers': 12,
 'pad_token_id': 1,
 'special_visual_initialize': True,
 'type_vocab_size': 2,
 'visual_embedding_dim': 2048,
 'vocab_size': 30522}

class HalLocalizer(nn.Module):
    """Released cvpr25_halloc all_head architecture; post-token LLaVA mid-layer input."""
    def __init__(self, D=4096):
        super().__init__()
        from transformers import ResNetModel, VisualBertModel, ResNetConfig, VisualBertConfig
        self.proj=nn.Linear(D,768)
        self.vision_encoder=ResNetModel(ResNetConfig(**RESNET_CONFIG))
        self.vision_proj=nn.Linear(2048*7*7,2048)
        self.multimodal_encoder=VisualBertModel(VisualBertConfig(**VISUALBERT_CONFIG))
        self.all_head=nn.Linear(768,2)
    def forward(self,x,mask,pixels):
        v=self.vision_encoder(pixel_values=pixels).last_hidden_state.flatten(1)
        v=self.vision_proj(v).unsqueeze(1)
        vm=torch.ones(v.shape[:2],device=v.device,dtype=torch.long)
        h=self.multimodal_encoder(inputs_embeds=self.proj(x.float()),attention_mask=mask,
            visual_embeds=v,visual_token_type_ids=vm,visual_attention_mask=vm).last_hidden_state
        return self.all_head(h[:,:-1])


def build_image_processor():
    from transformers import ConvNextImageProcessor
    return ConvNextImageProcessor(**{'crop_pct': 0.875,
 'do_normalize': True,
 'do_rescale': True,
 'do_resize': True,
 'image_mean': [0.485, 0.456, 0.406],
 'image_std': [0.229, 0.224, 0.225],
 'resample': 3,
 'rescale_factor': 0.00392156862745098,
 'size': {'shortest_edge': 224}})
