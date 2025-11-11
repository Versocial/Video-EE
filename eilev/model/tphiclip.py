
import logging

from eilev.data.frame import ContextFrameSampler
logger = logging.getLogger(__name__)
from torch.nn.utils.rnn import pad_sequence
from functools import partial
from dataclasses import dataclass
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Any, Tuple
from slowfast.models.video_model_builder import  MViT
from pytorchvideo.losses.soft_target_cross_entropy import (
    SoftTargetCrossEntropyLoss,
)
from eilev.model.utils import yaml
from yacs.config import CfgNode
from slowfast.config.defaults import get_cfg

from slowfast.utils.checkpoint import load_checkpoint
import copy

from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    PretrainedConfig,
    Blip2Config,
    Blip2ForConditionalGeneration,
    Blip2QFormerModel,
    Blip2VisionModel,
)
from transformers.modeling_outputs import (
    BaseModelOutputWithPooling,
    BaseModelOutputWithPoolingAndCrossAttentions,
)
from transformers.models.blip_2.modeling_blip_2 import (
    Blip2ForConditionalGenerationModelOutput,
)
from pytorchvideo.losses.soft_target_cross_entropy import (
    SoftTargetCrossEntropyLoss,
)

from torch.utils.tensorboard import SummaryWriter


class DynamicWeightedLoss(nn.Module):
    def __init__(self, num=2):
        super(DynamicWeightedLoss, self).__init__()
        params = torch.ones(num, requires_grad=True)
        self.params = torch.nn.Parameter(params) 
        self.log_writer = SummaryWriter()
        self.time_counter = 0
        self.log_batch_size = 16
        self.loss_batch_sum =None
        self.classify_loss_weight = 0.7
        self.loss_weight = 1-self.classify_loss_weight
        self.eval_counter = 0

    def forward(self, *x):
        loss_sum = 0
        if self.loss_batch_sum ==None:
            self.loss_batch_sum =[0.0]*(len(x)+1)
        for i, loss in enumerate(x):
            loss_sum += 0.5 / (self.params[i] ** 2) * loss 
            + torch.log(1 + self.params[i] ** 2)
            

        for i in range(len(x)):
            self.loss_batch_sum[i+1]+=float(x[i])
        self.loss_batch_sum[0]+=float(loss_sum)
        
        if loss_sum.grad_fn is not None:    
            self.time_counter+=1
            prefix=''
            counter=self.time_counter
        else:
            self.eval_counter+=1
            prefix='ev_'
            counter=self.eval_counter

        if  x[0].grad_fn is not None and  self.time_counter%self.log_batch_size ==0:
            self.log_writer.add_scalar(f'Loss/srl_{self.log_batch_size}', float(self.loss_batch_sum[1])/self.loss_weight, self.time_counter//self.log_batch_size)
            self.log_writer.add_scalar(f'Loss/ev_{self.log_batch_size}', float(self.loss_batch_sum[2])/self.classify_loss_weight, self.time_counter//self.log_batch_size)
            self.log_writer.add_scalar(f'Loss/total_{self.log_batch_size}', float(self.loss_batch_sum[0]), self.time_counter//self.log_batch_size)
            self.loss_batch_sum =[0.0]*(len(x)+1)
        self.log_writer.add_scalar(f'{prefix}Loss/srl', float(x[0])/self.loss_weight, counter)
        self.log_writer.add_scalar(f'{prefix}Loss/ev', float(x[1])/self.classify_loss_weight, counter)
        self.log_writer.add_scalar(f'{prefix}Loss/total', float(loss_sum), counter)
        
        return loss_sum

class MViT_FeatModel(MViT):#MViT v1/
    def __init__(self, cfg):    
        self.cfg_yacs=CfgNode(cfg)
        super().__init__(self.cfg_yacs)

    def forward_features(self, x):
        x = x[0]
        # print("x.shape,before",x.shape,"T",self.T)
        
        x, bcthw = self.patch_embed(x) #V: convolution channelIn:3,channelOut:96
        # print("x.shape,bcthw",x.shape,bcthw)
        bcthw = list(bcthw)
        # print("list_bcthw",len(bcthw),bcthw)
        if len(bcthw) == 4:  # Fix bcthw in case of 4D tensor
            bcthw.insert(2, torch.tensor(self.T))
        # print("list_bcthw",len(bcthw),bcthw)
        T, H, W = bcthw[-3], bcthw[-2], bcthw[-1]
        assert len(bcthw) == 5 and (T, H, W) == (self.T, self.H, self.W), f"{bcthw} !={(self.T, self.H, self.W)}"
        B, N, C = x.shape
        # print("x.shape,bcthw, T, H, W, B, N, C ",x.shape,bcthw,T, H, W,B, N, C  )


        s = 1 if self.cls_embed_on else 0
        if self.use_fixed_sincos_pos:
            x += self.pos_embed[:, s:, :]  # s: on/off cls token
        # print("x.shape,1",x.shape)

        if self.cls_embed_on:
            cls_tokens = self.cls_token.expand(
                B, -1, -1
            )  # stole cls_tokens impl from Phil Wang, thanks
            if self.use_fixed_sincos_pos:
                cls_tokens = cls_tokens + self.pos_embed[:, :s, :]
            x = torch.cat((cls_tokens, x), dim=1)
        # print("x.shape,2",x.shape)

        if self.use_abs_pos:
            if self.sep_pos_embed:
                pos_embed = self.pos_embed_spatial.repeat(
                    1, self.patch_dims[0], 1
                ) + torch.repeat_interleave(
                    self.pos_embed_temporal,
                    self.patch_dims[1] * self.patch_dims[2],
                    dim=1,
                )
                if self.cls_embed_on:
                    pos_embed = torch.cat([self.pos_embed_class, pos_embed], 1)
                x += self._get_pos_embed(pos_embed, bcthw)
            else:
                x += self._get_pos_embed(self.pos_embed, bcthw)
        if self.drop_rate:
            x = self.pos_drop(x)
        if self.norm_stem:
            x = self.norm_stem(x)
        thw = [T, H, W]
        if self.enable_rev:
            x = self._forward_reversible(x)

        else:
            for blk in self.blocks:
                x, thw = blk(x, thw)

            if self.enable_detection:
                assert not self.enable_rev

                x = self.norm(x)
                if self.cls_embed_on:
                    x = x[:, 1:]

                B, _, C = x.shape
                x = x.transpose(1, 2).reshape(B, C, thw[0], thw[1], thw[2])

                x = self.head([x], bboxes)

            else:
                if self.use_mean_pooling:
                    if self.cls_embed_on:
                        x = x[:, 1:]
                    x = x.mean(1)
                    x = self.norm(x)
                elif self.cls_embed_on:
                    x = self.norm(x)
                    x = x[:, 0]
                else:  # this is default, [norm->mean]
                    x = self.norm(x)
                    x = x.mean(1)
                x = self.head(x)
        return x


    def forward(self, x):
        assert not self.enable_rev
        
        # if self.enable_detection:
        #     assert not self.enable_rev
        #     x = self.head([x], bboxes)
        # else:...
        # print("forward(self, x)",x.shape,len([x]))
        x = self.head([x])

        return x


class VideoBlipVisionModel(Blip2VisionModel):
    """A simple, augmented version of Blip2VisionModel to handle multiple
    videos."""

    def forward(
        self,
        pixel_values: torch.FloatTensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
    ) -> tuple | BaseModelOutputWithPooling:
        """Flatten `pixel_values` along the batch and time dimension, pass it
        through the original vision model, then unflatten it back.

        :param pixel_values: a tensor of shape
            (num_videos, channel, time, height, width)

        :returns:
            last_hidden_state: a tensor of shape
                (num_videos, time * seq_len, hidden_size)
            pooler_output: a tensor of shape (num_videos, time, hidden_size)
            hidden_states:
                a tuple of tensors of shape
                (num_videos, time * seq_len, hidden_size),
                one for the output of the embeddings + one for each layer
            attentions:
                a tuple of tensors of shape
                (num_videos, time, num_heads, seq_len, seq_len),
                one for each layer
        """
        if pixel_values is None:
            raise ValueError("You have to specify pixel_values")
        num_videos, _, time, _, _ = pixel_values.size()

        # flatten along the video and time dimension to create a tensor of shape
        # (num_videos * time, channel, height, width)
        flat_pixel_values = pixel_values.permute(0, 2, 1, 3, 4).flatten(end_dim=1)

        vision_outputs: BaseModelOutputWithPooling = super().forward(
            pixel_values=flat_pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        # now restore the original dimensions
        # vision_outputs.last_hidden_state is of shape
        # (num_videos * time, seq_len, hidden_size)
        seq_len = vision_outputs.last_hidden_state.size(1)
        last_hidden_state = vision_outputs.last_hidden_state.view(
            num_videos, time * seq_len, -1
        )
        # vision_outputs.pooler_output is of shape
        # (num_videos * time, hidden_size)
        pooler_output = vision_outputs.pooler_output.view(num_videos, time, -1)
        # hidden_states is a tuple of tensors of shape
        # (num_videos * time, seq_len, hidden_size)
        hidden_states = (
            tuple(
                hidden.view(num_videos, time * seq_len, -1)
                for hidden in vision_outputs.hidden_states
            )
            if vision_outputs.hidden_states is not None
            else None
        )
        # attentions is a tuple of tensors of shape
        # (num_videos * time, num_heads, seq_len, seq_len)
        attentions = (
            tuple(
                hidden.view(num_videos, time, -1, seq_len, seq_len)
                for hidden in vision_outputs.attentions
            )
            if vision_outputs.attentions is not None
            else None
        )
        if return_dict:
            return BaseModelOutputWithPooling(
                last_hidden_state=last_hidden_state,
                pooler_output=pooler_output,
                hidden_states=hidden_states,
                attentions=attentions,
            )
        return (last_hidden_state, pooler_output, hidden_states, attentions)

class TpHiclipConfig(Blip2Config):
    def __init__(self, video_backbone_config=None, video_event_classifier_config=None, **kwargs):
        super().__init__(**kwargs)
        if video_backbone_config is None:
            video_backbone_config = "videobackbone/configs/MVITv2_S_16x4.yaml"
            print(f"video_backbone_config_node is None. defaultly set it as {video_backbone_config}.")
            logger.info(f"video_backbone_config_node is None. defaultly set it as {video_backbone_config}.")
            
            # if 'video_backbone_config_node' in self:
            #     print("video_backbone_config_node",type(self.video_backbone_config_node),self.video_backbone_config_node)
          
        self.video_backbone_config_node = get_cfg()
        self.video_backbone_config_node.merge_from_file(video_backbone_config)
        video_backbone_config = yaml.safe_load(self.video_backbone_config_node.dump())
        self.video_backbone_config_node = CfgNode({k: v for k, v in video_backbone_config.items()})

        if video_event_classifier_config is None:
            print("video_event_classifier is None. initializing it with default values.")
            video_event_classifier_config = {}            
            logger.info("video_event_classifier is None. initializing it with default values.")
        print(kwargs)
        self.video_event_classifier_config= PretrainedConfig(**video_event_classifier_config)
        

@dataclass
class TpHiclipForConditionalGenerationModelOutput(Blip2ForConditionalGenerationModelOutput):
    """
    Class defining the outputs of [`Blip2ForConditionalGeneration`].

    Args:
        loss (`torch.FloatTensor`, *optional*, returned when `labels` is provided, `torch.FloatTensor` of shape `(1,)`):
            Language modeling loss from the language model.
        logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, config.vocab_size)`):
            Prediction scores of the language modeling head of the language model.
        vision_outputs (`BaseModelOutputWithPooling`):
            Outputs of the vision encoder.
        qformer_outputs (`BaseModelOutputWithPoolingAndCrossAttentions`):
            Outputs of the Q-Former (Querying Transformer).
        language_model_outputs (`CausalLMOutputWithPast` or `Seq2SeqLMOutput`):
            Outputs of the language model.
    """

    loss: Optional[Tuple[torch.FloatTensor]] = None
    llm_loss: Optional[Tuple[torch.FloatTensor]] = None
    classify_loss: Optional[Tuple[torch.FloatTensor]] = None
    logits: Optional[Tuple[torch.FloatTensor]] = None
    vision_outputs: Optional[torch.FloatTensor] = None
    qformer_outputs: Optional[Tuple[torch.FloatTensor]] = None
    language_model_outputs: Optional[Tuple[torch.FloatTensor]] = None
    classify_outputs: Optional[Tuple[torch.FloatTensor]] = None
    classify_outputs_values: Optional[Tuple[torch.FloatTensor]] = None

    def to_tuple(self) -> Tuple[Any]:
        return tuple(
            self[k]
            if k not in ["vision_outputs", "qformer_outputs", "language_model_outputs","classify_outputs","classify_outputs_values"]
            else getattr(self, k).to_tuple()
            for k in self.keys()
        )

class TpHiclipForConditionalGeneration(Blip2ForConditionalGeneration):
    config_class = TpHiclipConfig
    base_model_prefix = "TpHiclip"
    def __init__(self, config: TpHiclipConfig) -> None:
        # HACK: we call the grandparent super().__init__() to bypass
        # Blip2ForConditionalGeneration.__init__() so we can replace
        # self.vision_model
        self.topk: int = 8
        self.topk_video_examples :int =3
        self.num_classes: int = 1561
        self.prompts_input_ids: torch.Tensor | None = None, # prompts for all events/verbs
        self.prompts_attention_masks: torch.Tensor |None = None,
        self.prefix_input_ids: torch.Tensor | None = None, # prompts for all events/verbs
        self.prefix_attention_mask: torch.Tensor |None = None,
        self.padding_input_ids = 1
        self.padding_label =-100
        self.padding_attention_masks = 0
        self.classify_loss_weight = 0.7
        self.interval_blip_frame = 4
        self.language_input_max_length = 1152
        din = 768
        
        super(Blip2ForConditionalGeneration, self).__init__(config)
        self.dynamicWeightedLoss=DynamicWeightedLoss()

        # with open("trash/test_video_bkcfg",'w') as f:
        #     f.write(str(config.video_backbone_config_node))
        self.video_backbone = MViT_FeatModel(
            config.video_backbone_config_node
        )
        self.video_event_classifier = nn.Sequential(
            *[nn.Linear(din, din // 2), nn.ReLU(), nn.Linear(din // 2, self.num_classes)]
        )
        self.vision_model = VideoBlipVisionModel(config.vision_config)

        self.query_tokens = nn.Parameter(
            torch.zeros(1, config.num_query_tokens, config.qformer_config.hidden_size)
        )
        self.classify_query_tokens = nn.Parameter(
            torch.zeros(1, config.num_query_tokens, config.qformer_config.hidden_size)
        )
        self.qformer = Blip2QFormerModel(config.qformer_config)
        self.classify_qformer = Blip2QFormerModel(config.qformer_config)
        self.trans = nn.TransformerEncoderLayer(d_model=768,nhead=8,batch_first=True)
        self.language_projection = nn.Linear(
            config.qformer_config.hidden_size, config.text_config.hidden_size
        )
        # self.video_event_classifier = nn.Linear(

        # )
        if config.use_decoder_only_language_model:
            language_model = AutoModelForCausalLM.from_config(config.text_config)
        else:
            language_model = AutoModelForSeq2SeqLM.from_config(config.text_config)
        self.language_model = language_model
        self.classify_loss_func=partial(
            SoftTargetCrossEntropyLoss, normalize_targets=False
        )(reduction="mean")
        # Initialize weights and apply final processing
        self.post_init()
    
    def SetPromptsForAllVerbs(self,prompts_input_tokens):
        self.prompts_input_ids = [p["input_ids"][0] if len(p["input_ids"].shape)==2 else p["input_ids"] for p in prompts_input_tokens]
        self.prompts_attention_masks = [p["attention_mask"][0] if len(p["attention_mask"].shape)==2 else p["attention_mask"] for p in prompts_input_tokens]
        
    def SetPaddingIds(self,padding_input_ids=1,padding_label=None):
        self.padding_input_ids=padding_input_ids
        self.padding_label=padding_label
    def SetPrefix(self,prefix_input_tokens):
        self.prefix_input_ids = prefix_input_tokens["input_ids"]
        self.prefix_attention_mask = prefix_input_tokens["attention_mask"]
        # print(self.prefix_input_ids,self.prefix_attention_mask)
    def SetContextDataSet(self,context_dataset:ContextFrameSampler):
        self.context_dataset=context_dataset
    def resetClassifyQueryTokens(self):        
       # 使用state_dict复制参数
        self.classify_query_tokens = copy.deepcopy(self.query_tokens)
        copied_model_state_dict = {name: copy.deepcopy(param) for name, param in self.qformer.state_dict().items()}
        # 加载复制的参数到新的模型中
        self.classify_qformer.load_state_dict(copied_model_state_dict)

    def load_with_separated_videobackbone(topk,**kwargs): 
        model = TpHiclipForConditionalGeneration.from_pretrained(**kwargs)
        model.topk = topk
        ckpt_pth =  model.video_backbone.cfg_yacs.TRAIN.CHECKPOINT_FILE_PATH
        convert_from_caffe2 = model.video_backbone.cfg_yacs.TRAIN.CHECKPOINT_TYPE == "caffe2"
        assert Path(ckpt_pth).exists()
        load_checkpoint(
            ckpt_pth,
            model=model.video_backbone,
            data_parallel=False,
            convert_from_caffe2=convert_from_caffe2,
        )
        logger.info(
            f"Loaded model from Pretrained Weights from {ckpt_pth} Correctly"
        )
        for name, param in model.named_parameters():
            # if torch.is_meta(param):
            # print(type((param.device)))
            if 'meta' in str(param.device):
                print(f"Parameter '{name}' is a meta tensor.")
                print(param.device,param)
                input()
            # # else:.
            #     print(f"Parameter '{name}' is NOT a meta tensor.")
            #     print(param.device)
        #V: copy query tokens 
        model.resetClassifyQueryTokens()   
        model.isFromStart=True
        return model


    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        video_input_mask: torch.Tensor | None = None,
        decoder_input_ids: torch.Tensor | None = None,
        decoder_attention_mask: torch.Tensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        labels: torch.Tensor | None = None,
        return_dict: bool | None = None,
        prompts_input_ids: list[torch.Tensor] | None = None, # prompts for all events/verbs
        prompts_attention_masks: list[torch.Tensor] |None = None,
        prefix_input_ids:  torch.Tensor | None = None,
        prefix_attention_mask:   torch.Tensor | None = None,
        context_query_verb_idx: torch.Tensor |None = None,
        query_video: torch.Tensor|None = None,
        topk: int |None = None,
        num_classes: int |None = None,
        padding_input_ids: int |None = None,
        padding_label: int |None = None,
        padding_attention_masks: int |None = None,
        classify_loss_weight: float |None = None,
        language_input_max_length: int |None = None,
        topk_video_examples: int |None = None
    ) -> tuple |  TpHiclipForConditionalGenerationModelOutput:
        """Mostly copied from Blip2ForConditionalGeneration.forward()

        Look at the official doc for Blip2ForConditionalGeneration for more details on
        undocumented parameters.

        :param pixel_values: a tensor of shape
            (num_videos, channel, time, height, width)
        :param video_input_mask: a tensor of shape (batch, seq_len)
        """
        if topk is None:
            topk = self.topk
        if topk_video_examples is None:
            topk_video_examples = self.topk_video_examples
            assert topk_video_examples<topk  
        if num_classes is None:
            num_classes = self.num_classes
        if padding_input_ids is None:
            padding_input_ids = self.padding_input_ids
        if padding_attention_masks is None:
            padding_attention_masks = self.padding_attention_masks
        if padding_label is None:
            padding_label = self.padding_label
        if classify_loss_weight is None:
            classify_loss_weight = self.classify_loss_weight
        if language_input_max_length is None:
            language_input_max_length = self.language_input_max_length
        if prompts_input_ids is None:
            # if self.prompts_input_ids[0].device != input_ids.device:
            #     for i in range(len(self.prompts_input_ids)):
            #         self.prompts_input_ids[i] = self.prompts_input_ids[i].to(input_ids.device)
            prompts_input_ids = self.prompts_input_ids
        if prompts_attention_masks is None:
            # if self.prompts_attention_masks[0].device !=input_ids.device:
            #     for i in range(len(self.prompts_attention_masks)):
            #         self.prompts_attention_masks[i] = self.prompts_attention_masks[i].to(input_ids.device)
            prompts_attention_masks = self.prompts_attention_masks
        if prefix_attention_mask is None:
            if input_ids.device != self.prefix_attention_mask.device:
                self.prefix_attention_mask=self.prefix_attention_mask.to(input_ids.device)
            prefix_attention_mask =  self.prefix_attention_mask
        if prefix_input_ids is None:
            if input_ids.device != self.prefix_input_ids.device:
                self.prefix_input_ids=self.prefix_input_ids.to(input_ids.device)
            prefix_input_ids = self.prefix_input_ids
        batch_size = input_ids.size(0)

        if pixel_values is not None:
            # if pixel_values is given, we need video_input_mask
            video_input_mask = video_input_mask.bool()

        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        vision_outputs: BaseModelOutputWithPooling | None = None
        video_features: torch.Tensor | None = None
        query_outputs: BaseModelOutputWithPoolingAndCrossAttentions | None = None
        if pixel_values is not None:
            # print("pixel_values",pixel_values.shape,pixel_values[:,:,0::self.interval_blip_frame+1,:,:].shape)
            # step 1: forward the images through the vision encoder
            # to get image embeddings of shape
            vision_outputs = self.vision_model(
                pixel_values=pixel_values[:,:,0:self.interval_blip_frame:,:,:],
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
            assert vision_outputs is not None
            # (num_videos, time * vision_seq_len, vision_hidden_size)
            image_embeds = vision_outputs[0]

            # step 2: forward the query tokens through the QFormer,
            # using the image embeddings for cross-attention
            # (num_videos, time * vision_seq_len, vision_hidden_size)
            image_attention_mask = torch.ones(
                image_embeds.size()[:-1], dtype=torch.long, device=image_embeds.device
            )

            
            with torch.cuda.amp.autocast(enabled=False):
                video_event_embedding=self.video_backbone.forward_features([pixel_values])
            # print("video_event_embedding.shape",video_event_embedding.shape,video_event_embedding.unsqueeze(1).shape)
            # #V: new query tokens:
            classify_query_tokens = self.classify_query_tokens.expand(image_embeds.shape[0], -1, -1)
            classify_query_outputs = self.classify_qformer(
                query_embeds=classify_query_tokens,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_attention_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
            
            # (num_videos, num_query_tokens, qformer_hidden_size)
            classify_query_output = classify_query_outputs[0]
            # print(classify_query_output.grad_fn,self.trans.linear1.bias.dtype,self.trans.self_attn.in_proj_weight.dtype)
            
            input_for_transformer_encoder=torch.cat((classify_query_output,video_event_embedding.unsqueeze(1)),dim=1)
            # if classify_query_output.grad_fn==None:
            #     print("!!")
            #     input_for_transformer_encoder = input_for_transformer_encoder.to(video_event_embedding.dtype)

            # print(classify_query_output.dtype,video_event_embedding.dtype,input_for_transformer_encoder.dtype)
            # print(next(self.trans.parameters()).dtype)#V: detach:
            # input_for_transformer_encoder=torch.cat((query_output.detach(),video_event_embedding.unsqueeze(1)),dim=1)
            # print("input_for_transformer_encoder",input_for_transformer_encoder.shape)
            output_for_transformer_encoder=self.trans(input_for_transformer_encoder)
            

            classify_points=self.video_event_classifier(output_for_transformer_encoder[:,-1,:])
            # print("classify_points,context_query_verb_idx",classify_points.shape,context_query_verb_idx.shape)
            #context_query_verb_idx.shape: batch_size*(each_num_context+1)
            # 对张量应用Softmax
            softmax_tensor = F.softmax(classify_points, dim=1) # num_videos*num_classes
            classify_outputs_values, classify_outputs = torch.topk(softmax_tensor, 5, dim=1)
            classify_loss = self.classify_loss_func(classify_points,context_query_verb_idx.flatten())
            # print("softmax_tensor.shape",softmax_tensor.shape)            

            values, topk_indices = torch.topk(softmax_tensor, topk, dim=1)
            # 取every batch 最后一个，即要问的目标

            # V: training logger&settings
            if not  hasattr(self,'log_writer'):           
                self.log_writer = SummaryWriter()
            all_idx=context_query_verb_idx.flatten()
            aucc_topk=0
            assert all_idx.size(-1)==topk_indices.size(0)
            for i in range(len(all_idx)):
                if all_idx[i] in topk_indices[i]:
                    aucc_topk+=1
            # print(context_query_verb_idx.shape, topk_indices.shape)
            # torch.save(input_ids,"trash/input_ids_old.pt")
            if not  hasattr(self,'train_counter'):
                self.train_counter= 0
            self.train_counter+= batch_size
            self.log_writer.add_scalar('Auc', aucc_topk/16, self.train_counter)
            
            topk_indices=topk_indices.view(batch_size,-1,topk)[:,-1]# batch_size*topk
            # print("topk_indices",topk_indices)
            # print( pixel_values.shape,input_ids.shape,labels.shape,video_input_mask.shape,"###")
            # torch.save(input_ids,"trash/input_ids0.pt")  
            # print(pixel_values,"@@@")
            if hasattr(self,'isFromStart') and self.isFromStart==True and self.train_counter<1*16:
                pass
            else:    
                # print("query_video",query_video,topk_indices)
                item=self.context_dataset.getContext(query_videos=query_video,verbs=topk_indices[:,:topk_video_examples])            
                # print(item.keys(),"item",return_dict,output_attentions,output_hidden_states)
                pixel_values = item['pixel_values'].to(input_ids.device).to(pixel_values.dtype) #torch.float16
                input_ids = item['input_ids'].to(input_ids.device)
                # print(pixel_values)
                labels = item['labels'].to(input_ids.device)
                video_input_mask = item['video_input_mask'].to(input_ids.device).bool()
                attention_mask = item['attention_mask'].to(input_ids.device)
                assert   pixel_values is not None
                # print("pixel_values",pixel_values.shape,pixel_values[:,:,0::self.interval_blip_frame+1,:,:].shape)
                # step 1: forward the images through the vision encoder
                # to get image embeddings of shape
                vision_outputs = self.vision_model(
                    pixel_values=pixel_values[:,:,0:self.interval_blip_frame:,:,:],
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict,
                )
                assert vision_outputs is not None
                # (num_videos, time * vision_seq_len, vision_hidden_size)
                image_embeds = vision_outputs[0]

                # step 2: forward the query tokens through the QFormer,
                # using the image embeddings for cross-attention
                # (num_videos, time * vision_seq_len, vision_hidden_size)
                image_attention_mask = torch.ones(
                    image_embeds.size()[:-1], dtype=torch.long, device=image_embeds.device
                )

            query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
            query_outputs = self.qformer(
                query_embeds=query_tokens,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_attention_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
            # (num_videos, num_query_tokens, qformer_hidden_size)
            query_output = query_outputs[0]
            # step 3.1: project the qformer tokens to the language model space
            num_videos = pixel_values.size(0)          
                
            # prefix_attention_mask= prefix_attention_mask.repeat(batch_size,1)
            # prefix_input_ids = prefix_input_ids.repeat(batch_size,1)
            # # print("attention_mask",attention_mask.shape,prefix_attention_mask.shape)
            
            # # input_ids = torch.cat((prefix_input_ids,input_ids), dim=1)
            # # labels = torch.cat((torch.full_like(prefix_input_ids,padding_label),labels),dim=1) 
            # # video_input_mask = torch.cat((torch.full_like(prefix_input_ids,padding_attention_masks).bool(),video_input_mask),dim=1)
            
            # attention_mask = torch.cat((prefix_attention_mask,attention_mask), dim=1)




            # 使用topk找到Top-k的值和下标
            max_verb_prompt_length=language_input_max_length
            # print("prefix_input_ids.shape",prefix_input_ids.shape)
            topk+=1
            while( prefix_input_ids.shape[1]+max_verb_prompt_length+input_ids.shape[1]+2>= language_input_max_length):
                if topk ==0 :
                    break
                topk-=1
               
                # V: random choose half from context query_verb_idx
                topk_context_idx = torch.cat((topk_indices[:,:topk],context_query_verb_idx[:,0:-1:2]),dim=1)
                # print("topk_context_idx",topk_context_idx)#,(topk_indices[:,:topk],context_query_verb_idx[:,0:-1:2]))
                max_verb_prompt_length = max([sum([len(prompts_input_ids[i]) for i in idx ]) for idx in topk_context_idx])
            
            input_ids_verb_prompts = torch.full((batch_size,max_verb_prompt_length+2),padding_input_ids).to(input_ids.device)
            attention_mask_verb_prompts = torch.full((batch_size,max_verb_prompt_length+2),padding_attention_masks).to(input_ids.device)
            for i in range(len(topk_context_idx)):
                idx=set(topk_context_idx[i].tolist())
                input_ids_verb_prompt = torch.cat( tuple([prompts_input_ids[j] for j in idx] ))
                attention_mask_verb_prompt = torch.cat( tuple([prompts_attention_masks[j] for j in idx]))
                input_ids_verb_prompts[i][:len( input_ids_verb_prompt)] = input_ids_verb_prompt
                attention_mask_verb_prompts[i][:len(attention_mask_verb_prompt)] = attention_mask_verb_prompt
            # print("attention_mask",attention_mask.shape,prefix_attention_mask.shape)
            prefix_attention_mask=prefix_attention_mask.repeat(batch_size,1)
            attention_mask = torch.cat((prefix_attention_mask,attention_mask_verb_prompts,attention_mask), dim=1)
            # torch.save(attention_mask_verb_prompts, 'trash/attention_mask_verb_prompts.pt')
            
            # print("input_ids",input_ids.shape)
            prefix_input_ids=prefix_input_ids.repeat(batch_size,1)
            input_ids = torch.cat((prefix_input_ids,input_ids_verb_prompts,input_ids), dim=1)
            # print("input_ids_verb_prompts",input_ids_verb_prompts.shape)
            # torch.save(input_ids_verb_prompts, 'trash/input_ids_verb_prompts.pt')
            # torch.save(input_ids, 'trash/input_ids.pt')
            # torch.save(attention_mask,'trash/attention_mask.pt')
            
            # torch.save(labels,"trash/labels0.pt")
            if padding_label is not None:
                labels = torch.cat((torch.full_like(prefix_input_ids,padding_label),torch.full_like(input_ids_verb_prompts,padding_label),labels),dim=1) 
            # torch.save(labels,"trash/labels.pt")

            video_input_mask_verb_prompts=torch.full_like(input_ids_verb_prompts,padding_attention_masks).bool()
            video_input_mask = torch.cat((torch.full_like(prefix_input_ids,padding_attention_masks).bool(),video_input_mask_verb_prompts,video_input_mask),dim=1)
            
            


            # torch.save(attention_mask_verb_prompts, 'trash/attention_mask_verb_prompts.pt')  
            # torch.save(video_input_mask,"trash/video_input_mask.pt")   
                
        # (batch_size, seq_len, text_hidden_size)
        inputs_embeds = self.language_model.get_input_embeddings()(input_ids)
        # (num_videos * num_query_tokens, text_hidden_size)
        video_features = self.language_projection(
            # output_for_transformer_encoder[:,:-1,:].contiguous().view(num_videos * self.config.num_query_tokens, -1)
            #V: detach:
                query_output.view(num_videos * self.config.num_query_tokens, -1)
        )
        if video_features is not None:
            # we need to clone inputs_embeds first since it may require gradients
            # and index assignment is an inplace operation
            tmp_inputs_embeds = inputs_embeds.clone()
            tmp_inputs_embeds[video_input_mask] = video_features.to(
                # for mixed-precision training
                dtype=tmp_inputs_embeds.dtype
            )
            inputs_embeds = tmp_inputs_embeds
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)  # type: ignore
        if self.config.use_decoder_only_language_model:
            print("inputs_embeds",inputs_embeds.shape,"attention_mask",attention_mask.shape,"labels",labels.shape,output_attentions,output_hidden_states,return_dict)
            #inputs_embeds torch.Size([1, 870, 2560]) attention_mask torch.Size([1, 870]) labels torch.Size([1, 488]) None None True
            outputs = self.language_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                labels=labels,
            )
        else:
            outputs = self.language_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                decoder_attention_mask=decoder_attention_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                labels=labels,
            )
        # print("inputs_embeds",inputs_embeds.shape)
        # print("outputs",type(outputs),outputs.logits.shape,len(outputs.past_key_values),outputs.past_key_values[0].shape,outputs.hidden_states,outputs.attentions)
        loss = outputs.loss if return_dict else outputs[0]
        logits = outputs.logits if return_dict else outputs[1]

        loss_total = self.dynamicWeightedLoss(loss.detach()*(1-classify_loss_weight),classify_loss.detach()*classify_loss_weight)
        # loss_total = (1-self.classify_loss_weight)*loss +self.classify_loss_weight*classify_loss

        # print("loss-loss_total-classify_loss",loss,loss_total,classify_loss,self.dynamicWeightedLoss.params,loss*(1-classify_loss_weight),classify_loss*classify_loss_weight)
        # print(loss,classify_loss,loss_total,"losses.")

        if not return_dict:
            output = (logits, vision_outputs, query_outputs, outputs, classify_outputs, classify_outputs_values)
            return ((loss_total,loss,classify_loss,) + output) if loss_total is not None else output

        return TpHiclipForConditionalGenerationModelOutput(
            loss=loss_total,
            llm_loss=loss,
            classify_loss=classify_loss,
            logits=logits,
            vision_outputs=vision_outputs,
            qformer_outputs=query_outputs,
            language_model_outputs=outputs,
            classify_outputs=classify_outputs,
            classify_outputs_values=classify_outputs_values
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        video_input_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        prompts_input_ids: list[torch.Tensor] | None = None, # prompts for all events/verbs
        prompts_attention_masks: list[torch.Tensor] |None = None,
        prefix_input_ids: torch.Tensor | None = None, 
        prefix_attention_mask: torch.Tensor |None = None,
        topk: int |None = None,
        num_classes: int |None = None,
        padding_input_ids: int |None = None,
        padding_label: int |None = None,
        padding_attention_masks: int |None = None,
        language_input_max_length: int |None = None,
        return_verbs_predict: bool = False,
        preSampled: bool = False,
        context_verb_idx: torch.Tensor |None = None,
        **generate_kwargs,
    ) -> torch.Tensor|Tuple[torch.Tensor,list[list[int]],list[list[float]]]:
        """Mostly copied from Blip2ForConditionalGeneration.generate()

        Look at the official doc for Blip2ForConditionalGeneration for more details on
        undocumented parameters.

        :param video_input_mask: a tensor of shape (batch, seq_len)
        """
        if topk is None:
            topk = self.topk
        if num_classes is None:
            num_classes = self.num_classes
        if padding_input_ids is None:
            padding_input_ids = self.padding_input_ids
        if padding_attention_masks is None:
            padding_attention_masks = self.padding_attention_masks
        if padding_label is None:
            padding_label = self.padding_label
        if language_input_max_length is None:
            language_input_max_length = self.language_input_max_length

        if prompts_input_ids is None:
            # if self.prompts_input_ids[0].device != input_ids.device:
            #     for i in range(len(self.prompts_input_ids)):
            #         self.prompts_input_ids[i] = self.prompts_input_ids[i].to(input_ids.device)
            prompts_input_ids = self.prompts_input_ids
        if prompts_attention_masks is None:
            # if self.prompts_attention_masks[0].device !=input_ids.device:
            #     for i in range(len(self.prompts_attention_masks)):
            #         self.prompts_attention_masks[i] = self.prompts_attention_masks[i].to(input_ids.device)
            prompts_attention_masks = self.prompts_attention_masks
        if prefix_attention_mask is None:
            if input_ids.device != self.prefix_attention_mask.device:
                self.prefix_attention_mask=self.prefix_attention_mask.to(input_ids.device)
            prefix_attention_mask =  self.prefix_attention_mask
        if prefix_input_ids is None:
            if input_ids.device != self.prefix_input_ids.device:
                self.prefix_input_ids=self.prefix_input_ids.to(input_ids.device)
            prefix_input_ids = self.prefix_input_ids    
        batch_size = input_ids.size(0)

        # at least one of input_ids or pixel_values should be given
        assert not (input_ids is None and pixel_values is None)
        if pixel_values is not None:
            # if pixel_values is given, we need video_input_mask
            assert video_input_mask is not None
            video_input_mask = video_input_mask.bool()
        if hasattr(self, "hf_device_map"):
            # preprocess for `accelerate`
            self._preprocess_accelerate()

        video_features: torch.Tensor | None = None
        num_videos = pixel_values.size(0)
        if pixel_values is not None:
            # print("pixel_values",pixel_values.shape,pixel_values[:,:,0::self.interval_blip_frame+1,:,:].shape)
            # step 1: forward the images through the vision encoder
            # to get image embeddings of shape
            image_embeds = self.vision_model(
                pixel_values=pixel_values[:,:,0:self.interval_blip_frame:,:,:], return_dict=True
            ).last_hidden_state

            # step 2: forward the query tokens through the QFormer,
            # using the image embeddings for cross-attention
            # (num_videos, time * vision_seq_len, vision_hidden_size)
            image_attention_mask = torch.ones(
                image_embeds.size()[:-1], dtype=torch.long, device=image_embeds.device
            )

            
            with torch.cuda.amp.autocast(enabled=False):
                video_event_embedding=self.video_backbone.forward_features([pixel_values])
            # print("video_event_embedding.shape",video_event_embedding.shape,video_event_embedding.unsqueeze(1).shape)
            # #V: new query tokens:
            classify_query_tokens = self.classify_query_tokens.expand(image_embeds.shape[0], -1, -1)
            classify_query_outputs = self.classify_qformer(
                query_embeds=classify_query_tokens,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_attention_mask,
                return_dict=True,
            )
            
            # (num_videos, num_query_tokens, qformer_hidden_size)
            classify_query_output = classify_query_outputs[0]
            # print(classify_query_output.grad_fn,self.trans.linear1.bias.dtype,self.trans.self_attn.in_proj_weight.dtype)
            
            input_for_transformer_encoder=torch.cat((classify_query_output,video_event_embedding.unsqueeze(1)),dim=1)
            # if classify_query_output.grad_fn==None:
            #     print("!!")
            #     input_for_transformer_encoder = input_for_transformer_encoder.to(video_event_embedding.dtype)

            # print(classify_query_output.dtype,video_event_embedding.dtype,input_for_transformer_encoder.dtype)
            # print(next(self.trans.parameters()).dtype)#V: detach:
            # input_for_transformer_encoder=torch.cat((query_output.detach(),video_event_embedding.unsqueeze(1)),dim=1)
            # print("input_for_transformer_encoder",input_for_transformer_encoder.shape)
            output_for_transformer_encoder=self.trans(input_for_transformer_encoder)
            

            classify_points=self.video_event_classifier(output_for_transformer_encoder[:,-1,:])
            # print("classify_points,context_query_verb_idx",classify_points.shape,context_query_verb_idx.shape)
            #context_query_verb_idx.shape: batch_size*(each_num_context+1)
            # 对张量应用Softmax
            softmax_tensor = F.softmax(classify_points, dim=1) # num_videos*num_classes
            # classify_outputs_values, classify_outputs = torch.topk(softmax_tensor, 5, dim=1)
            
            values, topk_indices = torch.topk(softmax_tensor, topk, dim=1)
            # 取every batch 最后一个，即要问的目标
        
            topk_indices=topk_indices.view(batch_size,-1,topk)[:,-1]# batch_size*topk
            
            if preSampled:
                pass
            else:
                # print("!!!!!!!@@@",batch_size,num_videos,video_input_mask.shape,input_ids.shape)
                assert batch_size == num_videos
                item = self.context_dataset.getContext(verbs=topk_indices)
                pixel_values_plus = torch.split(item['pixel_values'].to(input_ids.device).to(pixel_values.dtype),topk,dim=0)
                # print(len(pixel_values_plus),pixel_values_plus[0].shape)
                all_pixel_values = []
                assert len(pixel_values_plus) == batch_size
                for i in range(batch_size):
                    all_pixel_values+=[pixel_values_plus[i],pixel_values[i].unsqueeze(0)]
                # print("pixel_values",pixel_values.shape) 
                pixel_values = torch.cat(all_pixel_values,dim=0)
                # print("pixel_values",pixel_values.shape) 
                input_ids = torch.cat((item['input_ids'].to(input_ids.device),input_ids),dim=1) 
                video_input_mask = torch.cat((item['video_input_mask'].to(input_ids.device).bool(),video_input_mask),dim=1) 
                attention_mask = torch.cat((item['attention_mask'].to(input_ids.device),attention_mask),dim=1) 
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)  # type: ignore
            assert   pixel_values is not None
            # print("pixel_values",pixel_values.shape,pixel_values[:,:,0::self.interval_blip_frame+1,:,:].shape)
            # step 1: forward the images through the vision encoder
            # to get image embeddings of shape
            image_embeds = self.vision_model(
                pixel_values[:,:,0:self.interval_blip_frame:,:,:], return_dict=True
            ).last_hidden_state

            query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
            query_outputs = self.qformer(
                query_embeds=query_tokens,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_attention_mask,
                return_dict=True,
            )
            # (num_videos, num_query_tokens, qformer_hidden_size)
            query_output = query_outputs[0]
            # step 3.1: project the qformer tokens to the language model space
            num_videos = pixel_values.size(0)          
                
            # 使用topk找到Top-k的值和下标
            max_verb_prompt_length=language_input_max_length
            # print("prefix_input_ids.shape",prefix_input_ids.shape)
            topk+=1
            while( prefix_input_ids.shape[1]+max_verb_prompt_length+input_ids.shape[1]+2>= language_input_max_length):
                if topk ==0 :
                    break
                topk-=1
               
                # V: random choose half from context query_verb_idx
                topk_context_idx = torch.cat((topk_indices[:,:topk],context_verb_idx[:,0::2]),dim=1)
                # print("topk_context_idx",topk_context_idx)#,(topk_indices[:,:topk],context_query_verb_idx[:,0:-1:2]))
                max_verb_prompt_length = max([sum([len(prompts_input_ids[i]) for i in idx ]) for idx in topk_context_idx])
            
            input_ids_verb_prompts = torch.full((batch_size,max_verb_prompt_length+2),padding_input_ids).to(input_ids.device)
            attention_mask_verb_prompts = torch.full((batch_size,max_verb_prompt_length+2),padding_attention_masks).to(input_ids.device)
            for i in range(len(topk_context_idx)):
                idx=set(topk_context_idx[i].tolist())
                input_ids_verb_prompt = torch.cat( tuple([prompts_input_ids[j] for j in idx] ))
                attention_mask_verb_prompt = torch.cat( tuple([prompts_attention_masks[j] for j in idx]))
                input_ids_verb_prompts[i][:len( input_ids_verb_prompt)] = input_ids_verb_prompt
                attention_mask_verb_prompts[i][:len(attention_mask_verb_prompt)] = attention_mask_verb_prompt
            # print("attention_mask",attention_mask.shape,prefix_attention_mask.shape)
            prefix_attention_mask=prefix_attention_mask.repeat(batch_size,1)
            attention_mask = torch.cat((prefix_attention_mask,attention_mask_verb_prompts,attention_mask), dim=1)
            # torch.save(attention_mask_verb_prompts, 'trash/attention_mask_verb_prompts.pt')
            
            # print("input_ids",input_ids.shape)
            prefix_input_ids=prefix_input_ids.repeat(batch_size,1)
            input_ids = torch.cat((prefix_input_ids,input_ids_verb_prompts,input_ids), dim=1)
            # print("input_ids_verb_prompts",input_ids_verb_prompts.shape)
            # torch.save(input_ids_verb_prompts, 'trash/input_ids_verb_prompts.pt')
            # torch.save(input_ids, 'trash/input_ids.pt')
            # torch.save(attention_mask,'trash/attention_mask.pt')
            
            # torch.save(labels,"trash/labels0.pt")
            # torch.save(labels,"trash/labels.pt")

            video_input_mask_verb_prompts=torch.full_like(input_ids_verb_prompts,padding_attention_masks).bool()
            video_input_mask = torch.cat((torch.full_like(prefix_input_ids,padding_attention_masks).bool(),video_input_mask_verb_prompts,video_input_mask),dim=1)
            
            

        torch.save(input_ids, 'trash/input_ids.pt')
        torch.save(video_input_mask,'trash/video_input_mask.pt')
        torch.save(attention_mask,'trash/attention_mask.pt')
        # (num_videos * num_query_tokens, text_hidden_size)
        video_features = self.language_projection(
            # output_for_transformer_encoder[:,:-1,:].contiguous().view(num_videos * self.config.num_query_tokens, -1)
            #V: detach:
                query_output.view(num_videos * self.config.num_query_tokens, -1)
        )
        assert  video_features is not None
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)  # type: ignore

        inputs_embeds = self.get_input_embeddings()(input_ids)
        if video_features is not None:
            inputs_embeds[video_input_mask] = video_features
        outputs = self.language_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            **generate_kwargs,
        )
        # outputs.verb_classify=topk_indices
        if return_verbs_predict:
            # torch.save(outputs,"trash/outputs.pt")
            return outputs,topk_indices.tolist(),values[:,-1].tolist()
        return outputs
