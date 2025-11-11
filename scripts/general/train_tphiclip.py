import random
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from fvcore.nn import FlopCountAnalysis, parameter_count_table
import torch
import torch.nn as nn
from typing import Dict, Optional, Any, Tuple, Union
from peft import LoraConfig, TaskType, get_peft_model

import transformers
from pytorchvideo.transforms import (
    ConvertUint8ToFloat,
    Normalize,
    Permute,
    RandAugment,
    RandomResizedCrop,
    UniformTemporalSubsample,
)
from torchvision.transforms import Compose, RandomHorizontalFlip, Resize
from torchvision.transforms.functional import InterpolationMode
from transformers import PreTrainedTokenizer
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled

from eilev.data.frame import FrameInterleavedDataset
from eilev.data.frame import ContextFrameSampler
from eilev.data.utils import (
    DataCollatorForInterleavedVideoSeq2Seq,
    clean_narration_text,
    generate_input_ids_and_labels_from_interleaved,
)
from eilev.model.tphiclip import TpHiclipForConditionalGeneration

# Based on prompts from InstructBLIP
PROMPTS = [
    # "What is the camera wearer doing?",
    # "Question: What is the camera wearer doing?",
    # "What is the camera wearer doing? An answer to the question is",
    # "Q: What is the camera wearer doing? A:",
    # "Given the video, answer the following question. What is the camera wearer doing?",
    # "Based on the video, respond to this question: What is the camera wearer doing? "
    # "Answer:",
    # "Use the provided video to answer the question: What is the camera wearer doing?",
    # 'What is the answer to the following question? "What is the camera wearer doing?"',
    # 'The question "What is the camera wearer doing?" can be answered using the video. '
    # "The answer is",
    "what is the event happening in the video and things involved in?",
    "Q: How to describe what is happening in the video? A:",
    "Describe event happening in the given video :"

]

class TwolossTrainer(transformers.Trainer):
    def training_step(self, model: nn.Module, inputs: Dict[str, Union[torch.Tensor, Any]]) -> torch.Tensor:
        """
        Perform a training step on a batch of inputs.

        Subclass and override to inject custom behavior.

        Args:
            model (`nn.Module`):
                The model to train.
            inputs (`Dict[str, Union[torch.Tensor, Any]]`):
                The inputs and targets of the model.

                The dictionary will be unpacked before being fed to the model. Most models expect the targets under the
                argument `labels`. Check your model's documentation for all accepted arguments.

        Return:
            `torch.Tensor`: The tensor with training loss on this batch.
        """
        model.train()
        inputs = self._prepare_inputs(inputs)

        # if is_sagemaker_mp_enabled():
        #     loss_mb = smp_forward_backward(model, inputs, self.args.gradient_accumulation_steps)
        #     return loss_mb.reduce_mean().detach().to(self.args.device)

        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)

        if self.args.n_gpu > 1:
            loss[2] = loss[2].mean()  # mean() to average on multi-gpu parallel training
            loss[1] = loss[1].mean()

        if self.use_apex:
            with amp.scale_loss(loss[2], self.optimizer) as scaled_loss:
                scaled_loss.backward()
            with amp.scale_loss(loss[1], self.optimizer) as scaled_loss:
                scaled_loss.backward()
        else:
            self.accelerator.backward(loss[2])
            self.accelerator.backward(loss[1])

        return loss[0].detach() / self.args.gradient_accumulation_steps

    def compute_loss(self, model, inputs, return_outputs=False):
        """
        How the loss is computed by Trainer. By default, all models return the loss in the first element.

        Subclass and override for custom behavior.
        """
        if self.label_smoother is not None and "labels" in inputs:
            labels = inputs.pop("labels")
        else:
            labels = None
        # print("#        inputs3",type(inputs),inputs['input_ids'].shape)
        outputs = model(**inputs)
        # Save past state if it exists
        # TODO: this needs to be fixed and made cleaner later.
        if self.args.past_index >= 0:
            self._past = outputs[self.args.past_index]

        # if labels is not None:
        #     unwrapped_model = unwrap_model(model)
        #     if _is_peft_model(unwrapped_model):
        #         model_name = unwrapped_model.base_model.model._get_name()
        #     else:
        #         model_name = unwrapped_model._get_name()
        #     if model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
        #         loss = self.label_smoother(outputs, labels, shift_labels=True)
        #     else:
        #         loss = self.label_smoother(outputs, labels)
        # else:
        if isinstance(outputs, dict) and "loss" not in outputs:
            raise ValueError(
                "The model did not return a loss from the inputs, only the following keys: "
                f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
            )
        # We don't use .loss here since the model may return tuples instead of ModelOutput.
        loss = (outputs["loss"],outputs["llm_loss"],outputs["classify_loss"]) if isinstance(outputs, dict) else (outputs[0],outputs[1],outputs[2])

        return (loss, outputs) if return_outputs else loss


@dataclass
class Preprocessor_Stage1:
    tokenizer: PreTrainedTokenizer
    num_query_tokens: int
    decoder_only_lm: bool
    video_transform: Callable[[torch.Tensor], torch.Tensor] | None = None
    t5:bool = False
    add_eos:bool = True

    def __call__(self, datapoint: dict[str, Any]) -> dict[str, torch.Tensor]:
        preprocessed = generate_input_ids_and_labels_from_interleaved(
            self.tokenizer,
             [
                (
                    random.choice(PROMPTS)
                    + " " # V: TODO: xxxx
                    + clean_narration_text(item["narration_text"],t5=self.t5),
                    1,
                )
                for item in datapoint["items"][:-1]
            ]
            + [(random.choice(PROMPTS), 1)],
            clean_narration_text(datapoint["items"][-1]["narration_text"],t5=self.t5),
            self.num_query_tokens,
            self.decoder_only_lm,
            add_bos=False,
            add_eos=self.add_eos
        )
        videos = [item["video"] for item in datapoint["items"]]
        if self.video_transform is not None:
            for i in range(len(videos)):
                videos[i] = self.video_transform(videos[i])
        preprocessed["pixel_values"] = torch.stack(videos)
        preprocessed["query_video"] = datapoint["items"][-1]["video_idx"]
        # assert[item["verb_idx"][0] != 'l'for item in datapoint["items"]]==[True,True],f"{[(item['frame_path'],item['verb_idx'],item['verb_idx'][0] != 'l')for item in datapoint['items']]}"
        preprocessed["context_query_verb_idx"] = torch.Tensor([int(item["verb_idx"])for item in datapoint["items"]]).int()
        # print([(item["frame_path"],item["video_idx"])for item in datapoint["items"]],datapoint["items"][-1]["video_idx"],"!!!@@@@@@@@#######")
        # print("!!!!@!!!!",preprocessed.keys(),preprocessed["input_ids"].shape,preprocessed["pixel_values"].shape)
        return preprocessed

@dataclass
class Preprocessor_Stage2:
    tokenizer: PreTrainedTokenizer
    num_query_tokens: int
    decoder_only_lm: bool
    video_transform: Callable[[torch.Tensor], torch.Tensor] | None = None
    add_eos: bool = True
    t5:bool = False
    
    def __call__(self, datapoint: dict[str, Any]) -> dict[str, torch.Tensor]:
        preprocessed = generate_input_ids_and_labels_from_interleaved(
            self.tokenizer,
            [
                (
                    random.choice(PROMPTS)
                    + " " # V: TODO: xxxx
                    + clean_narration_text(item["narration_text"],t5=self.t5),
                    1,
                )
                for item in datapoint["items"][:-1]
            ]
            + [(random.choice(PROMPTS), 1)],
            clean_narration_text(datapoint["items"][-1]["narration_text"],t5=self.t5),
            self.num_query_tokens,
            self.decoder_only_lm,
            add_bos=False,
            add_eos=self.add_eos,
        )
        videos = [item["video"] for item in datapoint["items"]]
        if self.video_transform is not None:
            for i in range(len(videos)):
                videos[i] = self.video_transform(videos[i])
        preprocessed["pixel_values"] = torch.stack(videos)
        # print([(item["frame_path"],item["video_idx"])for item in datapoint["items"]],datapoint["items"][-1]["video_idx"],"!!!2@@@@@@@@#######")# print(preprocessed["input_ids"])       
        return preprocessed


# NOTE: We can't use 3.10's new X|Y syntax b/c HfArgumentParser doesn't support it.
# https://github.com/huggingface/transformers/issues/20249
@dataclass
class ModelArguments:
    model_name_or_path: str
    num_subsample_frames: int
    interval_blip_frame: int
    topk: int


@dataclass
class DataArguments:
    train_frames_dir: str
    val_frames_dir: str
    train_num_in_context_examples_per_sample: int
    val_num_in_context_examples_per_sample: int
    verb_noun_ratio: float
    train_annotation_file: str = None  # type: ignore
    val_annotation_file: str = None  # type: ignore
    verb_prompts_file: str = None


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    optim: str = field(default="adamw_torch")
    lora: bool = False


def train() -> None:
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Don't remove "unused columns" such as clip-related columns
    training_args.remove_unused_columns = False

    processor = transformers.Blip2Processor.from_pretrained(
        model_args.model_name_or_path
    )
    model = TpHiclipForConditionalGeneration.load_with_separated_videobackbone(
        pretrained_model_name_or_path=model_args.model_name_or_path,
        low_cpu_mem_usage=False, #V: set this to run on cpu
        topk=model_args.topk
        # low_cpu_mem_usage=False if is_deepspeed_zero3_enabled() else True, 
    )
    # OPT-based BLILP2 changes its eos token from `</s>` to `\n` for generation.
    # Let's reset it back to the original OPT eos token from the tokenizer.
    model.config.text_config.eos_token_id = processor.tokenizer.eos_token_id
    # freeze everything except for qformer
    for param in model.vision_model.parameters():
        param.requires_grad = False
    for param in model.language_model.parameters():
        param.requires_grad = False
    # we need to enable input require grads since the vision model (the first layer) is
    # frozen.
    model.enable_input_require_grads()
    if 'T5ForConditionalGeneration'==model.language_model.__class__.__name__:
        t5=True
    else:
        t5=False
    print(model.language_model.__class__.__name__)
    if training_args.lora:
        # 配置微调参数 Lora T5
        if 'T5ForConditionalGeneration'==model.language_model.__class__.__name__:
            lora_config = LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=["q", "v"],
                lora_dropout=0.05,
                bias="none",
                task_type=TaskType.SEQ_2_SEQ_LM
            )
        elif 'OPTForCausalLM'==model.language_model.__class__.__name__:            
            lora_config = LoraConfig(
                r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
            )
        # 创建模型
        model.language_model = get_peft_model(model.language_model, lora_config)

        # 查看模型微调参数
        model.language_model.print_trainable_parameters()
    with open(data_args.verb_prompts_file, 'r') as f:
        verb_prompts=json.load(f) 


    prompts_input_tokens=[processor.tokenizer(
        # prepend a space before each class name as the tokenizer
        # treats a word preceded by a space as a separate token.
        clean_narration_text("\n" + verb_info["summary"],t5=t5) ,
        add_special_tokens=False,
        return_tensors="pt",
    )for verb_info in verb_prompts]
    model.SetPromptsForAllVerbs(prompts_input_tokens)
    model.SetPaddingIds(padding_input_ids=processor.tokenizer.pad_token_id,padding_label=None)

    # print(prompts_input_tokens.keys(),prompts_input_tokens['input_ids'].shape,prompts_input_tokens['attention_mask'].shape)
    prefix_input_tokens=processor.tokenizer(
            # prepend a space before each class name as the tokenizer
            # treats a word preceded by a space as a separate token.
            "Please Answer following questions about event happened in the video considering following candidate verbs:\n" ,
            add_special_tokens=False,
            return_tensors="pt",
        )
    print(prefix_input_tokens.keys(),prefix_input_tokens['input_ids'],prefix_input_tokens['attention_mask'].shape)
    print(processor.tokenizer.bos_token_id,processor.tokenizer.eos_token_id,processor.tokenizer.pad_token_id,"!!")
    if processor.tokenizer.bos_token_id is not None:
        prefix_input_tokens['input_ids']=torch.cat((torch.Tensor([processor.tokenizer.bos_token_id]).to(prefix_input_tokens['input_ids'].dtype).unsqueeze(0),prefix_input_tokens['input_ids']),dim=1)
        prefix_input_tokens['attention_mask']=torch.cat((torch.Tensor([1]).to(prefix_input_tokens['attention_mask'].dtype).unsqueeze(0),prefix_input_tokens['attention_mask']),dim=1)
    
    model.SetPrefix(prefix_input_tokens)

    train_data = FrameInterleavedDataset(
        data_args.train_frames_dir,
        annotation_file=data_args.train_annotation_file,
        num_in_context_examples_per_sample=data_args.train_num_in_context_examples_per_sample,  # noqa: E501
        verb_noun_ratio=data_args.verb_noun_ratio,
        transform=Preprocessor_Stage1(
            processor.tokenizer,
            model.config.num_query_tokens,
            model.config.use_decoder_only_language_model,
            t5=t5,
            add_eos= False if t5 else True ,
            video_transform=Compose(
                [
                    UniformTemporalSubsample(model_args.num_subsample_frames),
                    # close to BlipImageTrainProcessor from LAVIS
                    Permute((1, 0, 2, 3)),
                    # pytorch_video's RandAugment doesn't allow you to pick
                    # augmentations, so it performs more augmentations than used by
                    # BlipImageTrainProcessor.
                    RandAugment(magnitude=5),
                    Permute((1, 0, 2, 3)),
                    ConvertUint8ToFloat(),
                    Normalize(
                        processor.image_processor.image_mean,
                        processor.image_processor.image_std,
                    ),
                    RandomResizedCrop(
                        processor.image_processor.size["height"],
                        processor.image_processor.size["width"],
                        (0.5, 1.0),
                        (3.0 / 4.0, 4.0 / 3.0),
                        interpolation="bicubic",
                    ),
                    RandomHorizontalFlip(),
                ]
            ),
        ),
    )
    context_data = ContextFrameSampler(
        data_args.train_frames_dir,
        verbs2videos=[ verb_info["videos"] for verb_info in verb_prompts],
        annotation_file=data_args.train_annotation_file,
        collate_fn=DataCollatorForInterleavedVideoSeq2Seq(
            processor.tokenizer,
            pad_to_multiple_of=8 if training_args.fp16 or training_args.bf16 else None,
        ),
        transform=Preprocessor_Stage2(
            processor.tokenizer,
            model.config.num_query_tokens,
            model.config.use_decoder_only_language_model,
            t5=t5,
            add_eos= False if t5 else True  ,
            video_transform=Compose(
                [
                    UniformTemporalSubsample(model_args.num_subsample_frames),
                    # close to BlipImageTrainProcessor from LAVIS
                    Permute((1, 0, 2, 3)),
                    # pytorch_video's RandAugment doesn't allow you to pick
                    # augmentations, so it performs more augmentations than used by
                    # BlipImageTrainProcessor.
                    RandAugment(magnitude=5),
                    Permute((1, 0, 2, 3)),
                    ConvertUint8ToFloat(),
                    Normalize(
                        processor.image_processor.image_mean,
                        processor.image_processor.image_std,
                    ),
                    RandomResizedCrop(
                        processor.image_processor.size["height"],
                        processor.image_processor.size["width"],
                        (0.5, 1.0),
                        (3.0 / 4.0, 4.0 / 3.0),
                        interpolation="bicubic",
                    ),
                    RandomHorizontalFlip(),
                ]
            ),
        ),
    )
    model.SetContextDataSet(context_data)
    val_data = FrameInterleavedDataset(
        data_args.val_frames_dir,
        annotation_file=data_args.val_annotation_file,
        in_context_example_frames_dir=data_args.train_frames_dir,
        in_context_example_annotation_file=data_args.train_annotation_file,
        num_in_context_examples_per_sample=data_args.val_num_in_context_examples_per_sample,  # noqa: E501
        verb_noun_ratio=data_args.verb_noun_ratio,
        transform=Preprocessor_Stage1(
            processor.tokenizer,
            model.config.num_query_tokens,
            model.config.use_decoder_only_language_model,
            t5=t5,
            video_transform=Compose(
                [
                    UniformTemporalSubsample(model_args.num_subsample_frames),
                    # Same as BlipImageProcessor from Hugging Face
                    Resize(
                        (
                            processor.image_processor.size["height"],
                            processor.image_processor.size["width"],
                        ),
                        interpolation=InterpolationMode.BICUBIC,
                        antialias=True,
                    ),
                    ConvertUint8ToFloat(),
                    Normalize(
                        processor.image_processor.image_mean,
                        processor.image_processor.image_std,
                    ),
                ]
            ),
        ),
    )
    print("train_data),len(val_data",len(train_data),len(val_data))

    # Load the best model at the end so we can save it
    training_args.load_best_model_at_end = True
    

    # tensor = (torch.rand(1, C, H, W),)
    # flops = FlopCountAnalysis(model, tensor).total()
    params = parameter_count_table(model)
    # print('flops =', flops/1e9)
    print("params:\n",params)
    

    trainer =  TwolossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=DataCollatorForInterleavedVideoSeq2Seq(
            processor.tokenizer,
            pad_to_multiple_of=8 if training_args.fp16 or training_args.bf16 else None,
        ),
    )
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    model.save_pretrained(training_args.output_dir)
    processor.save_pretrained(training_args.output_dir)
    

if __name__ == "__main__":
    train()