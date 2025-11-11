import argparse
import logging
from pathlib import Path
import json
import random
import torch

from pytorchvideo.transforms import (
    ConvertUint8ToFloat,
    Normalize,
    Permute,
    RandAugment,
    RandomResizedCrop,
    UniformTemporalSubsample,
)
from eilev.data.frame import ContextFrameSampler
from pytorchvideo.data.video import VideoPathHandler
from pytorchvideo.transforms import UniformTemporalSubsample
from scripts.general.train_tphiclip import Preprocessor_Stage2
from transformers import Blip2Processor
from torchvision.transforms import Compose, RandomHorizontalFlip, Resize

from eilev.data.utils import DataCollatorForInterleavedVideoSeq2Seq, generate_input_ids_and_labels_from_interleaved
from eilev.model.utils import process
from eilev.model.tphiclip import TpHiclipForConditionalGeneration
from torch.nn.utils.rnn import pad_sequence

PROMPTS = [
    "what is the event happening in the video and things involved in?",
    # "Q: How to describe what is happening in the video? A:",
    # "Describe event happening in the given video :"
]


def clean_t5(string:str):
    return string.replace('<', ' @extra_id_1@ ').replace('>', ' @extra_id_2@ ').replace(' @extra_id_1@ ', '<extra_id_1>').replace(' @extra_id_2@ ', '<extra_id_2>')



def generate(
    model: TpHiclipForConditionalGeneration,
    processor: Blip2Processor,
    batched_videos_and_texts: list[list[str]],
    batched_context_verb_idx: list[list[int]],
    video_path_handler,
    subsampler,
    preSampled,
    topk
) -> str:
    frames_list: list[torch.Tensor] = []
    batched_inputs = []
    for i in range(len(batched_videos_and_texts)):
        prompts: list[tuple[str, int]] = [("", 0)]
        videos_and_texts=batched_videos_and_texts[i]
        for video_or_text in videos_and_texts:
            stripped = video_or_text.strip()
            # print(stripped)
            if len(stripped)<100 and Path(stripped).is_dir():
                # we have a video, so start a new text block
                # if the previous text block is not empty
                if prompts[-1][0] != "":
                    prompts.append(("", 0))      
                
                # process only the first 8 seconds if the video is longer than 8 seconds
                video = video_path_handler.video_from_path(stripped)
                try:
                # just get the whole video since the clip is already extracted
                    clip = video.get_clip(0, video.duration)
                except Exception as e:
                    print("frame_path:",datapoint["frame_path"])
                # pytorch video returns pixels as float by default, which causes
                # problems downstream, so let's convert them to uint8.
                # print("!!",type(clip),subsampler(clip["video"].to(torch.uint8)).shape)
                frames = process(
                    processor, video=subsampler(clip["video"].to(torch.uint8))
                ).pixel_values.squeeze(0)
                frames_list.append(frames)
                text_block, num_video = prompts[-1]
                prompts[-1] = (text_block, num_video + 1)
            else:
                logging.debug(f'"{stripped}" is not a file, so treating it as text.')
                text_block, num_video = prompts[-1]
                if text_block != "":
                    text_block += " "
                text_block += stripped
                prompts[-1] = (text_block, num_video)

        inputs = generate_input_ids_and_labels_from_interleaved(
            processor.tokenizer,
            prompts,
            None,
            model.config.num_query_tokens,
            model.config.use_decoder_only_language_model,
            add_bos=False,
            add_eos=False,
        )
        batched_inputs.append(inputs)
        
    # input()
    # process the inputs

    generate_kwargs = {
        "pixel_values": torch.stack(frames_list).to(model.device),
        "input_ids": pad_sequence([inputs["input_ids"]for inputs in batched_inputs],batch_first=True,padding_value=1).to(model.device),
        "attention_mask": pad_sequence([torch.ones_like(inputs["input_ids"])for inputs in batched_inputs],batch_first=True,padding_value=0).to(model.device),
        "video_input_mask": pad_sequence([inputs["video_input_mask"]for inputs in batched_inputs],batch_first=True,padding_value=0).to(model.device),
        "context_verb_idx": torch.stack([torch.Tensor(context_verb_idx).int() for context_verb_idx in batched_context_verb_idx]).to(model.device),
        
        # "query_video": torch.Tensor([query_video_idx]).int() .to(model.device),
        "max_new_tokens": 256,
        "min_new_tokens": 0,
        "num_beams": 5,
        "do_sample": False,
        "length_penalty": -1,
        "topk": topk,
        "preSampled": preSampled
    }
    # print(generate_kwargs["pixel_values"].shape,generate_kwargs["input_ids"].shape,generate_kwargs["video_input_mask"].shape)
    if model.config.text_config.architectures[0] == "OPTForCausalLM":
        # if the LLM is OPT, set eos_token_id to the newline character as this is the
        # setting used by BLIP-2.
        # https://github.com/salesforce/LAVIS/blob/7f00a0891b2890843f61c002a8e9532a40343648/lavis/models/blip2_models/blip2_opt.py#L91-L93
        generate_kwargs["eos_token_id"] = 50118

    generate_kwargs["return_verbs_predict"] = True
    generated_ids,topk,topk_scores = model.generate(**generate_kwargs)  # type: ignore
    print("generated_ids",generated_ids)
    # generated_text =  [g.strip() for g in processor.batch_decode(generated_ids, skip_special_tokens=True)]
    generated_text =  [g.strip().replace('<unk>', '<').replace('<extra_id_1>','<' ).replace('<extra_id_2>','>').replace('<pad>', '').replace('</s>','') for g in processor.batch_decode(generated_ids, skip_special_tokens=False)]
    
    # print( generated_text,topk,topk_scores,"\n")
    return generated_text,topk,topk_scores


def eval(model:TpHiclipForConditionalGeneration, processor:Blip2Processor,args, batch_size,preSampled,topk_k,
        subsample_frame_num:int, in_context_query_map_file:str,context_frames_path:str,query_frames_path:str,save_file:str):
    idx=0
    video_path_handler = VideoPathHandler()
    # uniformly subsample 8 frames
    subsampler = UniformTemporalSubsample(subsample_frame_num)

    with open(in_context_query_map_file,"r") as f, open(save_file,"w") as s:
        batched_num=0
        batched_videos_and_texts=[]
        batched_context_verb_idx=[]
        batched_Querys=[]
        for line in f:           
            mapCQ=json.loads(line)
            videos_and_texts=[]

            prompt=random.choice(PROMPTS)
            if preSampled:
                for c,n in [(mapCQ["context"][i],mapCQ["context_narrations"][i]) for i in range(len(mapCQ["context"])) ]:
                    videos_and_texts+=[
                        f"{context_frames_path}/{c}",
                        clean_t5(prompt),                    
                        n,
                    ]
            videos_and_texts+=[
                f"{query_frames_path}/{mapCQ['query']}",
                clean_t5(prompt),
            ]
            context_verb_idx = mapCQ["context_verb_idx"]
            batched_context_verb_idx.append(context_verb_idx)
            batched_videos_and_texts.append(videos_and_texts)
            batched_Querys.append(mapCQ['query'])
            batched_num+=1
            if batched_num==batch_size:
                # print("videos_and_texts",videos_and_texts)
                generated_text,topk,scores=generate(model,processor,batched_videos_and_texts,batched_context_verb_idx,video_path_handler,subsampler,preSampled=preSampled,topk=topk_k)
                for i in range(batch_size):
                    s.write(f"{batched_Querys[i]} {topk[i]} {scores[i]} {generated_text[i]}\n")
                    print(idx,f"{batched_Querys[i]} {topk[i]} {scores[i]} {generated_text[i]}\n")
                    idx+=1
                batched_num=0
                batched_videos_and_texts=[]
                batched_context_verb_idx=[]
                batched_Querys=[]


def line_count(file_path ):

    line_count = 0
    try:
        with open(file_path, 'r') as file:
            for line in file:
                line_count += 1
    except FileNotFoundError:
        print(f"File not found: {file_path}")

    print(f"The file {file_path} contains {line_count} lines.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate action narrations using an EILEV-trained model."
    )
    parser.add_argument("--model", default="../trained_pivlm_vidsitu_test")
    parser.add_argument("--processor", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--in_context_query_map_file",required=True)
    parser.add_argument("--in_context_frames_dir", required=True)
    parser.add_argument("--eval_frames_dir", required=True)
    parser.add_argument("--save_file",required=True)
    parser.add_argument("--subsample_frame_num",default=16)
    parser.add_argument("--verb_prompts_file", default="../some_video/verb_prompt.json")
    parser.add_argument("--batch_size",type=int,default=2)
    parser.add_argument("--preSampled", action="store_true")
    parser.add_argument("--topk",type=int,default=4)
    args = parser.parse_args()

    model = TpHiclipForConditionalGeneration.from_pretrained(args.model).to(
        args.device
    )
    if args.processor is None:
        args.processor = args.model
    processor = Blip2Processor.from_pretrained(args.processor)
    with open(args.verb_prompts_file, 'r') as f:
        verb_prompts=json.load(f) 

    prefix_input_tokens=processor.tokenizer(
                # prepend a space before each class name as the tokenizer
                # treats a word preceded by a space as a separate token.
                "Please Answer following questions about event happened in the corresponding video :\n" ,
                add_special_tokens=False,
                return_tensors="pt",
            )
    if processor.tokenizer.bos_token_id is not None:
        prefix_input_tokens['input_ids']=torch.cat((torch.Tensor([processor.tokenizer.bos_token_id]).to(prefix_input_tokens['input_ids'].dtype).unsqueeze(0),prefix_input_tokens['input_ids']),dim=1)
        prefix_input_tokens['attention_mask']=torch.cat((torch.Tensor([1]).to(prefix_input_tokens['attention_mask'].dtype).unsqueeze(0),prefix_input_tokens['attention_mask']),dim=1)
    
    model.SetPrefix(prefix_input_tokens)
    if args.debug:
        logging.basicConfig(level=logging.DEBUG)
    line_count(args.in_context_query_map_file)
    t5= 'T5ForConditionalGeneration'==model.language_model.__class__.__name__
    context_data = ContextFrameSampler(
        args.in_context_frames_dir,
        verbs2videos=[ verb_info["videos"] for verb_info in verb_prompts],
        collate_fn=DataCollatorForInterleavedVideoSeq2Seq(
            processor.tokenizer,
            pad_to_multiple_of=8 #if training_args.fp16 or training_args.bf16 else None,
        ),
        transform=Preprocessor_Stage2(
            processor.tokenizer,
            model.config.num_query_tokens,
            model.config.use_decoder_only_language_model,
            add_eos=False,
            t5=t5,
            video_transform=Compose(
                [
                    UniformTemporalSubsample(16),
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

    prompts_input_tokens=[processor.tokenizer(
        # prepend a space before each class name as the tokenizer
        # treats a word preceded by a space as a separate token.
        clean_t5("\n" + verb_info["summary"] ),
        add_special_tokens=False,
        return_tensors="pt",
    )for verb_info in verb_prompts]
    model.SetPromptsForAllVerbs(prompts_input_tokens)
    model.SetPaddingIds(padding_input_ids=processor.tokenizer.pad_token_id,padding_label=None)
    eval(model,processor,args,
        batch_size=args.batch_size,
        preSampled=args.preSampled,
        topk_k=args.topk,
        subsample_frame_num=args.subsample_frame_num,
        in_context_query_map_file=args.in_context_query_map_file,
        context_frames_path=args.in_context_frames_dir,
        query_frames_path=args.eval_frames_dir,
        save_file=args.save_file
        )
