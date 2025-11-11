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
from transformers import Blip2Processor
from torchvision.transforms import Compose, RandomHorizontalFlip, Resize

from eilev.data.utils import DataCollatorForInterleavedVideoSeq2Seq, generate_input_ids_and_labels_from_interleaved
from eilev.model.utils import process
from eilev.model.v2 import  VideoBlipForConditionalGeneration
from torch.nn.utils.rnn import pad_sequence

PROMPTS = [
    "What is the event happening in the video and things involved in ? Answer : ",
    # "Q: How to describe what is happening in the video? A:",
    # "Describe event happening in the given video :"
]


def getInputs(
    model:  VideoBlipForConditionalGeneration,
    processor: Blip2Processor,
    videos_and_texts,):
    prompts: list[tuple[str, int]] = [("", 0)]
    for video_or_text in videos_and_texts:
        stripped = video_or_text.strip()
        # print(stripped)
        if len(stripped)<100 and Path(stripped).is_dir():
            # we have a video, so start a new text block
            # if the previous text block is not empty
            if prompts[-1][0] != "":
                prompts.append(("", 0))      
            
            # ignore frames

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
    # batched_inputs.append(inputs)
    return inputs

def generate(
    model:  VideoBlipForConditionalGeneration,
    processor: Blip2Processor,
    batched_videos_and_texts,
    video_path_handler,
    subsampler,
    batched_inputs
) -> str:
    # process the inputs
    frames_list: list[torch.Tensor] = []
    frames_path=""
    for videos_and_texts in batched_videos_and_texts:
        for video_or_text in videos_and_texts:
            stripped = video_or_text.strip()
            # print(stripped)
            if len(stripped)<100 and Path(stripped).is_dir():
                # we have a video, so start a new text block
                # if the previous text block is not empty
                if frames_path != stripped:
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
                else:
                    frames_list.append(frames_list[-1])
            else:
                logging.debug(f'"{stripped}" is not a file, so treating it as text.')
    
    # print("fl",frames_list[0].shape,batched_inputs[0]["input_ids"].shape,batched_inputs[0]["video_input_mask"].shape)
    generate_kwargs = {
        "pixel_values": torch.stack(frames_list).to(model.device),
        "input_ids": pad_sequence([inputs["input_ids"]for inputs in batched_inputs],batch_first=True,padding_value=1).to(model.device),
        "attention_mask": pad_sequence([torch.ones_like(inputs["input_ids"])for inputs in batched_inputs],batch_first=True,padding_value=0).to(model.device),
        "video_input_mask": pad_sequence([inputs["video_input_mask"]for inputs in batched_inputs],batch_first=True,padding_value=0).to(model.device),
        "max_new_tokens": 256,
        "min_new_tokens": 16,
        "num_beams": 5,
        "do_sample": False,
        "length_penalty": -1,
    }
    # print(generate_kwargs["pixel_values"].shape,generate_kwargs["input_ids"].shape,generate_kwargs["video_input_mask"].shape)
    if model.config.text_config.architectures[0] == "OPTForCausalLM":
        # if the LLM is OPT, set eos_token_id to the newline character as this is the
        # setting used by BLIP-2.
        # https://github.com/salesforce/LAVIS/blob/7f00a0891b2890843f61c002a8e9532a40343648/lavis/models/blip2_models/blip2_opt.py#L91-L93
        generate_kwargs["eos_token_id"] = 50118

    generated_ids = model.generate(**generate_kwargs)  # type: ignore
    # print("generated_ids",generated_ids)
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)
    # print("generated_txt",generated_text)
    return generated_text


def eval(model: VideoBlipForConditionalGeneration, processor:Blip2Processor,args, batch_size,query_file,
        subsample_frame_num:int, verb2prompt_map:dict[str,str],query_frames_path:str,save_file:str):
    idx=0
    video_path_handler = VideoPathHandler()
    # uniformly subsample 8 frames
    subsampler = UniformTemporalSubsample(subsample_frame_num)

    with  open(save_file,"w") as s,open(query_file,"r")as f:
        batched_num=0
        # max_verbPrompt_len=0
        max_inputs_len=0
        batched_videos_and_texts=[]
        batched_Querys=[]
        batched_verbs=[]
        batched_inputs = []
        f_lines=f.readlines()
        for i,line in enumerate(f_lines):           
            mapCQ=json.loads(line)
            prompt=random.choice(PROMPTS)
            videos_and_texts=[
                f"{query_frames_path}/{mapCQ['query']}",
                "Considering : "+verb2prompt_map[mapCQ['verb_id']],
                prompt,
            ]
            inputs=getInputs(model,processor,videos_and_texts)
            inputs_len_next=len(inputs["input_ids"])
            memory_to_use=(batched_num+1)*(max(max_inputs_len, inputs_len_next)+8)
            # print("batch_num",batched_num,memory_to_use,max_inputs_len,batched_num*max_inputs_len)
            if batched_num+1>batch_size or memory_to_use>672 : #!:768 is casually
                print("batch_num",batched_num,memory_to_use,max_inputs_len,batched_num*max_inputs_len)
                # print("videos_and_texts",batched_videos_and_texts)
                batched_videos_and_texts,
    
                generated_text=generate(model,processor,batched_videos_and_texts,video_path_handler,subsampler,batched_inputs)
                for i in range(batched_num):
                    s.write(f"{batched_Querys[i]} {batched_verbs[i]} {generated_text[i]}\n")
                    print(idx,f"{batched_Querys[i]} {batched_verbs[i]} {generated_text[i]}\n")
                    idx+=1
                batched_num=1
                max_inputs_len= inputs_len_next
                batched_videos_and_texts=[videos_and_texts]
                batched_verbs=[mapCQ['verb_id']]
                batched_Querys=[mapCQ['query']]
                batched_inputs=[inputs]
            else:
                batched_num+=1
                max_inputs_len=max(max_inputs_len, inputs_len_next)
                batched_videos_and_texts.append(videos_and_texts)
                batched_Querys.append(mapCQ['query'])
                batched_verbs.append(mapCQ['verb_id'])
                batched_inputs.append(inputs)
        #:ending:!
        generated_text=generate(model,processor,batched_videos_and_texts,video_path_handler,subsampler,batched_inputs)
        for i in range(batch_size):
                    s.write(f"{batched_Querys[i]} {batched_verbs[i]} {generated_text[i]}\n")
                    print(idx,f"{batched_Querys[i]} {batched_verbs[i]} {generated_text[i]}\n")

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
    parser.add_argument("--eval_frames_dir", required=True)
    parser.add_argument("--save_file",required=True)
    parser.add_argument("--subsample_frame_num",default=16)
    parser.add_argument("--batch_size",type=int,default=2)
    parser.add_argument("--preSampled", action="store_true")
    parser.add_argument("--topk",type=int,default=4)
    parser.add_argument("--verb2prompt_map_file",type=str)
    parser.add_argument("--query_file",type=str)
    args = parser.parse_args()

    model =  VideoBlipForConditionalGeneration.from_pretrained(args.model).to(
        args.device
    )
    if args.processor is None:
        args.processor = args.model
    processor = Blip2Processor.from_pretrained(args.processor)
    with open(args.verb2prompt_map_file, 'r') as f:
        verb2prompt_map=json.load(f) 

    if args.debug:
        logging.basicConfig(level=logging.DEBUG)
    line_count(args.query_file)
    
    eval(model,processor,args,
        batch_size=args.batch_size,
        query_file=args.query_file,
        subsample_frame_num=args.subsample_frame_num,
        query_frames_path=args.eval_frames_dir,
        save_file=args.save_file,
        verb2prompt_map=verb2prompt_map
        )
