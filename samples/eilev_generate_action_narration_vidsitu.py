import argparse
import logging
from pathlib import Path
import json
import random
import torch
from pytorchvideo.data.video import VideoPathHandler
from pytorchvideo.transforms import UniformTemporalSubsample
from transformers import Blip2Processor

from eilev.data.utils import generate_input_ids_and_labels_from_interleaved
from eilev.model.utils import process
from eilev.model.v2 import VideoBlipForConditionalGeneration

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
    "what is the event happening and things involved in?",
    "Q: How to describe what is happening in the video? ",
    "Describe event happening in the given video :"

]

def generate(
    model: VideoBlipForConditionalGeneration,
    processor: Blip2Processor,
    videos_and_texts: list[str],
    video_path_handler,
    subsampler
) -> str:
    prompts: list[tuple[str, int]] = [("", 0)]
    frames_list: list[torch.Tensor] = []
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
            # print("@@",type(frames),frames.shape)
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
    )
    # print(inputs.keys())
    # print(inputs['input_ids'].shape, inputs['labels'].shape, inputs['video_input_mask'].shape)
    # process the inputs
    generate_kwargs = {
        "pixel_values": torch.stack(frames_list).to(model.device),
        "input_ids": inputs["input_ids"].unsqueeze(0).to(model.device),
        "video_input_mask": inputs["video_input_mask"].unsqueeze(0).to(model.device),
        "max_new_tokens": 256,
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
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[
        0
    ].strip()
    print(generated_text)
    return generated_text


def eval(model:VideoBlipForConditionalGeneration, processor:Blip2Processor,
    args, in_context_query_map_file:str,context_frames_path:str,query_frames_path:str,save_file:str):
    idx=0
    video_path_handler = VideoPathHandler()
    # uniformly subsample 8 frames
    subsampler = UniformTemporalSubsample(6)
    with open(in_context_query_map_file,"r") as f, open(save_file,"w") as s:
        for line in f:
            mapCQ=json.loads(line)
            videos_and_texts=[]
            prompt=random.choice(PROMPTS)
            for c,n in [(mapCQ["context"][i],mapCQ["context_narrations"][i]) for i in range(len(mapCQ["context"])) ]:
                videos_and_texts+=[
                    f"{context_frames_path}/{c}",
                    prompt,                    
                    "Answer: "+n,
                ]
            videos_and_texts+=[
                f"{query_frames_path}/{mapCQ['query']}",
                prompt,                    
                "Answer: "
            ]

            # print("videos_and_texts",videos_and_texts)
            generated_text=generate(model,processor,videos_and_texts,video_path_handler,subsampler)
            s.write(f"{mapCQ['query']} {generated_text}\n")
            print(idx)
            idx+=1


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
    parser.add_argument("--model", default="../trained_eilev_vidsitu_5_15")
    parser.add_argument("--processor", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--in_context_query_map_file",required=True)
    parser.add_argument("--in_context_frames_dir", required=True)
    parser.add_argument("--eval_frames_dir", required=True)
    parser.add_argument("--save_file",required=True)
    args = parser.parse_args()

    model = VideoBlipForConditionalGeneration.from_pretrained(args.model).to(
        args.device
    )
    if args.processor is None:
        args.processor = args.model
    processor = Blip2Processor.from_pretrained(args.processor)

    if args.debug:
        logging.basicConfig(level=logging.DEBUG)
    line_count(args.in_context_query_map_file)

    eval(model,processor,args,
        in_context_query_map_file=args.in_context_query_map_file,
        context_frames_path=args.in_context_frames_dir,
        query_frames_path=args.eval_frames_dir,
        save_file=args.save_file
        )
