import torch
import transformers
from transformers import PreTrainedTokenizer
import json

processor = transformers.Blip2Processor.from_pretrained(
        "../Salesforce/blip2-opt-2.7b"
    )
#input_ids=torch.load('trash/test_save_tensor.pt')
with open("tensor.txt") as f:
    input_ids=json.load(f)
    for i in input_ids:
        text=processor.tokenizer.decode(i)
        print(text)
