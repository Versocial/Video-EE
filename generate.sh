 CUDA_VISIBLE_DEVICES='cpu' python scripts/general/generate_narration_texts.py \
	--model "Salesforce/blip2-opt-2.7b/" \
	--eval_frames_dir "../some/test" \
	--in_context_query_map_file "../some/vidsitu-4-shot.jsonl" \
	--in_context_example_frames_dir "../some/train" \
	--print_narration_texts

