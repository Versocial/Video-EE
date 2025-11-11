# mdl=trained_vipic_7_11
# mdl_path=trained_vipic_7_11/checkpoint-7584/
# CUDA_VISIBLE_DEVICES=0 python samples/vipic_generate_action_narration_vidsitu.py \
#   --model ../$mdl_path \
#   --in_context_query_map_file ../some_video/pivlm-5-shot.jsonl \
#   --in_context_frames_dir ../some_video/train \
#   --eval_frames_dir ../some_video/test \
#   --save_file ../output/predictions/${mdl}_7584_static_prompts.5shot.out \
#   --batch_size 1 #\
  # --qformer_prompts_with_verbs 

mdl=trained_vipic_7_11
mdl_path=trained_vipic_7_11/checkpoint-7584
CUDA_VISIBLE_DEVICES='cpu' python samples/vipic_generate_action_narration_vidsitu.py \
  --model ../$mdl_path \
  --in_context_query_map_file ../some_video/pivlm-5-shot.jsonl \
  --in_context_frames_dir ../some_video/train \
  --eval_frames_dir ../some_video/test \
  --save_file ../output/predictions/${mdl}_7584_dynamic_prompts.5shot.out \
  --batch_size 1 \
  --qformer_prompts_with_verbs 
