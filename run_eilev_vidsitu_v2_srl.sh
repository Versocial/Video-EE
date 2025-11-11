mdl=trained_eilev_vidsitu_12_12
mdl_path=trained_eilev_vidsitu_12_12
python samples/eilev_generate_action_narration_vidsitu_v2_srl_fook.py \
  --batch_size 2 \
  --model ../vee_ckp/$mdl_path \
  --verb2prompt_map_file ../some_meta/map_verb2prompt.json \
  --query_file ../some_meta/map_val_context.jsonl \
  --eval_frames_dir ../some \
  --save_file "./output/predictions/$mdl.1shot.out"
