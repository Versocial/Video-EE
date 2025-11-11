# # Run `python samples/eilev_generate_action_narration.py --help` for details
# # By default, the demo uses `kpyu/eilev-blip2-opt-2.7b`, which requires about 16GB of VRAM.
# python samples/eilev_generate_action_narration_vidsitu.py \
#   --model ../trained_eilev_vidsitu_5_15 \
#    ../some/train/v_eo6MfN5Lcws_seg_75_85_5 \
#   "what is the event happening and things involved in?" \
#   "Answer:The Event ,or verb [Verb# look.01 (vision)] is happening, while the <looker> is [Arg0# man in navy blue sweater],<thing looked at or for or on> is [Arg1# fat man],<direction> is [ArgM# ...],<manner> is [ArgM# ...],Scene of the Event is [Scene# room]." \
#   ../some/train/v_pYaJ7p8RrzM_seg_0_10_4 \
#   "what is the event happening and things involved in?" \
#   "Answer:The Event ,or verb [Verb# situate.01 ((cause to) be located)] is happening, while the <thing situated> is [Arg1# man in gray suit],<place> is [Arg2# inside a large metal piping],Scene of the Event is [Scene# an alleyway]." \
#   ../some/train/v_Ur1StpqHA1M_seg_110_120_1 \
#   "what is the event happening and things involved in?" \
#   "Answer:The Event ,or verb [Verb# notice.01 (become aware of)] is happening, while the <noticer> is [Arg0# girl],<noticed> is [Arg1# blood],<location> is [ArgM# on doll]." \
#   ../some/train/v_KISK76nF-XE_seg_120_130_2 \
#   "what is the event happening and things involved in?" \
#   "Answer:The Event ,or verb [Verb# stare.01 (look intently)] is happening, while the <looker> is [Arg0# woman with red hair],<looked at> is [Arg1# man with white shirt],<direction> is [ArgM# downward],<manner> is [ArgM# calmly],Scene of the Event is [Scene# bedroom]." \
#   ../some/test/v_dDQ0rUdj0KM_seg_0_10_3 \
#   "what is the event happening and things involved in?" "Answer:"
mdl=trained_videoblip_no_lora_9_10
mdl_path=trained_videoblip_no_lora_9_10
python samples/eilev_generate_action_narration_vidsitu.py \
  --model ../$mdl \
  --in_context_query_map_file ../some_video/pivlm-0-shot.jsonl \
  --in_context_frames_dir ../some_video/train \
  --eval_frames_dir ../some_video/test \
  --save_file ../output/$mdl_path.0shot.out


  
mdl=trained_eilev_vidsitu_11_5_14220
mdl_path=trained_eilev_vidsitu_11_5/checkpoint-14220

python samples/eilev_generate_action_narration_vidsitu_v2_srl_fook.py \
  --batch_size 4 \
  --model ../vee_ckp/$mdl_path \
  --verb2prompt_map_file ../some_meta/map_verb2prompt.json \
  --query_file ../some_meta/map_train.jsonl \
  --eval_frames_dir ../some \
  --save_file "./output/predictions/$mdl.train.0shot.out"

#mdl=trained_eilev_vidsitu_5_26
#python samples/eilev_generate_action_narration_vidsitu.py \
#	  --model ../$mdl \
#	    --in_context_query_map_file ../some/vidsitu-4-shot_candidate.jsonl \
#	      --in_context_frames_dir ../some/train \
#	        --eval_frames_dir ../some/test \
#		  --save_file ../output/$mdl.4shot.candidate.out
