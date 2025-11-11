export PYTHONPATH=$(pwd)
#  my_limit=( "2" "4" "6" "8" "1" "3" "5" "7")

# my_limit=( "2" "4" "6" "8" "10" "12" "14" "16" "18" "20" "22" "24")
# my_limit=("4" "6" "8" "12" "16" )
#  my_limit=("1" "2" "3" "4")
 my_limit=("1" "2" "3" "4" "5" "6" "7" "8" "9" "10" "11" "12" "13" "14" "15" "16" "17" "18" "19" "20" "21" "22" "23" "24")
# 使用索引遍历数组
for i in "${!my_limit[@]}"; do
    mdl=trained_eilev_vidsitu_11_5_14220.0shot.without_negative@24.ucofia.${my_limit[$i]}.out
    # mdl=trained_eilev_vidsitu_11_5_14220.0shot.without_negative.ucofia.${my_limit[$i]}.out
    TASK='vb'
    python vidsitu_code/evl_fns.py \
    --pred_file="./output/predictions/${mdl}_vb.pkl" \
    --split_type='valid' \
    --task_type=$TASK  \
    --out_file="./output/scores/${mdl}_vb.result.json" \
    --split_file_path="./vidsitu_annotations/split_files/vseg_split_valid_lb.json" \
    --vinfo_file_path="./vidsitu_annotations/vinfo_files/vinfo_valid_lb.json" \
    --vsitu_ann_file_path="./vidsitu_annotations/vseg_ann_files/vsann_valid_lb.json"

    # mdl=mvitv2_ec_cat
    TASK='vb_arg'
    python vidsitu_code/evl_fns.py \
    --pred_file="./output/predictions/${mdl}_vb_arg.pkl" \
    --split_type='valid' \
    --task_type=$TASK  \
    --out_file="./output/scores/${mdl}_vb_arg.result.json" \
    ---split_file_path="./vidsitu_annotations/split_files/vseg_split_valid_lb.json" \
    --vinfo_file_path="./vidsitu_annotations/vinfo_files/vinfo_valid_lb.json" \
    --vsitu_ann_file_path="./vidsitu_annotations/vseg_ann_files/vsann_valid_lb.json"

done

