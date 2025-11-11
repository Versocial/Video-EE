

my_limit=("1" "2" "3" "4" "5" "6" "7" "8" "9" "10" "11" "12" "13" "14" "15" "16" "17" "18" "19" "20" "21" "22" "23" "24")
# my_limit=("2" "4" "6" "8" "1" "3" "5" "7")
# my_limit=("13")
all_verbs='verbs_pred/exp.without_negative.ucofia.24.all_verbs_id.json'
# 使用索引遍历数组
for i in "${!my_limit[@]}"; do

    output="../output/predictions/trained_eilev_vidsitu_11_5_14220.0shot.without_negative@24.ucofia.${my_limit[$i]}.out"

    # python output_transfer_with_verb.py \
    #     --predict $output \
    #     --verb $all_verbs \
    #     --task 'vb_arg'
    python output_transfer_with_verb.py \
        --predict $output \
        --verb $all_verbs \
        --num "${my_limit[$i]}" \
        --task 'vb'
done