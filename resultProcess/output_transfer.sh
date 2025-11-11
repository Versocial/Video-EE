my_limit=("6" "8"  "12" "16" )

for i in "${!my_limit[@]}"; do
    output="../output/predictions/trained_eilev_vidsitu_11_5_14220.0shot.vstates.verbGT.${my_limit[$i]}.out"
    python output_transfer_old.py \
        --predict $output \
        --task 'vb_arg'
    python output_transfer_old.py \
        --predict $output \
        --task 'vb'
done