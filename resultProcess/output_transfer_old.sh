output='../output/predictions/trained_videoblip_no_lora_9_10.0shot.out'

python output_transfer_old.py \
    --predict $output \
    --task 'vb_arg'
python output_transfer_old.py \
    --predict $output \
    --task 'vb'
