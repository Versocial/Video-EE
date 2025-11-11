

with open("output/predictions/output/predictions/trained_eilev_vidsitu_12_12.0shot.out","r") as pred,open("output/predictions/trained_eilev_vidsitu_11_5_14220.0shot.vstates.out","w") as default:
    video_id=""
    # count=0
    for l in pred.readlines():
        s=l.split(' ')
        if len(s)<2:
            continue
        elif video_id!=s[0]:
            default.write(l)
            video_id=s[0]
        #     count=0
        # count+=1

limits=[6,8,12,16]

for limit in limits:
    with open("output/predictions/trained_eilev_vidsitu_11_5_14220.0shot.out","r") as pred,open("../some_meta/vsann_valid_lb_new.json.csv","r")as val_label,open(f"output/predictions/trained_eilev_vidsitu_11_5_14220.0shot.vstates.verbGT.{limit}.out","w") as default:
        val_dict={}
        for l in val_label:
            val_dict[l.split(',')[0]]=[l.split(',')[-3]]
        print(val_dict)
        video_id=""
        count=0
        to_write=""
        for l in pred.readlines():
            s=l.split(' ')
            if len(s)<2:
                continue

            if video_id!=s[0]:
                default.write(to_write)
                video_id=s[0]
                to_write=l
                count=0
            count+=1

            if s[1]==val_dict[s[0]][0] and count<=limit:
                to_write=l
        
        default.write(to_write)