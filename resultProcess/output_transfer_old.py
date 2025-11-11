import re
import json
import argparse
import pickle
 
def processArg(text:str)->str:
    combined_pattern = re.compile(r'(<[^>]*>|\[[^\]]*\])')
    combined_matches = combined_pattern.findall(text)

    print("Combined matches:", combined_matches)

    i=0
    answer={"vb_id": "speak.01"}
    while i<len(combined_matches):
        words=combined_matches[i]
        predict=words[len(words.split('#')[0])+1:-1].strip()
        if words[0]=='[':
            argType=words[1:].split('#')[0].strip()
            if argType=='Verb':
                answer["vb_id"]=words[1:-1].split('#')[1].strip().split(' ')[0]
            elif argType in ['Arg0','Arg1','Arg2','Arg3','Arg4','Arg5']:
                answer[argType]=predict
            elif argType in['Scene','scene']:
                answer['AScn']=predict
            elif argType =='ArgM':
                if discribe=='direction':
                    answer['ADir']=predict
                elif discribe=='manner':
                    answer['AMnr']=predict
                elif discribe=='location':
                    answer['ALoc']=predict
                elif discribe=='"purpose"':
                    answer['APrp']=predict
                elif discribe=='goal':
                    answer['AGol']=predict    
        if words[0]=='<':
            discribe=words[1:-1].strip()
        i+=1
    return answer



if __name__=='__main__':
    parser = argparse.ArgumentParser(
        description="transfer predictions to such format."
    )
    parser.add_argument("--task",required=True)
    parser.add_argument("--predict",required=True)
    args = parser.parse_args()
    
    with open("map.json",'r')as f:
        mapVideoIdx=json.load(f)
    results={

    }
    input_file=args.predict

    with open(input_file)as input_f:
        for line in input_f:
            line=line.strip()
            video=line.split(' ')[0][:-2]
            clip=line.split(' ')[0][-1]
            text=line[len(video):]
            
            output=processArg(text)
            # print(output,video,clip,line.split(' ')[0])
            if mapVideoIdx[video] not in results.keys():
                # print(results)
                results[int(mapVideoIdx[video])]={}
            results[mapVideoIdx[video]][f"Ev{clip}"]=output

    to_print_out=[

    ]
    if args.task=='vb_arg':
        for i in range(0,len(results.keys())):
            to_print_out.append({
                "ann_idx":i,
                "vb_output":results[i]
            })
    elif args.task=='vb':
        for i in range(0,len(results.keys())):
            vbs_pred_2=[results[i][f"Ev{j}"]["vb_id"] for j in range(1,1+5)]*2
            all_vbs_pred=[
                vbs_pred_2[j:j+5] for j in range(0,5)
            ]
            print("vbs_pred",vbs_pred_2)
            print("all_vbs_pred",all_vbs_pred)
            to_print_out.append({
                "ann_idx":i,
                "pred_vbs_ev":all_vbs_pred,
                "pred_scores_ev":[
                    [1.0,0,0,0,0] for j in range(5)
                ]
            })

    # pickle a variable to a file
    file = open(f"{input_file}_{args.task}.pkl", 'wb')
    pickle.dump(to_print_out, file)
    file.close()

    file = open(f"{input_file}_{args.task}.json", 'w')
    json.dump(to_print_out, file)
    file.close()