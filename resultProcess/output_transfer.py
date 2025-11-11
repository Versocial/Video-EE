import re
import json
import argparse
import pickle
 
def processArg(text:str)->str:
    combined_pattern = re.compile(r'(<[^>]*>|\[[^\]]*\])')
    combined_matches = combined_pattern.findall(text)

    # print("Combined matches:", combined_matches)

    i=0
    answer={"vb_id": "speak.01"}
    discribe = None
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
                if discribe ==None:
                    print("discribe is None !")
                elif discribe=='direction':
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
    with open("verb_prompt.json",'r')as f:
        mapIdx2Verb={item["id"]:item["verb"] for item in json.load(f)}
    results={

    }
    all_verbs_pred={

    }
    all_scores_pred={

    }
    input_file=args.predict
    sum_in=0
    sum_not_in=0
    sum_in_topk=0
    sum_not_in_topk=0
    topk=5-1
    # clip0=0
    # video0='0'
    with open(input_file)as input_f:
        for line in input_f:
            line=line.strip()
            if len(line)==0:
                continue
            head=line.split(' ')[0]
            video=head[:-2]
            clip=int(head[-1])

            # if(clip==1 and clip0%5==4):
            #     video=video0
            # video0=video
            # clip=clip0%5+1
            # clip0+=1


            verbs_predict=json.loads(line.split(']')[0][len(head):]+']')
            verbs_predict=[mapIdx2Verb[i] for i in verbs_predict]
            scores_predict=json.loads(line.split(']')[1]+']')[:topk+1]
            print(video,clip,"!!")
            # input()
            
            text=line[len(line.split(']')[1])+1:]
            
            output=processArg(text)
            # print(output,video,clip,line.split(' ')[0])
            if mapVideoIdx[video] not in results.keys():
                # print(results)
                results[int(mapVideoIdx[video])]={}
            if  mapVideoIdx[video] not in all_verbs_pred.keys():
                all_verbs_pred[int(mapVideoIdx[video])]=[[],[],[],[],[]]
                all_scores_pred[int(mapVideoIdx[video])]=[[],[],[],[],[]]
            print("vb_id",output["vb_id"],verbs_predict)
            setLLMpredictFirst=True
            if setLLMpredictFirst:
                if output["vb_id"] not in verbs_predict[:topk]:
                    verbs_predict=[output["vb_id"]]+verbs_predict[:topk]
                    print("!@",verbs_predict)
                    sum_not_in_topk+=1
                else :
                    verbs_predict.remove( output["vb_id"])
                    print("!",verbs_predict)
                    verbs_predict=[output["vb_id"]]+verbs_predict[:topk]
                    print("!!",verbs_predict)
                    sum_in_topk+=1
            
            print("results",output["vb_id"],verbs_predict)
            # verbs_predict=verbs_predict[:5]
            # input()
            results[mapVideoIdx[video]][f"Ev{clip}"]=output
            all_verbs_pred[mapVideoIdx[video]][clip-1]=verbs_predict
            all_scores_pred[mapVideoIdx[video]][clip-1]=scores_predict
    to_print_out=[

    ]
    print("sum_in-sum_not_in",sum_in_topk,sum_not_in_topk)
    if args.task=='vb_arg':
        for i in range(0,len(results.keys())):
            to_print_out.append({
                "ann_idx":i,
                "vb_output":results[i]
            })
    elif args.task=='vb':
        
        for i in range(0,len(results.keys())):
            # vbs_pred_2=[results[i][f"Ev{j}"]["vb_id"] for j in range(1,1+5)]*2
            # all_vbs_pred=[
            #     vbs_pred_2[j:j+5] for j in range(0,5)
            # ]
            # print("vbs_pred",vbs_pred_2)
            to_print_out.append({
                "ann_idx":i,
                "pred_vbs_ev":all_verbs_pred[i],
                "pred_scores_ev":all_scores_pred[i]
            })

    # pickle a variable to a file
    file = open(f"{input_file}_{args.task}.pkl", 'wb')
    pickle.dump(to_print_out, file)
    file.close()

    file = open(f"{input_file}_{args.task}.json", 'w')
    json.dump(to_print_out, file)
    file.close()

