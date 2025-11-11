import json

# limit=6

p=f"resultProcess/verbs_pred/exp.without_negative.ucofia.24.all_verbs.json"
r=f"output/predictions/trained_eilev_vidsitu_11_5_14220.0shot.out"
o=f"resultProcess/verbs_pred/exp.without_negative.ucofia.24.all_verbs_id.json"



sure=[]
if False:
    with open("output/predictions/sure.json","r")as s:
        sure=json.load(s)
print(len(sure))


with open(p,'r') as pred,open(r,"r") as result,open(o,"w",encoding='utf') as output:
    pred=json.load(pred)
    v=''
    ls=[]
    idx=-1
    for l in result:
        if len(l)<3:
            continue
        else:
            idx+=1
        
        v_=l.split(' ')[0]
        if v!=v_ and v!='':
            assert len(ls)==24 and v in pred, f"{len(ls)} {v}"
            pred[v]=[[ls[p].split(' ')[1],p] for p in pred[v]]
            ls=[]
            
        v=v_
        ls.append(l)
    
    assert len(ls)==24 and v in pred, f"{ls} {v}"
    pred[v]=[[ls[p].split(' ')[1],p] for p in pred[v]]
    json.dump(pred,output)   

