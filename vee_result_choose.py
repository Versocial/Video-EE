import json

c=f"resultProcess/verbs_pred/exp.without_negative.ucofia.24.all_verbs.json"
r="output/predictions/trained_eilev_vidsitu_11_5_14220.0shot.out"
o="output/predictions/trained_eilev_vidsitu_11_5_14220.0shot.without_negative@24.ucofia"
limits=range(1,1+24)
for limit in limits:
    sure=[]
    if False:
        with open("output/predictions/sure.json","r")as s:
            sure=json.load(s)
    print(len(sure))


    with open(c,'r') as choose,open(r,"r") as result,open(f"{o}.{limit}.out","w") as output:
        choose=json.load(choose)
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
                assert len(ls)==24 and v in choose, f"{len(ls)} {v}"
                if idx in sure:
                    output.write(ls[0])
                else:
                    for ans in choose[v]:
                        if ans<limit:
                            break
                    output.write(ls[ans])
                ls=[]
                
            v=v_
            ls.append(l)

        assert len(ls)==24 and v in choose, f"{ls} {v}"
        for ans in choose[v]:
                if ans<limit:
                    break
        output.write(ls[ans])    

