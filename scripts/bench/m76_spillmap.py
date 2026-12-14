import re,sys,collections
# usage: spillmap.py file.s kernel
s=open(sys.argv[1]).read().split('\n'); kern=sys.argv[2]
files={}
for l in s:
    m=re.match(r'\s*\.file\s+(\d+)\s+"([^"]*)"(?:\s+"([^"]*)")?',l)
    if m: files[int(m.group(1))]=(m.group(3) or m.group(2)) if m.group(3) else m.group(2)
inside=False; cur=(0,0)
st=collections.Counter(); ld=collections.Counter(); tot=0
order=[]
for l in s:
    if l.startswith(kern+':'): inside=True; continue
    if inside and l.startswith('.Lfunc_end'): break
    if not inside: continue
    m=re.match(r'\s*\.loc\s+(\d+)\s+(\d+)',l)
    if m: cur=(int(m.group(1)),int(m.group(2))); continue
    if 'scratch_store' in l: st[cur]+=1
    elif 'scratch_load' in l: ld[cur]+=1
print('scratch stores',sum(st.values()),'loads',sum(ld.values()))
allk=set(st)|set(ld)
rows=sorted(allk,key=lambda k:-(st[k]+ld[k]))
agg=collections.Counter()
for k in rows[:int(sys.argv[3]) if len(sys.argv)>3 else 40]:
    print('%-40s line %5d  st %4d ld %4d'%(files.get(k[0],'?')[-40:],k[1],st[k],ld[k]))
