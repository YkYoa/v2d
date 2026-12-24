import json,re,glob,os,urllib.request,collections
os.chdir(os.path.expanduser('~/v2d'))
tr=set(json.load(open('video_to_data/reconstruction/modules/v2d_cari4d/lib/cari4d/splits/daniel-hoi-train-commercial-moge2-2126.json'))['train'])
days=collections.Counter(s[:7] for s in tr); print('train months',dict(days))
sub=[os.path.basename(l.strip())[:-4] for l in open('data/form_hoi/subset.txt') if l.strip()]
print('30 seq local, in train:',sum(s in tr for s in sub))
for f in sorted(glob.glob('m3/data/formhoi_t1/gt/*.json')):
    s=os.path.basename(json.load(open(f))['seq_dir'].rstrip('/')); print(f[-8:-5],s,'IN TRAIN' if s in tr else '-')
tok=[l.split('=',1)[1].strip().strip('"\'') for l in open('.env') if l.startswith('HF_TOKEN=')][0]
u='https://huggingface.co/api/datasets/nvidia/form-hoi/tree/main/data?limit=1000'; fs=[]
while u:
    r=urllib.request.urlopen(urllib.request.Request(u,headers={'Authorization':'Bearer '+tok}),timeout=40); fs+=json.load(r)
    m=re.search(r'<([^>]+)>; rel="next"',r.headers.get('Link') or ''); u=m and m.group(1)
A={os.path.basename(x['path'])[:-4]:x['size'] for x in fs if x['path'].endswith('.tar')}
new=[s for s in A if s not in tr]
obj=lambda s:re.sub(r'(_\d+)$','',s[20:])
print('release',len(A),'TB %.2f'%(sum(A.values())/1e12),'| in train',len(A)-len(new),'| not in train',len(new),'TB %.2f'%(sum(A[s] for s in new)/1e12))
print('median GB',sorted(A.values())[len(A)//2]/1e9)
print('new months',dict(collections.Counter(s[:7] for s in new)))
