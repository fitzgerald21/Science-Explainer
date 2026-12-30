#!/bin/bash
# prev.sh "<t t t ...>" out.png [cols] : parallel preview contact sheet
S=${S:-/tmp/claude-0/s/798031279604/scratchpad}; D=$(mktemp -d $S/prev.XXXX); export PDB_DIR=$S/pdb VO_DIR=$S/vo OUT=$D OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo $1 | tr ' ' '\n' | awk '{a[NR%4]=a[NR%4]","$1} END{for(i in a) print substr(a[i],2)}' | xargs -P4 -I{} python -W ignore render.py still {} ${4:-640 360 2} 2>&1 | grep -v "^$" | tail -${TL:-14}
python - $D $2 ${3:-3} <<'PY'
import sys,glob
from PIL import Image,ImageDraw
fs=sorted(glob.glob(sys.argv[1]+"/s_*.png"));n=int(sys.argv[3]);I=[Image.open(f) for f in fs];w,h=I[0].size
o=Image.new("RGB",(w*n,h*((len(I)+n-1)//n)))
for i,(im,f) in enumerate(zip(I,fs)): ImageDraw.Draw(im).text((6,h-14),f[-11:-4],fill="yellow"); o.paste(im,(i%n*w,i//n*h))
o.save(sys.argv[2])
PY
rm -r $D
