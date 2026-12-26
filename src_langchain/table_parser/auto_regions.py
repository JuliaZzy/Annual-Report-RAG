"""Content-based raster table candidates, using only Pillow and NumPy."""
import numpy as np
from .image_regions import deskew


def rule_regions(image):
    gray=image.convert('L');gray.thumbnail((1600,2000))
    a=np.asarray(gray)<165;h,w=a.shape;segments=[]
    for y,line in enumerate(a):
        edges=np.diff(np.r_[False,line,False].astype(int))
        for x0,x1 in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            if x1-x0>=max(30,w*.12):segments.append((int(x0),y,int(x1)))
    rules=[]
    for x0,y,x1 in segments:
        found=next((r for r in reversed(rules[-20:]) if y-r[3]<=3 and min(x1,r[2])-max(x0,r[0])>=.8*min(x1-x0,r[2]-r[0])),None)
        if found:found[0]=min(found[0],x0);found[2]=max(found[2],x1);found[3]=y
        else:rules.append([x0,y,x1,y])
    groups=[]
    for x0,y,x1,end in rules:
        found=next((g for g in groups if y-g[3]<=h*.5 and min(x1,g[2])-max(x0,g[0])>=.8*min(x1-x0,g[2]-g[0])),None)
        if found:found[0]=min(found[0],x0);found[2]=max(found[2],x1);found[3]=end;found[4].append((y,end))
        else:groups.append([x0,y,x1,end,[(y,end)]])
    boxes=[]
    for x0,y0,x1,y1,lines in groups:
        if len(lines)<2 or y1-y0<h*.025:continue
        # Adjacent bottom/top rules separate vertically stacked tables.
        cuts=[(b+c)/2 for (a,b),(c,d) in zip(lines,lines[1:]) if 0<c-b<=max(4,h*.018) and c-y0>h*.16 and y1-c>h*.16]
        bands=[y0]+cuts+[y1]
        for top,bottom in zip(bands,bands[1:]):
            if bottom-top>h*.04:boxes.append([max(0,x0-4)/w,max(0,top-4)/h,min(w,x1+4)/w,min(h,bottom+4)/h])
    return boxes


def valid_box(box):
    return isinstance(box,list) and len(box)==4 and all(isinstance(x,(int,float)) and not isinstance(x,bool) for x in box) and 0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1


def preprocess(image,clockwise=0):
    if clockwise not in (0,90,180,270):raise ValueError('Unsupported coarse rotation')
    coarse=image.convert('RGB').rotate(-clockwise,expand=True,fillcolor='white')
    result,skew=deskew(coarse)
    return result,dict(coarse_clockwise=clockwise,deskew=skew,original_size=list(image.size),upright_size=list(result.size))
