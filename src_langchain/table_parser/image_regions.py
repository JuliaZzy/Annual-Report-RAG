"""无权重图像预处理：按长横线投影估计倾斜、寻找横线、输出局部裁图。"""
import numpy as np
from PIL import Image


def estimate_skew(image, limit=4.0, step=.2):
    gray=image.convert('L');gray.thumbnail((900,900))
    mask=gray.point(lambda p:255 if p<150 else 0)
    def score(angle):
        a=np.asarray(mask.rotate(float(angle),resample=Image.Resampling.NEAREST,expand=True,fillcolor=0))>0
        rows=a.sum(axis=1);return float(np.maximum(rows-a.shape[1]*.25,0).astype(float).dot(np.maximum(rows-a.shape[1]*.25,0)))
    candidates=np.arange(-limit,limit+step/2,step)
    angle=max(candidates,key=score)
    fine=np.arange(max(-limit,angle-step),min(limit,angle+step)+.025,.05)
    angle=float(max(fine,key=score));base=score(0);best=score(angle)
    if best<base*1.03:angle=0.0
    return dict(angle=round(angle,3),base_score=base,best_score=best,gain=best/max(base,1))


def deskew(image):
    info=estimate_skew(image)
    result=image.convert('RGB').rotate(info['angle'],resample=Image.Resampling.BICUBIC,expand=True,fillcolor='white')
    return result,info

