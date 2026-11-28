"""Procedural witness photos of a bench slide and stationary rail finish."""
from datetime import datetime,timedelta,timezone

import numpy as np
from PIL import Image,ImageDraw

from .frame import Frame,Scene

WIDTH,HEIGHT=466,288
TRAINING_SOURCE="slidefolio-hand-slide-l5-v1"
TRAINING_LABEL="L-5 · Slide witness sequence"


def slide_image(index):
    y,x=np.indices((HEIGHT,WIDTH))
    frame=(x>=36)&(x<=431)&(y>=43)&(y<=247)
    rail=(x>=65)&(x<=397)&(y>=86)&(y<=205)
    plot=(x>=116)&(x<=339)&(y>=126)&(y<=162)
    result=np.full((HEIGHT,WIDTH,3),[54,61,61],dtype=float)
    texture=3*np.sin((x+y)/14)+3*np.cos(x/9)+2*np.cos(y/17)
    result[frame]=[162,171,166]
    result[frame]+=texture[frame,None]
    result[rail]=[118,133,131]
    result[rail]+=2*texture[rail,None]
    result[plot]=[67,80,79]
    for cy in (92,192):
        groove=rail&(abs(y-cy)<3)
        result[groove]=[76,90,89]
    point=(223,221,222,223)[index]
    pin=(x==point)&(y>=140)&(y<=150)
    result[pin]=[241,239,223]
    dent=rail&((x-98)**2+(y-179)**2<73)
    result[dent]=[53,61,56]
    for mx,colour in ((63,[47,101,160]),(388,[179,94,67]),(407,[109,142,111])):
        result[(abs(x-mx)<8)&(y>=54)&(y<=66)]=colour
    image=Image.fromarray(np.rint(np.clip(result,0,255)).astype(np.uint8))
    draw=ImageDraw.Draw(image)
    draw.text((81,55),"L-5 / BENCH SLIDE",fill=(58,72,69))
    for stamp in range(146,331,13):
        draw.line((stamp,126,stamp,133),fill=(112,132,127))
    draw.text((127,225),"WITNESS ROW             GUIDE RAIL",fill=(58,72,69))
    return np.asarray(image)


def survey_frames():
    stamp=datetime(2026,11,28,9,0,tzinfo=timezone.utc)
    names=("L-5 · Start witness","L-5 · Reverse jog","L-5 · Forward jog","L-5 · Probe exposure")
    output=[]
    for index,name in enumerate(names):
        native=np.ones((HEIGHT,WIDTH),dtype=bool)
        if index in (1,2):
            native[224:228,66+index*12:76+index*12]=False
        meta=Scene.read({"name":name,"captured_at":(stamp+timedelta(minutes=index*5)).isoformat(),
            "orientation":"upright","light_mode":"reflected","instrument":"L-5 bench camera",
            "specimen_kind":"travel-witness" if index<3 else "inspection-probe",
            "specimen_part":"pointer-strip","mm_per_pixel":.025,
            "notes":"Procedural hand-slide indicator and stationary rail on the same detector grid."},synthetic=True)
        output.append(Frame(slide_image(index),native,meta))
    return output
