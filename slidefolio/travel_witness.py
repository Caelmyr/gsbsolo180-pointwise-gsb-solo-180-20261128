"""Capture actual hand-slide witness marks on the original camera raster."""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import rectangle
from .values import InputError, integer, rounded, sequence, value_range


def box_for(frame,options):
    height,width=frame.shape
    ys,xs=rectangle(options.get("points") or [[width*.28,height*.37],[width*.69,height*.63]],frame.shape)
    return [int(xs.start),int(ys.start),int(xs.stop)-1,int(ys.stop)-1]


def box_members(shape,bounds):
    left,top,right,bottom=bounds
    region=np.zeros(shape,dtype=bool)
    region[top:bottom+1,left:right+1]=True
    outline=[[left,top],[right,top],[right,bottom],[left,bottom]]
    return region,outline


def validated_bounds(frame,raw):
    left,top,right,bottom=sequence(raw,"Saved travel rectangle",4,4)
    height,width=frame.shape
    left=integer(left,"Original left",0,width-1)
    top=integer(top,"Original top",0,height-1)
    right=integer(right,"Original right",left,width-1)
    bottom=integer(bottom,"Original bottom",top,height-1)
    return [left,top,right,bottom]


def original_grid(current,source):
    if current.shape!=source.shape or current.metadata.orientation!=source.metadata.orientation:
        raise InputError("Use slide images on the same orthogonal camera grid.")
    if abs(current.metadata.mm_per_pixel/source.metadata.mm_per_pixel-1)>.005:
        raise InputError("Capture all witness views with the same detector spacing.")


def mark_settings(frame,options,bounds):
    left,top,right,bottom=bounds
    row=integer(options.get("row",int(round((top+bottom)/2))),"Original witness row",top,bottom)
    threshold=value_range(options.get("witness_floor",.43),"Minimum actual witness light",0.,1.)
    return row,threshold


def native_mark(frame,bounds,row,threshold):
    left,_,right,_=bounds
    intensity,valid=luminance_from_frame(frame)
    raw=intensity[row,left:right+1]
    support=valid[row,left:right+1]
    match=np.where(support&(raw>=threshold))[0]
    candidates=[{"column":left+int(index),"luminance":float(raw[index])} for index in match]
    winner=candidates[0]["column"] if len(candidates)==1 else None
    return {"original_row":row,"column":winner,"candidate_pointers":candidates,
            "original_row_pixels":int(support.sum()),"requested_row_pixels":len(raw)}


def actual_measurement(frame,bounds,row,threshold):
    region,outline=box_members(frame.shape,bounds)
    light,valid=luminance_from_frame(frame)
    measured=region&valid
    mark=native_mark(frame,bounds,row,threshold)
    pointer=np.zeros(frame.shape,dtype=bool)
    if mark["column"] is not None:
        pointer[row,mark["column"]]=True
    stats={"observed_pixels":int(measured.sum()),"window_pixels":int(region.sum()),
           "original_coverage":share(measured.sum(),region.sum())}
    return outline,mark,stats,{"main":np.where(measured,light,np.nan),"support":measured,
                              "selection":pointer,"uncertain":region&~measured}


def clock_order(frames):
    shots=sorted(frames,key=lambda frame:frame.metadata.captured_at)
    if len({frame.metadata.captured_at for frame in shots})!=len(shots):
        raise InputError("Give separate, ordered original capture times for these witness photographs.")
    for frame in shots[1:]:
        original_grid(frame,shots[0])
    return shots


def ledged_steps(params,count):
    if params.get("jogs") is None:
        return None
    raw=sequence(params.get("jogs"),"Actual hand-wheel jogs",count,count)
    return [integer(value,"Signed hand-wheel step",-1000,1000) for value in raw]


def travel_ledger(frames,params):
    ordered=clock_order(frames)
    first,last=ordered[0],ordered[-1]
    bounds=box_for(first,params)
    row,threshold=mark_settings(first,params,bounds)
    jogs=ledged_steps(params,len(ordered)-1)
    snapshots=[]
    for index,frame in enumerate(ordered):
        mark=native_mark(frame,bounds,row,threshold)
        snapshots.append({"shot":frame.metadata.name,"time":frame.metadata.captured_at,
                          "jog_since_prior":jogs[index-1] if jogs is not None and index else None,**mark})
    source=snapshots[0]["column"]
    finish=snapshots[-1]["column"]
    outline,_,report,arrays=actual_measurement(last,bounds,row,threshold)
    return {"title":"Travel witness ledger","annotation":outline,"native_snapshots":snapshots,
        "statistics":{**report,"original_start_column":source,"original_end_column":finish,
                      "measured_pointer_count":sum(shot["column"] is not None for shot in snapshots),
                      "nominal_displacement_px":finish-source if finish is not None and source is not None else None},
        "guidance":{"bounds_xyxy":bounds,"grid":list(first.shape),"orientation":first.metadata.orientation,
                    "scale_mm":first.metadata.mm_per_pixel,"row":row,"witness_floor":threshold,
                    "original_start_column":source,"original_end_column":finish,
                    "native_snapshots":snapshots,"jogs":jogs},
        "legend":"Reads the actual pointer in three chronological photographs and records the operator's steps."},arrays


def repeat_motion(first,last,params):
    original_grid(last,first)
    if first.metadata.captured_at>=last.metadata.captured_at:
        raise InputError("Select the before photo, then a later after photo.")
    guide=params.get("travel_finding")
    config=guide if guide is not None else params
    if guide is None:
        bounds=box_for(first,params)
    else:
        if guide.get("grid")!=list(first.shape) or guide.get("orientation")!=first.metadata.orientation:
            raise InputError("Select the original grid used for the saved travel finding.")
        bounds=validated_bounds(first,guide.get("bounds_xyxy"))
    row,threshold=mark_settings(first,config,bounds)
    pre=native_mark(first,bounds,row,threshold)
    outline,post,stats,arrays=actual_measurement(last,bounds,row,threshold)
    a,b=pre["column"],post["column"]
    probe=integer(params.get("probe_step",1),"Actual signed manual inspection jog",-1000,1000)
    station=config.get("original_end_column")
    delta=b-a if a is not None and b is not None else None
    return {"title":"Slide repeat proof","annotation":outline,"original_before":pre,"original_after":post,
        "statistics":{**stats,"native_before_column":a,"native_after_column":b,"probe_step":probe,
                      "nominal_shift_px":delta,
                      "nominal_shift_mm":rounded(delta*first.metadata.mm_per_pixel,8) if delta is not None else None,
                      "matches_saved_end_before_probe":a==station if a is not None and station is not None else None},
        "legend":"Preserves two original witness reads and their nominal displacement from the manual probe."},arrays


def slide_section(frame,params):
    bounds=box_for(frame,params)
    row,threshold=mark_settings(frame,params,bounds)
    left,_,right,_=bounds
    line=[left,row,right,row]
    _,mark,stats,arrays=actual_measurement(frame,line,row,threshold)
    light,valid=luminance_from_frame(frame)
    profile=[{"x":x,"original_y":row,"recorded":bool(valid[row,x]),
              "luminance":float(light[row,x]) if valid[row,x] else None} for x in range(left,right+1)]
    return {"title":"Native slide section","annotation":[[left,row],[right,row]],"profile":profile,
            "statistics":{**stats,"pointer":mark["column"],"original_sites":len(profile)},
            "legend":"Reports actual detector light of a horizontal engraved witness section."},arrays
