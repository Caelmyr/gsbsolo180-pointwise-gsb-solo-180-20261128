"""Capture actual hand-slide witness marks and model the screw lash behind the signed jogs."""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import rectangle
from .values import InputError, integer, mapping, member, rounded, sequence, value_range


PURPOSES = ("align", "forward")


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


def advance_state(column,lash,jog,backlash):
    """One actual signed jog: take up the screw lash first, then move the slide column."""
    if jog>=0:
        takeup=min(jog,backlash-lash)
        return column+jog-takeup,lash+takeup
    takeup=min(-jog,lash)
    return column+jog+takeup,lash-takeup


def purpose_met(state,purpose,start_column,backlash):
    if purpose=="align":
        return state["column"]==start_column
    return state["lash"]==backlash


def lash_walk(start_column,jogs,measured,backlash):
    """Keep the (column, lash) pairs that agree with each actually read original column."""
    states=[(start_column,lash) for lash in range(backlash+1)]
    walk=[]
    for step,(jog,column) in enumerate(zip(jogs,measured,strict=True),start=1):
        reached={advance_state(column0,lash,jog,backlash) for column0,lash in states}
        if column is not None:
            reached={pair for pair in reached if pair[0]==column}
        states=sorted(reached)
        walk.append({"step":step,"signed_jog":jog,"measured_column":column,"compatible_states":len(states)})
    return [{"column":column0,"lash":lash} for column0,lash in states],walk


def trip_evaluation(states,requested,start_column,backlash):
    support={purpose:sum(1 for state in states if purpose_met(state,purpose,start_column,backlash))
             for purpose in PURPOSES}
    chosen=requested
    if not support[requested]:
        fallback=next(purpose for purpose in PURPOSES if purpose!=requested)
        if support[fallback]:
            chosen=fallback
    fulfilling=support[chosen]
    if not states:
        status="no compatible states"
    elif not fulfilling:
        status="purpose unsupported"
    elif fulfilling<len(states):
        status="pending"
    else:
        status="ready"
    return {"purpose":chosen,"status":status,"fulfilling":fulfilling}


TRIP_BLOCKS={
    "no actual jogs":"Enter the two actual signed hand-wheel jogs so the screw lash can be modelled.",
    "no start column":"The first photograph has no measured pointer column, so no lash state can be anchored.",
    "no compatible states":"No initial lash position between 0 and the saved backlash reproduces the measured pointer columns.",
    "purpose unsupported":"No compatible final state fulfils the alignment or the forward-abutment purpose.",
    "pending":"Only some compatible final states fulfil the saved trip purpose; the finding stays pending.",
}


def trip_status(jogs,start_column,evaluation):
    if jogs is None:
        status="no actual jogs"
    elif start_column is None:
        status="no start column"
    else:
        status=evaluation["status"]
    return status,TRIP_BLOCKS.get(status)


def travel_ledger(frames,params):
    ordered=clock_order(frames)
    first,last=ordered[0],ordered[-1]
    bounds=box_for(first,params)
    row,threshold=mark_settings(first,params,bounds)
    jogs=ledged_steps(params,len(ordered)-1)
    backlash=integer(params.get("backlash",0),"Total screw backlash",0,1000)
    requested=member(params.get("purpose","align"),PURPOSES,"Trip purpose")
    snapshots=[]
    for index,frame in enumerate(ordered):
        mark=native_mark(frame,bounds,row,threshold)
        snapshots.append({"shot":frame.metadata.name,"time":frame.metadata.captured_at,
                          "jog_since_prior":jogs[index-1] if jogs is not None and index else None,**mark})
    source=snapshots[0]["column"]
    finish=snapshots[-1]["column"]
    states,walk=[],[]
    if jogs is not None and source is not None:
        states,walk=lash_walk(source,jogs,[shot["column"] for shot in snapshots[1:]],backlash)
    evaluation=trip_evaluation(states,requested,source,backlash)
    status,block=trip_status(jogs,source,evaluation)
    purpose=evaluation["purpose"]
    outline,_,report,arrays=actual_measurement(last,bounds,row,threshold)
    result={"title":"Travel witness ledger","annotation":outline,"native_snapshots":snapshots,
        "statistics":{**report,"original_start_column":source,"original_end_column":finish,
                      "measured_pointer_count":sum(shot["column"] is not None for shot in snapshots),
                      "nominal_displacement_px":finish-source if finish is not None and source is not None else None,
                      "backlash_steps":backlash,"purpose_requested":requested,"purpose_saved":purpose,
                      "purpose_status":status,"compatible_final_states":len(states),
                      "purpose_fulfilling_states":evaluation["fulfilling"]},
        "guidance":{"bounds_xyxy":bounds,"grid":list(first.shape),"orientation":first.metadata.orientation,
                    "scale_mm":first.metadata.mm_per_pixel,"row":row,"witness_floor":threshold,
                    "original_start_column":source,"original_end_column":finish,
                    "native_snapshots":snapshots,"jogs":jogs,"backlash":backlash,
                    "purpose":purpose,"purpose_status":status,"lash_states":states},
        "legend":"Reads the actual pointer in three chronological photographs, records the operator's signed jogs "
                 "and keeps every screw-lash state that agrees with the measured columns. "
                 "It only inspects photographs and never commands the device."}
    if walk:
        result["lash_walk"]=walk
    if states:
        result["lash_states"]=[{**state,"fulfils_purpose":purpose_met(state,purpose,source,backlash)} for state in states]
    if block:
        result["decision"]={"usable":False,"reason":block}
    return result,arrays


def saved_lash_states(guide,width):
    backlash=integer(guide.get("backlash"),"Saved screw backlash",0,1000)
    purpose=member(guide.get("purpose"),PURPOSES,"Saved trip purpose")
    start=integer(guide.get("original_start_column"),"Saved first witness column",0,width-1)
    raw=sequence(guide.get("lash_states"),"Saved lash states",1,1001)
    states=[]
    for item in raw:
        node=mapping(item,"Saved lash state")
        state={"column":integer(node.get("column"),"Saved state column",0,width-1),
               "lash":integer(node.get("lash"),"Saved state lash",0,backlash)}
        if state not in states:
            states.append(state)
    return states,backlash,purpose,start


def probe_proof(guide,before,after,probe,width):
    """Sieve the saved lash states with the measured before/after probe columns."""
    if guide is None:
        return {"proof_status":"no saved travel"},None,\
            "Select the saved travel witness ledger so this probe can be checked against its lash states."
    if not guide.get("lash_states"):
        return {"proof_status":"no saved states"},None,\
            "The saved travel ledger holds no compatible lash states; save the trip again with its screw backlash."
    states,backlash,purpose,start=saved_lash_states(guide,width)
    stats={"proof_status":None,"saved_purpose":purpose,"backlash_steps":backlash}
    if before is None or after is None:
        if before is None and after is None:
            missing="The before-probe and after-probe pointer columns are unmeasured"
        else:
            missing=f"The {'before' if before is None else 'after'}-probe pointer column is unmeasured"
        return {**stats,"proof_status":"pending"},None,\
            missing+"; the proof stays pending until both probe columns are read."
    matched=[state for state in states if state["column"]==before]
    table=[]
    for state in matched:
        column,lash=advance_state(state["column"],state["lash"],probe,backlash)
        table.append({"column":state["column"],"lash":state["lash"],
                      "predicted_column":column,"predicted_lash":lash,
                      "matches_measured_after":column==after,
                      "fulfils_purpose":purpose_met(state,purpose,start,backlash)})
    survivors=[row for row in table if row["matches_measured_after"]]
    stats.update({"pre_matched_states":len(matched),"confirmed_states":len(survivors)})
    if not survivors:
        return {**stats,"proof_status":"conflict"},table,\
            "No saved lash state matches the before-probe column and reproduces the after-probe column."
    fulfilling=sum(1 for row in survivors if row["fulfils_purpose"])
    stats["purpose_fulfilling_states"]=fulfilling
    if fulfilling==len(survivors):
        return {**stats,"proof_status":"fulfilled"},table,None
    if not fulfilling:
        return {**stats,"proof_status":"purpose not met"},table,\
            "The probe agrees with the saved states, but none of the remaining pre-probe states fulfils the saved purpose."
    return {**stats,"proof_status":"pending"},table,\
        "Only some of the remaining pre-probe states fulfil the saved purpose; the proof stays pending."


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
    proof,table,block=probe_proof(guide,a,b,probe,first.shape[1])
    result={"title":"Slide repeat proof","annotation":outline,"original_before":pre,"original_after":post,
        "statistics":{**stats,"native_before_column":a,"native_after_column":b,"probe_step":probe,
                      "nominal_shift_px":delta,
                      "nominal_shift_mm":rounded(delta*first.metadata.mm_per_pixel,8) if delta is not None else None,
                      "matches_saved_end_before_probe":a==station if a is not None and station is not None else None,
                      **proof},
        "legend":"Preserves two original witness reads and their nominal displacement from the manual probe, then sieves "
                 "the saved lash states with them. Purpose fulfilment is judged on the pre-probe state; a coincidental "
                 "post-probe position does not count. It only inspects photographs and never commands the device."}
    if table:
        result["proof_states"]=table
    if block:
        result["decision"]={"usable":False,"reason":block}
    return result,arrays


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
