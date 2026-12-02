"""Independent rail finish, chips and repeated stationary workspace review."""
import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame, rgb_lab
from .cover import share, summaries
from .spatial import read_polygon
from .travel_witness import box_for,box_members,original_grid,validated_bounds
from .values import InputError,integer,rounded,value_range


def tightness(params):
    return value_range(params.get("rail_light_floor",.48),"Bright rail evidence limit",0.,1.)


def finish_data(light,valid,region,minimum):
    values=light[region&valid]
    if len(values):
        q10,median,q90=np.percentile(values,[10,50,90])
        spread=rounded(q90-q10,7)
        middle=rounded(median,7)
    else:
        middle=spread=None
    return {"expected_sites":int(region.sum()),"observed_sites":len(values),
            "original_coverage":share(len(values),region.sum()),"native_bright_pixels":int((values>=minimum).sum()),
            "median_reflected_light":middle,"central_eighty_percent_span":spread}


def finish_patch(frame,params,bounds,title,save=False):
    region,outline=box_members(frame.shape,bounds)
    light,valid=luminance_from_frame(frame)
    found=region&valid
    limit=tightness(params)
    report={"title":title,"annotation":outline,"statistics":finish_data(light,valid,region,limit),
            "legend":"Measures reflected light of the stationary rail surface."}
    if save:
        report["guidance"]={"bounds_xyxy":bounds,"grid":list(frame.shape),"orientation":frame.metadata.orientation,
                            "scale_mm":frame.metadata.mm_per_pixel,"rail_light_floor":limit}
    return report,{"main":np.where(found,light,np.nan),"support":found,"selection":found&(light>=limit),
                   "uncertain":region&~valid}


def finish_ledger(frame,params):
    return finish_patch(frame,params,box_for(frame,params),"Rail finish ledger",True)


def finish_repeat(frame,params):
    guide=params.get("rail_finding")
    if isinstance(guide,dict) and guide.get("kind")=="thermal-ledger-v1":
        # The Rail finish repeat selector also reopens a saved thermal seat card
        # and verifies one independent same-grid cycle print.
        from .thermal import thermal_repeat
        return thermal_repeat(frame,params,guide=guide)
    if guide is None:
        return finish_patch(frame,params,box_for(frame,params),"Rail finish repeat")
    if guide.get("grid")!=list(frame.shape) or guide.get("orientation")!=frame.metadata.orientation:
        raise InputError("Use an identical raster for the saved rail finish area.")
    return finish_patch(frame,guide,validated_bounds(frame,guide.get("bounds_xyxy")),"Rail finish repeat")


def finish_strips(frame,params):
    bounds=box_for(frame,params)
    region,outline=box_members(frame.shape,bounds)
    light,valid=luminance_from_frame(frame)
    measured=region&valid
    width=integer(params.get("strip_px",11),"Width of each native surface strip",1,100)
    limit=tightness(params)
    left,top,right,bottom=bounds
    table=[]
    for x in range(left,right+1,width):
        stop=min(right+1,x+width)
        part=np.s_[top:bottom+1,x:stop]
        table.append({"original_start_column":x,"original_end_column":stop-1,
                      **finish_data(light[part],valid[part],region[part],limit)})
    return {"title":"Rail finish strips","annotation":outline,"strips":table,
        "statistics":{"native_strips":len(table),"measured_sites":int(measured.sum())},
        "legend":"Keeps one observed light range per native vertical rail strip."}, {
        "main":np.where(measured,light,np.nan),"support":measured,"selection":measured&(light>=limit)}


def chip_regions(frame,params):
    outline,region=read_polygon(params.get("points"),frame.shape)
    light,valid=luminance_from_frame(frame)
    measured=region&valid
    cutoff=value_range(params.get("chip_limit",.17),"Upper original light of a dark chip",0.,1.)
    hits=measured&(light<=cutoff)
    labels,count=label(hits)
    minimum=integer(params.get("minimum_pixels",6),"Minimum dark chip area",1,16000)
    table=summaries(labels,light,frame.metadata.mm_per_pixel,minimum,120)
    return {"title":"Measured rail chips","annotation":outline.tolist(),"components":table,
        "statistics":{"measured_sites":int(measured.sum()),"dark_original_sites":int(hits.sum()),
                      "measured_groups":count,"listed_groups":len(table)},
        "legend":"Groups reflected dark sites without counting missing evidence."}, {
        "main":np.where(measured,light,np.nan),"support":measured,
        "selection":np.isin(labels,[row["patch"] for row in table]),"uncertain":region&~measured}


def rail_cells(frame,params):
    outline,region=read_polygon(params.get("points"),frame.shape)
    measured=region&frame.valid
    lab=rgb_lab(frame.rgb)
    stride=integer(params.get("cell_px",14),"Native rail cell width",3,120)
    plane=np.full(frame.shape,np.nan)
    table=[]
    for y in range(0,frame.shape[0],stride):
        for x in range(0,frame.shape[1],stride):
            part=np.s_[y:y+stride,x:x+stride]
            keep=measured[part]
            samples=lab[part][keep]
            if not len(samples):
                continue
            mean=samples.mean(axis=0)
            plane[part][keep]=mean[0]
            table.append({"original_x":x,"original_y":y,"observed_sites":len(samples),
                         "mean_lab":[rounded(component,7) for component in mean]})
    return {"title":"Rail surface cells","annotation":outline.tolist(),"cells":table,
        "statistics":{"native_cells":len(table),"measured_sites":int(measured.sum())},
        "legend":"Summaries for fixed local surface cells use only original measured pixels."}, {
        "main":plane,"support":measured,"selection":measured}


def finish_change(first,second,params):
    original_grid(first,second)
    outline,region=read_polygon(params.get("points"),first.shape)
    a,va=luminance_from_frame(first)
    b,vb=luminance_from_frame(second)
    common=region&va&vb
    delta=np.where(common,b-a,np.nan)
    limit=value_range(params.get("minimum_change",.09),"Minimum paired rail light difference",.001,1.)
    brighten=common&(delta>=limit)
    darken=common&(delta<=-limit)
    return {"title":"Paired rail surface change","annotation":outline.tolist(),
        "statistics":{"paired_sites":int(common.sum()),"original_coverage":share(common.sum(),region.sum()),
                      "brightened":int(brighten.sum()),"darkened":int(darken.sum()),
                      "mean_signed_delta":rounded(delta[common].mean(),7) if common.any() else None},
        "legend":"Compares reflected changes at the same original site."}, {
        "main":delta,"support":common,"selection":brighten,"unusual":darken,"uncertain":region&~common}
