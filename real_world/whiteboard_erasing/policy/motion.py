"""Observed board-contact phases and source-preserving planar skill parameters."""
import cv2
import numpy as np
from acquisition import acquisition_displacement
from scipy.signal import find_peaks


def runs(mask):
    edges=np.diff(np.r_[False,np.asarray(mask,dtype=bool),False].astype(int))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))


def contact_split(values):
    values=np.asarray(values,dtype=float)
    low,high=float(np.min(values)),float(np.max(values))
    for _ in range(20):
        midpoint=(low+high)/2
        first=values[values<=midpoint];second=values[values>midpoint]
        if not len(first) or not len(second):break
        updated=(float(first.mean()),float(second.mean()))
        if np.allclose(updated,[low,high]):break
        low,high=updated
    return (low+high)/2,{'low_mode_m':low,'high_mode_m':high}


def measured_grip_modes(actions,states,record):
    for stage in record['stages']:
        arm=stage['arm'];column=8*arm+7
        contact_rows=np.concatenate([np.arange(contact['start'],contact['stop']) for contact in stage['contacts']])
        held=states[contact_rows,column]
        open_rows=np.arange(stage['closed_stop'],len(actions))
        open_rows=open_rows[actions[open_rows,column]>=record['grip_threshold'][arm]]
        opened=float(np.median(states[open_rows,column])) if len(open_rows) else None
        maximum=float(np.max(held))
        stage['measured_grip_modes']={'held_contact_min':float(np.min(held)),'held_contact_max':maximum,
            'opened_median':opened,'opening_source_rows':open_rows.tolist(),
            'source_contact_rows':contact_rows.tolist(),'mode_separated':opened is not None and opened>maximum}
        stage['measured_grip_threshold']=(maximum+opened)/2 if opened is not None and opened>maximum else None


def measured_grip_summary(records):
    thresholds=[]
    for arm in (0,1):
        modes=[stage['measured_grip_modes'] for record in records for stage in record['stages']
               if stage['arm']==arm and stage['measured_grip_modes']['mode_separated']]
        closed=max(mode['held_contact_max'] for mode in modes)
        opened=min(mode['opened_median'] for mode in modes)
        thresholds.append((closed+opened)/2)
    for record in records:
        for stage in record['stages']:
            if stage['measured_grip_threshold'] is None:stage['measured_grip_threshold']=thresholds[stage['arm']]
    return thresholds


def fit_relative_release(records):
    """Separate source-held variation from opening growth, independent of grip offset."""
    result=[]
    for arm in (0,1):
        modes=[stage['measured_grip_modes'] for record in records for stage in record['stages']
               if stage['arm']==arm and stage['measured_grip_modes']['mode_separated']]
        noise=max(mode['held_contact_max']-mode['held_contact_min'] for mode in modes)
        opening=min(mode['opened_median']-mode['held_contact_min'] for mode in modes)
        result.append({'arm':arm,'source_stages':len(modes),'held_variation_bound':float(noise),
            'minimum_opening_growth':float(opening),'separated':bool(noise<opening),
            'opening_growth_threshold':float((noise+opening)/2),
            'scope':'Source-only midpoint between maximal held variation and minimal observed opening growth. Runtime reference is the invocation own visually supported measured held minimum.'})
    return result


def align_release_boundaries(actions,record,prefix):
    """Include demonstrated opening targets that can attain the measured-open gate."""
    for index,stage in enumerate(record['stages'][:-1]):
        following=record['stages'][index+1]
        rows=np.arange(stage['closed_stop'],following['closed_start'])
        supported=rows[actions[rows,8*stage['arm']+7]>=stage['measured_grip_threshold']]
        if not len(supported):
            raise ValueError('No source opening target supports the sequential measured-open boundary')
        attained=int(supported[0])
        end=max(stage['end'],int(np.ceil((attained+1)/prefix)*prefix))
        end=min(end,following['closed_start'])
        stage['end']=end;following['entry']=end
        stage['release_completion_source_row']=attained
        stage['release_endpoint_target_grip']=float(actions[end-1,8*stage['arm']+7])
        stage['release_boundary_rule']='The preceding stage includes the original source opening commands through a target that supports its measured-opening predicate.'
        previous_segments=[item for item in record['segments'] if item['stage']==index]
        next_segments=[item for item in record['segments'] if item['stage']==index+1]
        previous_segments[-1]['stop']=end;next_segments[0]['start']=end


def discover_phases(actions,record,pixels,config):
    actions=np.asarray(actions);length=len(actions)
    polygon=np.asarray(config['board_polygon'],np.float32)
    marks=np.asarray(record['marks'],dtype=float)
    grasps=[]
    for arm in (0,1):
        if not record['moving_arms'][arm]:continue
        closed=actions[:,8*arm+7]<record['grip_threshold'][arm]
        for start,stop in runs(closed):
            if stop-start<8:continue
            inside=np.array([cv2.pointPolygonTest(polygon,tuple(map(float,point)),False)>=0 for point in pixels[:,arm]])
            available=np.flatnonzero(closed&inside&(np.arange(length)>=start)&(np.arange(length)<stop))
            if not len(available):continue
            threshold,modes=contact_split(actions[available,8*arm+2])
            mask=closed&inside&(actions[:,8*arm+2]<=threshold)
            mask[:start]=False;mask[stop:]=False
            heights=actions[start:stop,8*arm+2]
            prominence=(modes['high_mode_m']-modes['low_mode_m'])/4
            peaks,_=find_peaks(heights,prominence=prominence)
            peaks=[int(value) for value in peaks if heights[value]>heights[0]]
            if peaks:
                acquisition_apex=int(np.ceil((start+peaks[0])/4)*4)
                entry_evidence='post_grasp_lift'
            else:
                displacement=np.linalg.norm(pixels[start:stop,arm]-pixels[start,arm],axis=1)
                moving=np.flatnonzero(displacement>=config['source_ink_radius_px'])
                if not len(moving):continue
                acquisition_apex=int(np.ceil((start+moving[0])/4)*4)
                entry_evidence='post_close_planar_motion'
            mask[:acquisition_apex]=False
            contacts=[];placements=[]
            for lo,hi in runs(mask):
                lo=int(np.ceil(lo/4)*4);hi=int(np.floor(hi/4)*4)
                if hi-lo<4:continue
                distances=np.linalg.norm(pixels[lo:hi,arm,None]-marks[None],axis=2)
                minima=distances.min(axis=0)
                ink_radii=np.asarray(record.get('ink_radii_px',[config['source_ink_radius_px']]*len(marks)))
                eligible=np.flatnonzero(minima<=config['source_tool_radius_px']+ink_radii)
                targets=[int(eligible[np.argmin(minima[eligible])])] if len(eligible) else []
                tangent_span=float(np.linalg.norm(np.ptp(pixels[lo:hi,arm],axis=0)))
                if hi>=stop-4 and targets and tangent_span<ink_radii[targets[0]]:
                    targets=[]
                item={'start':lo,'stop':hi,'arm':arm,'target_indices':targets,
                      'min_source_ink_distance_px':float(minima.min()),'tangential_pixel_span':tangent_span,'contact_z_threshold':float(threshold),
                      'source_z_min':actions[lo:hi,8*arm+2].min().item(),
                      'source_z_max':actions[lo:hi,8*arm+2].max().item()}
                if targets:contacts.append(item)
                else:placements.append(item)
            if contacts:
                grasps.append({'arm':arm,'closed_start':int(np.ceil(start/4)*4),
                               'closed_stop':int(np.ceil(stop/4)*4),'contacts':contacts,
                               'placements':placements,'contact_height_modes':modes,'acquisition_apex':acquisition_apex,'grasp_entry_evidence':entry_evidence})
    all_contacts=[contact for grasp in grasps for contact in grasp['contacts']]
    covered={target for contact in all_contacts for target in contact['target_indices']}
    for target in set(range(len(marks)))-covered:
        best=min(all_contacts,key=lambda contact:float(np.min(np.linalg.norm(
            pixels[contact['start']:contact['stop'],contact['arm']]-marks[target],axis=1))))
        best['target_indices'].append(int(target))
    grasps.sort(key=lambda grasp:grasp['closed_start'])
    stages=[];segments=[]
    for stage_index,grasp in enumerate(grasps):
        entry=0 if stage_index==0 else min(grasps[stage_index-1]['closed_stop']+4,grasp['closed_start'])
        end=length if stage_index==len(grasps)-1 else min(grasp['closed_stop']+4,grasps[stage_index+1]['closed_start'])
        contacts=grasp['contacts']
        placements=[item for item in grasp['placements'] if item['start']>=contacts[-1]['stop']]
        placement_start=placements[0]['start'] if placements else grasp['closed_stop']
        stage=dict(grasp,entry=entry,end=end,index=stage_index,placement_start=placement_start)
        stages.append(stage)
        first_contact=contacts[0]['start']
        acquire_stop=grasp['acquisition_apex']
        assert first_contact>=acquire_stop
        stage['acquire_stop']=acquire_stop
        cursor=entry
        for contact_index,contact in enumerate(contacts):
            if contact_index==0 and acquire_stop>cursor:
                segments.append({'start':cursor,'stop':acquire_stop,'kind':'acquire',
                                 'arm':grasp['arm'],'stage':stage_index,'retry_eligible':False})
                cursor=acquire_stop
            if contact['start']>cursor:
                segments.append({'start':cursor,'stop':contact['start'],'kind':'transport',
                                 'arm':grasp['arm'],'stage':stage_index,'retry_eligible':False})
            segments.append(dict(contact,kind='wipe',stage=stage_index,retry_eligible=False))
            cursor=contact['stop']
        if cursor<end:
            segments.append({'start':cursor,'stop':end,'kind':'place_release','arm':grasp['arm'],
                             'stage':stage_index,'retry_eligible':False})
    if not stages:raise ValueError('No source-supported board interaction was found')
    return stages,segments


def smooth_transition(offsets,start,stop,first,last):
    if stop<=start:return
    phase=np.linspace(0,1,stop-start,endpoint=False)
    phase=phase*phase*(3-2*phase)
    offsets[start:stop]=np.asarray(first)[None]*(1-phase[:,None])+np.asarray(last)[None]*phase[:,None]


def parameterize(actions,record,targets,tool_xy,calibration,config,stage_index=None,acquisition_start=None):
    """Change in-plane position while retaining every source Z/SO3/grip/time row."""
    from scipy.optimize import linear_sum_assignment
    actions=np.asarray(actions,dtype=float)
    result=actions.copy();source=np.asarray(record['marks']);target=np.asarray(targets)
    deltas=np.zeros_like(source)
    if len(source) and len(target):
        cost=np.linalg.norm(source[:,None]-target[None],axis=2)
        rows,columns=linear_sum_assignment(cost)
        deltas[rows]=target[columns]-source[rows]
    offsets=np.zeros((len(actions),2,2))
    for stage in record['stages']:
        if stage_index is not None and stage['index']!=stage_index:continue
        arm=stage['arm'];entry=stage['entry'];close=stage['closed_start']
        contact_offsets=[deltas[contact['target_indices']].mean(axis=0) for contact in stage['contacts']]
        # Source grasp offset and orientation are retained while translating the
        # approach, closure and lift with the current free body's displacement.
        current_body_xy=tool_xy if stage_index is not None or stage['index']==0 else None
        metric=acquisition_displacement(config,arm,current_body_xy,stage['source_tool_xy'])
        acquisition_pixel=np.asarray(calibration[arm]['pixel_from_xy'])@metric
        approach_start=entry if acquisition_start is None else max(entry,int(acquisition_start))
        smooth_transition(offsets[:,arm],approach_start,close,[0,0],acquisition_pixel)
        offsets[close:stage['acquire_stop'],arm]=acquisition_pixel
        smooth_transition(offsets[:,arm],stage['acquire_stop'],stage['contacts'][0]['start'],acquisition_pixel,contact_offsets[0])
        for index,(contact,displacement) in enumerate(zip(stage['contacts'],contact_offsets)):
            offsets[contact['start']:contact['stop'],arm]=displacement
            if index+1<len(stage['contacts']):
                smooth_transition(offsets[:,arm],contact['stop'],stage['contacts'][index+1]['start'],displacement,contact_offsets[index+1])
        last=stage['contacts'][-1]
        smooth_transition(offsets[:,arm],last['stop'],stage['placement_start'],contact_offsets[-1],[0,0])
        jacobian=np.asarray(calibration[arm]['pixel_from_xy'])
        result[:,8*arm:8*arm+2]+=offsets[:,arm]@np.linalg.pinv(jacobian).T
    return result,offsets


def actual_pixel_path(source_actions,issued_actions,source_pixels,calibration):
    """Forward-project the exact generated XYZ difference, including every transition."""
    pixels=np.asarray(source_pixels,dtype=float).copy()
    for arm in (0,1):
        delta=np.asarray(issued_actions)[:,8*arm:8*arm+3]-np.asarray(source_actions)[:,8*arm:8*arm+3]
        pixels[:,arm]+=delta@np.asarray(calibration[arm]['pixel_from_xyz']).T
    return pixels
