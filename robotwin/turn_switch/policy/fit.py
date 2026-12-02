"""Reproducible non-neural fitting. Reserved data require the Stage B protocol."""
from pathlib import Path
import sys
import json
import hashlib
sys.path.insert(0,str(Path(__file__).parent))
from cold_guard import install


def setup_guard(workspace,ids,view,extra_roots=()):
    return install(workspace,extra_roots=extra_roots,
                   data_files=[Path(view)/f'episode{i}.hdf5' for i in ids])


def read_records(workspace,view,config):
    import numpy as np
    from pixel_policy.demonstrations import iter_episodes, _recorded_initial_state, _dataset_spec
    from geometry import normalize_raw,angle,encode
    from features import FeatureState
    spec,path,ids=_dataset_spec(Path(view))
    records=[]
    for ep in iter_episodes(Path(view)):
        a=normalize_raw(ep.actions);n=len(a)
        initial=normalize_raw(_recorded_initial_state(spec,path,ep.index))
        states=np.vstack([initial,a[:-1]])
        arm=0 if np.ptp(a[:,:3],axis=0).sum()>np.ptp(a[:,8:11],axis=0).sum() else 1
        k=arm*8
        dist=np.linalg.norm(a[:,k:k+3]-a[-1,k:k+3],axis=1)
        ori=angle(a[:,k+3:k+7],a[-1,k+3:k+7])
        top=int(np.argmax(a[:,k+2]))
        options=np.where((np.arange(n)>top)&(dist<.045)&(ori<.25))[0]
        contact=int(options[0]) if len(options) else n-24
        contact=int(np.clip((contact//16)*16,48,((n-16)//16)*16))
        bounds=[0,16,contact,n]
        memory=FeatureState(config);entries={};features={}
        for t in range(0,n,16):
            f=memory.update(ep.rgb[t],states[t],t)
            features[t]=f.copy()
            if t in bounds[:-1]:entries[t]=(f.copy(),memory.debug())
        skills=[]
        for s,(start,end) in enumerate(zip(bounds[:-1],bounds[1:])):
            feature,provenance=entries[start]
            skills.append({'skill':s,'start':start,'end':end,'duration':end-start,
                           'entry':feature,'entry_state':states[start].copy(),
                           'entry_provenance':provenance,
                           'encoded':encode(a[start:end],states[start],config['knots']),
                           'encoded_absolute':encode(a[start:end],initial,config['knots']),
                           'actions':a[start:end].copy()})
        reverse=bool(np.min(a[:,k+1])<-.45)
        records.append({'id':ep.index,'arm':arm,'reverse':reverse,'n':n,'skills':skills,'features':features,
                        'final_live':memory.live.copy(),'final_live_valid':memory.live_valid,
                        'initial_state':initial,'initial_rgb':ep.rgb[0].copy(),
                        'decision_rgb':[ep.rgb[t].copy() for t in range(0,n,16)],
                        'decision_states':[states[t].copy() for t in range(0,n,16)]})
    return records


def choose_columns(representation):
    import numpy as np
    # Geometric + photometric (11), normalized RGB (192), silhouette (64), edge (64).
    if representation=='compact':base=list(range(11))+list(range(328,331))
    elif representation=='geometry':base=list(range(11))+list(range(203,267))+list(range(328,331))
    elif representation=='patch':base=list(range(203))+list(range(267,331))
    elif representation=='hybrid':base=list(range(331))
    else:raise ValueError(representation)
    return np.array(base+list(range(331,426)),dtype=int)


def fit_model(records,config):
    import numpy as np
    from geometry import quaternion_medoid,normalize_raw,encode
    columns=choose_columns(config['representation'])
    x=np.array([[r['skills'][s]['entry'] for r in records] for s in range(3)])
    initial=np.array([r['initial_state'] for r in records])
    reference=np.median(initial,axis=0)
    for start in (3,11):reference[start:start+4]=quaternion_medoid(initial[:,start:start+4])
    reference=normalize_raw(reference)
    y=np.array([[encode(r['skills'][s]['actions'],reference,config['knots'])
                 if config.get('anchor')=='absolute' else r['skills'][s]['encoded']
                 for r in records] for s in range(3)])
    durations=np.array([[r['skills'][s]['duration'] for r in records] for s in range(3)])
    mean=x[:,:,columns].mean(1);scale=x[:,:,columns].std(1)
    # Finite near-constant visual bins and invariant robot dimensions are suppressed.
    scale=np.maximum(scale,.03)
    z=(x[:,:,columns]-mean[:,None,:])/scale[:,None,:]
    # Geometry needs to retain influence alongside high-dimensional normalized patches.
    weights=np.ones(len(columns))
    weights[columns<8]=config.get('geometry_weight',3.)
    weights[(columns>=11)&(columns<331)]=config.get('patch_weight',.25)
    weights[(columns>=331)&(columns<395)]=config.get('live_weight',.15)
    weights[columns>=400]=config.get('state_weight',1.)
    weights[(columns>=328)&(columns<331)]=config.get('slope_weight',3.)
    z*=weights
    arms=np.array([r['arm'] for r in records])
    reverse=np.array([r['reverse'] for r in records])
    # Motion modes are discovered from demonstrated approach excursion, not names.
    mode_z=z[0].copy()
    if not config.get('mode_location',False):mode_z[:,columns<2]=0
    design=np.concatenate([np.ones((len(records),1)),mode_z],axis=1)
    bal=np.where(reverse,.5/max(1,reverse.sum()),.5/max(1,(~reverse).sum()))*len(records)
    target=reverse.astype(float)*2-1
    mode_coef=design.T@np.linalg.solve(design@design.T+np.diag(config.get('mode_ridge',1.)/bal),target)
    return {'x':x,'y':y,'durations':durations,'mean':mean,'scale':scale,'z':z,
            'weights':weights,'columns':columns,'arms':arms,'reverse':reverse,'mode_coef':mode_coef,
            'reference_state':reference,
            'episode_ids':np.array([r['id'] for r in records]),
            'entry_indices':np.array([[r['skills'][s]['start'] for r in records] for s in range(3)]),
            'entry_states':np.array([[r['skills'][s]['entry_state'] for r in records] for s in range(3)]),
            'final_live':np.array([r['final_live'] for r in records]),
            'final_live_valid':np.array([r['final_live_valid'] for r in records])}


def predict_model(model,config,skill,entry,arm=None,reverse=None):
    import numpy as np
    q=(entry[model['columns']]-model['mean'][skill])/model['scale'][skill]*model['weights']
    z=model['z'][skill]
    if arm is None:
        # Ridge binary discrimination is compared against nearest correspondence on DEV.
        dz=z-q
        dist=np.mean(dz*dz,axis=1)
        order=np.argsort(dist)[:min(config.get('arm_neighbors',3),len(dist))]
        wa=np.exp(-(dist[order]-dist[order].min())/max(config.get('bandwidth',1.),1e-5))
        arm=int(np.sum(wa*model['arms'][order])>=.5*np.sum(wa))
        slope=entry[328]
        if config.get('slope_arm',False) and entry[330]>.5 and abs(slope)>.07:
            arm=int(slope<0)
    if reverse is None:
        mode_q=q.copy()
        if not config.get('mode_location',False):mode_q[model['columns']<2]=0
        if config.get('mode_classifier')=='nearest':
            reverse=bool(model['reverse'][np.argmin(np.mean((z-q)**2,axis=1))])
        else:
            reverse=bool(np.r_[1.,mode_q]@model['mode_coef']>config.get('mode_threshold',0.)) if config.get('separate_modes',False) else None
    select=np.where((model['arms']==arm)&(model['reverse']==reverse))[0] if reverse is not None else np.where(model['arms']==arm)[0]
    if len(select)==0:select=np.where(model['arms']==arm)[0]
    zs=z[select];targets=model['y'][skill,select]
    dist=np.mean((zs-q)**2,axis=1)
    if config['controller']=='retrieval':
        choose=np.argsort(dist)[:config['neighbors']]
        w=np.exp(-(dist[choose]-dist[choose].min())/config['bandwidth']);w/=w.sum()
        weights=np.zeros(len(select));weights[choose]=w
        condition=1.
    else:
        # Local affine ridge has an explicit regularized Gram system; no uncontrolled inversion.
        w=np.exp(-np.minimum(dist-dist.min(),50)/config['bandwidth'])
        if config['controller']=='global_ridge':w=np.ones(len(dist))
        w=np.maximum(w,1e-8)
        design=np.concatenate([np.ones((len(zs),1)),zs-q],axis=1)
        # Dual prediction weights solve X W X^T + alpha I for a query at the local origin.
        gram=design@design.T+np.diag(config['ridge']/w)
        condition=float(np.linalg.cond(gram))
        weights=np.linalg.solve(gram,design[:,0])
        weights/=max(weights.sum(),1e-12)
    path=np.tensordot(weights,targets,axes=1)
    # Keep the passive arm at its actual measured state throughout the skill.
    if config.get('anchor')!='absolute':
        passive=(1-arm)*7
        path[:,passive:passive+6]=0
        path[:,passive+6]=entry[-2+(1-arm)]
    duration=float(weights@model['durations'][skill,select])
    if skill==0:duration=16
    elif skill==1:duration=int(np.clip(np.round(duration/16)*16,32,96))
    else:duration=int(np.clip(np.round(duration),16,64))
    return path,int(duration),arm,{'nearest_distance':float(dist.min()),
        'reverse_mode':reverse,'regularized_gram_condition':condition,
        'weight_l1':float(abs(weights).sum()),'support_episode_ids':model['episode_ids'][select[np.argsort(abs(weights))[-4:]]].tolist()}


def generate_plan(model,config,encoded,state,duration,arm):
    import numpy as np
    from geometry import decode,multiply,inverse,rotation_vector,from_rotation_vector
    if config.get('anchor')!='absolute':return decode(encoded,state,duration)
    plan=decode(encoded,model['reference_state'],duration).astype(float)
    decay=(1-np.linspace(0,1,duration))**2
    k=arm*8
    delta=state[k:k+3]-plan[0,k:k+3]
    plan[:,k:k+3]+=decay[:,None]*delta
    rel=rotation_vector(multiply(state[k+3:k+7],inverse(plan[0,k+3:k+7])))
    plan[:,k+3:k+7]=multiply(from_rotation_vector(decay[:,None]*rel),plan[:,k+3:k+7])
    passive=(1-arm)*8;plan[:,passive:passive+8]=state[passive:passive+8]
    return plan.astype(np.float32)


def evaluate_model(model,records,config):
    import numpy as np
    from geometry import decode,angle,encode
    errors=[];critical=[];endpoints=[];conditions=[];arm_correct=[];mode_correct=[];dur=[];per=[]
    for r in records:
        inferred=None;reverse=None;er=[]
        for s in range(3):
            k=r['skills'][s]
            enc,n,inferred,info=predict_model(model,config,s,k['entry'],inferred,reverse)
            if s==0:reverse=info['reverse_mode']
            pred=generate_plan(model,config,enc,k['entry_state'],k['duration'],inferred)
            truth=k['actions'];pos=np.linalg.norm(pred[:,[0,1,2,8,9,10]]-truth[:,[0,1,2,8,9,10]],axis=1)
            orient=np.maximum(angle(pred[:,3:7],truth[:,3:7]),angle(pred[:,11:15],truth[:,11:15]))
            grip=abs(pred[:,[7,15]]-truth[:,[7,15]]).max(axis=1)
            errors.extend(np.stack([pos,orient,grip],axis=1).tolist());dur.append(abs(n-k['duration']))
            if s==2:critical.extend(np.stack([pos,orient,grip],axis=1).tolist())
            endpoints.append(float(pos[-1]));conditions.append(info['regularized_gram_condition'])
            er.append({'skill':s,'position_rmse_m':float(np.sqrt(np.mean(pos**2))),
                       'orientation_mean_rad':float(orient.mean()),'duration_error':abs(n-k['duration']),
                       'endpoint_position_error_m':float(pos[-1]),
                       'conditioning':info})
        arm_correct.append(inferred==r['arm']);mode_correct.append(reverse==r['reverse']);per.append({'id':r['id'],'true_arm':r['arm'],'predicted_arm':inferred,'true_reverse':r['reverse'],'predicted_reverse':reverse,'skills':er})
    errors=np.array(errors)
    critical=np.array(critical)
    metrics={'position_rmse_m':float(np.sqrt(np.mean(errors[:,0]**2))),
             'position_p95_m':float(np.quantile(errors[:,0],.95)),
             'orientation_mean_rad':float(errors[:,1].mean()),
             'orientation_p95_rad':float(np.quantile(errors[:,1],.95)),
             'gripper_mae':float(errors[:,2].mean()),'arm_accuracy':float(np.mean(arm_correct)),
             'reverse_mode_accuracy':float(np.mean(mode_correct)),
             'duration_mae_steps':float(np.mean(dur)),
             'contact_position_rmse_m':float(np.sqrt(np.mean(critical[:,0]**2))),
             'endpoint_position_mean_m':float(np.mean(endpoints)),
             'regularized_gram_condition_max':float(np.max(conditions)),
             'scope':'aligned trajectory shape at teacher-forced measured entries and measured segment durations; not causal playback or physical success'}
    return metrics,per


def save_model(directory,model,config,records,report):
    import numpy as np
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(directory/'parameters.npz',**model)
    (directory/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    provenance={'actual_fit_episode_ids':[r['id'] for r in records],
                'actual_fit_episode_count':len(records),'label_semantics':'next_measured_pose',
                'causal_entries':[{'episode_id':r['id'],'skill':k['skill'],'entry_frame':k['start'],
                                  'feature_update_frames':list(range(0,k['start']+1,16)),
                                  'entry_feature_sha256':hashlib.sha256(k['entry'].tobytes()).hexdigest(),
                                  'actually_used_in_model':True,'feature_state':k['entry_provenance']}
                                 for r in records for k in r['skills']]}
    (directory/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    (directory/'fit_report.json').write_text(json.dumps(report,indent=2)+'\n')
    structure={'inference_scope':'demonstration-only hypotheses; no certified mechanism/contact labels',
               'nominal_goal':'change the visible inset/control region while keeping the support body approximately fixed',
               'graph':[[0,1],[1,2]],'roles':'one active arm, selected from target appearance/orientation; passive arm preserves measured pose',
               'skills':[],
               'observed_motion_modes':{'direct':sum(not r['reverse'] for r in records),'large_excursion':sum(r['reverse'] for r in records)},
               'unsupported_behaviors':['withdrawal','object regrasp','physical recovery after missed actuation'],
               'effect_verification':'task-region appearance consistency can remain unknown under occlusion; wrist attainment is separate'}
    for s,name in enumerate(('prepare_tool','approach_target','contact_and_settle')):
        durations=[r['skills'][s]['duration'] for r in records]
        structure['skills'].append({'id':s,'name':name,'duration_min':min(durations),
           'duration_max':max(durations),'duration_median':float(np.median(durations)),
           'entry_gripper_median':float(np.median([r['skills'][s]['entry_state'][r['arm']*8+7] for r in records])),
           'entry_current_feature_state':'own causal update at entry frame, using only observations through entry',
           'precondition':['target correspondence supported','tool gripper closed' if s>0 else 'measured bootstrap pose'],
           'expected_effect':('active gripper closure' if s==0 else 'target-relative wrist approach' if s==1 else 'inset appearance change consistent with demonstrated final patches'),
           'attainment_is_not_task_effect':True})
    (directory/'learned_task.json').write_text(json.dumps(structure,indent=2)+'\n')
    data_provenance=directory/'data_provenance.json'
    if data_provenance.is_file():
        data=json.loads(data_provenance.read_text())
        data['actual_runtime_fit_ids']=sorted(r['id'] for r in records)
        data['actual_runtime_fit_episode_count']=len(records)
        data['final_fitting_payload_ids']=sorted(r['id'] for r in records)
        reserved=set(data.get('original_split_declaration',{}).get('RES',[]))
        data['reserved_payload_decoded']=bool(reserved.intersection(data['actual_runtime_fit_ids']))
        data_provenance.write_text(json.dumps(data,indent=2)+'\n')
    artifact_names=[p.name for p in directory.iterdir() if p.suffix in ('.json','.npz','.npy') and p.name!='manifest.json']
    artifacts={name:hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in sorted(artifact_names)}
    manifest={'schema_version':1,'platform':'robotwin','task':'turn_switch','version':'1.0',
              'entrypoint':'policy.py:load_policy','observation_mode':'current_rgb','initial_state':True,
              'robot_state_mode':'current','action_schema':'bimanual_absolute_ee_wxyz_v1','artifacts':artifacts}
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


def final_fit(workspace,view,ids,config,directory):
    records=read_records(workspace,view,config)
    actual=sorted(r['id'] for r in records)
    if actual!=sorted(ids):raise ValueError('Actual generic-reader final fit IDs differ')
    model=fit_model(records,config)
    metrics,_=evaluate_model(model,records,config)
    from self_checks import runtime_checks,hold_and_continuity_checks
    runtime=runtime_checks(records,model,config)
    holds=hold_and_continuity_checks(records[0],model,config)
    save_model(directory,model,config,records,{'fit_metrics':metrics,'selection':'identical locked configuration',
                                             'actual_fit_episode_ids':actual,'actual_runtime_checks':runtime,
                                             'failure_hold_and_nominal_continuity':holds})
    return {'actual_fit_episode_ids':actual,'actual_fit_episode_count':len(actual),'directory':str(directory),
            'actual_runtime_checks':runtime,'failure_hold_and_nominal_continuity':holds}


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Fixed-method refit on FIT or FITDEV only')
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--view',choices=['FIT','FITDEV'],default='FIT')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=Path(__file__).parent/'config.json')
    args=parser.parse_args()
    split=json.loads((args.workspace/'SPLIT_DECLARATION.json').read_text())
    ids=split['FIT'] if args.view=='FIT' else split['FIT']+split['DEV']
    config=json.loads(args.config.read_text())
    setup_guard(args.workspace,ids,args.workspace/'data_views'/args.view)
    print(json.dumps(final_fit(args.workspace,args.workspace/'data_views'/args.view,ids,config,args.output),indent=2))
