"""Predeclared numerical and causal checks shared by rehearsals and final fitting."""
import hashlib
import numpy as np
from features import FeatureState
from geometry import angle,normalize_raw
from pixel_policy.contract import Observation,validate_actions


def runtime_checks(records,model,config):
    from policy import Policy
    from fit import predict_model,generate_plan
    ids=model['episode_ids'].tolist();entry_count=0;runtime_entries=0
    maximum_roundtrip=0.;maximum_step=0.;maximum_angle=0.;errors=[];statuses={}
    max_condition=0.;max_l1=0.
    for r in records:
        memory=FeatureState(config);p=Policy(model,config);flipped=Policy(model,config)
        byframe={k['start']:k for k in r['skills']}
        truth=np.concatenate([k['actions'] for k in r['skills']])
        for i,(rgb,state) in enumerate(zip(r['decision_rgb'],r['decision_states'])):
            t=i*16;f=memory.update(rgb,state,t)
            maximum_roundtrip=max(maximum_roundtrip,float(abs(f-r['features'][t]).max()))
            if t in byframe:
                k=byframe[t];entry_count+=1
                row=ids.index(r['id'])
                assert np.allclose(f,model['x'][k['skill'],row],atol=1e-12,rtol=0)
                assert int(model['entry_indices'][k['skill'],row])==t
                enc,n,arm,info=predict_model(model,config,k['skill'],f,r['arm'],r['reverse'])
                path=generate_plan(model,config,enc,state,n,arm);validate_actions(path,n)
                maximum_step=max(maximum_step,float(np.linalg.norm(np.diff(path[:,[0,1,2,8,9,10]],axis=0),axis=1).max(initial=0)))
                maximum_angle=max(maximum_angle,float(angle(path[1:,3:7],path[:-1,3:7]).max(initial=0)),
                                  float(angle(path[1:,11:15],path[:-1,11:15]).max(initial=0)))
                max_condition=max(max_condition,info['regularized_gram_condition']);max_l1=max(max_l1,info['weight_l1'])
            predicted=validate_actions(p.predict(Observation(rgb,robot_state=state),16),16)
            negative=state.copy();negative[3:7]*=-1;negative[11:15]*=-1
            equivalent=validate_actions(flipped.predict(Observation(rgb,robot_state=negative),16),16)
            assert np.allclose(predicted[:,[0,1,2,7,8,9,10,15]],equivalent[:,[0,1,2,7,8,9,10,15]],atol=2e-6,rtol=0)
            assert angle(predicted[:,3:7],equivalent[:,3:7]).max()<2e-6
            assert angle(predicted[:,11:15],equivalent[:,11:15]).max()<2e-6
            if p.entries and p.entries[-1]['issued_before_entry']==t:
                assert p.entries[-1]['feature_sha256']==hashlib.sha256(p.last_entry.tobytes()).hexdigest()
                assert np.allclose(p.last_entry,f,atol=1e-12,rtol=0);runtime_entries+=1
            count=min(16,len(truth)-t);target=truth[t:t+count]
            pos=np.linalg.norm(predicted[:count,[0,1,2,8,9,10]]-target[:,[0,1,2,8,9,10]],axis=1)
            ori=np.maximum(angle(predicted[:count,3:7],target[:,3:7]),angle(predicted[:count,11:15],target[:,11:15]))
            errors.extend(np.stack([pos,ori],axis=1).tolist())
            for a,b in zip(predicted[:count],equivalent[:count]):p.on_action_issued(a);flipped.on_action_issued(b)
        key=f'{p.skill}:{p.status}';statuses[key]=statuses.get(key,0)+1
    assert entry_count==3*len(records)
    reference=model['reference_state']
    assert np.allclose([np.linalg.norm(reference[3:7]),np.linalg.norm(reference[11:15])],1,atol=1e-12)
    # These fixed orientation probes run on the fitting split and again, identically, after final fitting.
    from geometry import encode,decode,from_rotation_vector,quaternion_medoid
    first=records[0];near_pi_cases=0
    for skill in range(3):
        state=first['skills'][skill]['entry_state'].copy()
        q=np.array([1e-10,1.,.2,-.1]);q/=np.linalg.norm(q)
        state[3:7]=q;state[11:15]=q
        negative=state.copy();negative[3:7]*=-1;negative[11:15]*=-1
        a=Policy(model,config);b=Policy(model,config)
        fa=a.memory.update(first['initial_rgb'],state,0);fb=b.memory.update(first['initial_rgb'],negative,0)
        a.arm=b.arm=first['arm'];a.reverse=b.reverse=first['reverse']
        a._enter(skill,fa,state);b._enter(skill,fb,negative)
        validate_actions(a.plan,len(a.plan));validate_actions(b.plan,len(b.plan))
        assert angle(a.plan[:,3:7],b.plan[:,3:7]).max()<2e-6
        assert angle(a.plan[:,11:15],b.plan[:,11:15]).max()<2e-6
        near_pi_cases+=1
    synthetic=np.repeat(first['initial_state'][None],2,axis=0)
    synthetic[:,3:7]=from_rotation_vector(np.deg2rad([179.,181.])[:,None]*np.array([[1.,0,0]]))
    origin=first['initial_state'].copy();origin[3:7]=[1,0,0,0]
    crossing=decode(encode(synthetic,origin,65),origin,65)
    assert angle(crossing[32,3:7],[0.,1.,0.,0.])<1e-6
    for start in (3,11):
        quats=np.array([r['initial_state'][start:start+4] for r in records]);neg=quats.copy();neg[::2]*=-1
        assert angle(quaternion_medoid(quats),quaternion_medoid(neg))<1e-6
    return {'passed':True,'actual_episode_ids':[r['id'] for r in records],
            'actual_fitted_entries_checked':entry_count,'actual_runtime_invocations_checked':runtime_entries,
            'entry_roundtrip_max_abs':maximum_roundtrip,'q_sign_runtime_physical_equivalence':True,
            'near_pi_runtime_skill_cases':near_pi_cases,'179_to_181_crossing_checked':True,
            'actual_initial_rotation_statistic_q_sign_invariant':True,
            'full_path_position_step_max_m':maximum_step,'full_path_orientation_step_max_rad':maximum_angle,
            'regularized_condition_max':max_condition,'weight_l1_max':max_l1,
            'causal_predicted_duration_position_rmse_m':float(np.sqrt(np.mean(np.array(errors)[:,0]**2))),
            'causal_predicted_duration_orientation_mean_rad':float(np.mean(np.array(errors)[:,1])),
            'recorded_stream_final_status_counts':statuses,
            'scope':'actual current recorded RGB/state, horizon16, only recorded-row callbacks; not physical rollout'}


def hold_and_continuity_checks(record,model,config):
    from policy import Policy
    r=record;k=r['skills'][1];rgb=r['initial_rgb'];state=k['entry_state']
    def invocation():
        p=Policy(model,config);p.arm=r['arm'];p.reverse=r['reverse']
        for i in range(k['start']//16+1):p.memory.update(r['decision_rgb'][i],r['decision_states'][i],i*16)
        p._enter(1,k['entry'],state);return p
    p=invocation();p.cursor=len(p.plan)
    far=state.copy();far[r['arm']*8:r['arm']*8+3]+=.5
    held=validate_actions(p.predict(Observation(rgb,robot_state=far),16),16)
    assert p.paused and not p.terminal and np.allclose(held,normalize_raw(far)[None],atol=1e-6)
    old=p.skill_issued;motion=p.motion_issued
    for action in held:p.on_action_issued(action)
    assert p.skill_issued==old+16 and p.motion_issued==motion
    again=p.predict(Observation(rgb,robot_state=far),16)
    assert p.paused and np.allclose(again,normalize_raw(far)[None],atol=1e-6)
    attained=p.plan[-1].copy();p.predict(Observation(rgb,robot_state=attained),16)
    assert not p.paused and p.skill==2
    p=invocation();p.cursor=len(p.plan);p.motion_issued=p._no_progress_budget()
    budget=p.motion_issued;held=p.predict(Observation(rgb,robot_state=state),16)
    assert p.paused and p.pause_reason=='no_measured_progress' and np.allclose(held,normalize_raw(state)[None],atol=1e-6)
    for action in held[:3]:p.on_action_issued(action)
    assert p.skill_issued==3 and p.motion_issued==budget
    middle=p.plan[len(p.plan)//2].copy();p.predict(Observation(rgb,robot_state=middle),16)
    assert not p.paused and p.prediction_mode=='motion'
    p=invocation()
    for _ in range(p._no_progress_budget()//16+4):
        a=p.predict(Observation(rgb,robot_state=state),16)
        for action in a:p.on_action_issued(action)
    assert p.paused and p.motion_issued<=p._no_progress_budget()
    no_motion=p.motion_issued;a=p.predict(Observation(rgb,robot_state=state),16)
    for action in a:p.on_action_issued(action)
    assert p.motion_issued==no_motion and np.allclose(a,normalize_raw(state)[None],atol=1e-6)
    p=Policy(model,config);initial=Observation(r['initial_rgb'],robot_state=r['initial_state'])
    first=p.predict(initial,16);same=p.predict(initial,16)
    assert np.array_equal(first,same) and p.issued_count==0
    for action in first[:3]:p.on_action_issued(action)
    remaining=p.predict(initial,16);assert np.array_equal(remaining[:13],first[3:])
    p.reset();assert not p.paused and p.issued_count==0 and not p.history
    assert np.array_equal(p.predict(initial,16),first)
    p=Policy(model,config);current=r['initial_state'].copy()
    for decisions in range(60):
        actions=validate_actions(p.predict(Observation(r['initial_rgb'],robot_state=current),16),16)
        if p.terminal:break
        for a in actions:p.on_action_issued(a)
        current=actions[-1].copy()
    assert p.terminal and p.skill==2 and p.status=='nominal_motion_finished'
    assert not p.get_debug_state()['physical_success_certified']
    return {'passed':True,'unsupported_hold_is_current_measured_pose':True,
            'exhausted_budget_hold_is_current_measured_pose':True,'all_hold_callbacks_accounted':True,
            'later_measured_attainment_advances_skill':True,'later_supported_progress_resumes_suffix':True,
            'no_progress_motion_commands_bounded':True,'no_invocation_cap_or_permanent_failure_latch':True,
            'partial_reset_checked':True,'nominal_ideal_tracking_decisions':decisions+1,
            'nominal_effect':p.effect,'scope':'numerical mechanics, not physical recovery/success'}
