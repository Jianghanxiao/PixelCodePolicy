"""Whole-episode training/calibration for current support and local approach evidence."""
import numpy as np


def _bank(episodes,columns):
    arrays=[];labels=[];ids=[]
    for e in episodes:
        for label,key in ((1,'positive_rows'),(0,'negative_rows')):
            rows=e[key];arrays.append(e['scene'][rows][:,columns]);labels.extend([label]*len(rows));ids.extend([e['id']]*len(rows))
    x=np.concatenate(arrays);mean=x.mean(0);scale=x.std(0);scale[scale<1e-8]=1
    return {'effect_columns':np.asarray(columns),'effect_mean':mean,'effect_scale':scale,
            'effect_bank':(x-mean)/scale,'effect_labels':np.asarray(labels),'effect_ids':np.asarray(ids)}


def _scores(model,x):
    z=(x[:,model['effect_columns']]-model['effect_mean'])/model['effect_scale'];b=model['effect_bank']
    d=np.maximum(0,(z*z).mean(1)[:,None]+(b*b).mean(1)[None,:]-2*z@b.T/z.shape[1])
    pos=d[:,model['effect_labels']==1].min(1);neg=d[:,model['effect_labels']==0].min(1)
    return neg/(pos+neg+1e-12),pos


def fit_effect(episodes,columns):
    scores=[];distances=[];labels=[];records=[]
    for e in episodes:
        model=_bank([x for x in episodes if x['id']!=e['id']],columns)
        for label,key in ((1,'positive_rows'),(0,'negative_rows')):
            ss,dd=_scores(model,e['scene'][e[key]])
            scores.extend(ss);distances.extend(dd);labels.extend([label]*len(ss))
            records.extend({'episode':e['id'],'row':int(t),'label':label,'score':float(s),'positive_distance':float(d)} for t,s,d in zip(e[key],ss,dd))
    scores=np.asarray(scores);distances=np.asarray(distances);labels=np.asarray(labels)
    threshold=float(np.nextafter(scores[labels==0].max(),1.));support=float(distances[labels==1].max())
    model=_bank(episodes,columns)
    model.update(effect_threshold=threshold,effect_positive_support_max=support)
    # Complexity is explicit and evaluated without outer query examples.
    loss=float(np.mean(-np.log(np.clip(np.where(labels==1,scores,1-scores),1e-9,1))))
    criterion=2*len(scores)*loss+len(columns)*np.log(len(scores))
    report={'score':criterion,'log_loss':loss,'dimension':len(columns),'threshold':threshold,'support_max':support,
            'positive_count':int(sum(labels==1)),'negative_count':int(sum(labels==0)),
            'positive_supported':int(sum((labels==1)&(scores>=threshold)&(distances<=support))),
            'false_supported_negative':int(sum((labels==0)&(scores>=threshold)&(distances<=support))),
            'whole_episode_calibration':records}
    return model,report


def choose_effect(episodes):
    choices={'head_context':list(range(58))+list(range(174,270)),
             'three_view_context_pose':list(range(286))}
    models={};reports={}
    for name,columns in choices.items():models[name],reports[name]=fit_effect(episodes,columns)
    selected=min(reports,key=lambda name:reports[name]['score'])
    models[selected]['effect_method']=selected
    return models[selected],{'selected':selected,'candidates':reports}


def table_numeric_eligible(model,episode,row):
    from policy import choose_arm,FEATURE_COLUMNS,current_feature_supported
    f=episode['features'][model['detector']][row];state=episode['states'][row];confidence=model['confidence']
    if not current_feature_supported(f,confidence):return False
    if not model['table_y'][0]<=f[1]<=model['table_y'][1] or f[1]+f[4]/4>=model['basket'][1]:return False
    if any(state[8*a+7]<model['grip_thresholds'][a] for a in (0,1)):return False
    arm=choose_arm(model,f);j=arm*8;ix=np.where((model['arms']==arm)&(model['episode_ids']!=episode['id']))[0]
    d=np.sum(((model['features'][ix][:,FEATURE_COLUMNS]-f[FEATURE_COLUMNS])/model['feature_scale'])**2,axis=1)
    d+=model['state_weight']*np.sum(((model['starts'][ix,j:j+3]-state[j:j+3])/model['start_scale'][arm])**2,axis=1)
    return bool(d.min()<=model['table_source_support_max'][arm])


def fit_table(episodes,base_model,method=None):
    """Current released-table support, distinct from red identity and basket support."""
    from policy import current_feature_supported
    views=[];current_rows=[]
    for e in episodes:
        features=e['features'][base_model['detector']];positive=[];excluded=[]
        for t in e['table_positive_rows']:
            f=features[t]
            reliable=(current_feature_supported(f,base_model['confidence'])
                and base_model['table_y'][0]<=f[1]<=base_model['table_y'][1]
                and f[1]+f[4]/4<base_model['basket'][1])
            (positive if reliable else excluded).append(t)
        if not positive:raise ValueError('No current table-positive evidence '+e['id'])
        views.append(dict(e,positive_rows=positive,negative_rows=e['table_negative_rows']))
        current_rows.append({'episode':e['id'],'current_geometry_positive_rows':positive,
            'excluded_ambiguous_annotation_rows':excluded})
    choices={'head_geometry':list(range(10)),
             'three_view_geometry':list(range(10))+list(range(58,68))+list(range(116,126)),
             'head_context':list(range(58))+list(range(174,270))}
    reports={};models={};decisions={};byid={e['id']:e for e in episodes}
    for name,columns in choices.items():
        model,report=fit_effect(views,columns)
        hard=[];decision={}
        for record in report['whole_episode_calibration']:
            eligible=table_numeric_eligible(base_model,byid[record['episode']],record['row'])
            record['eligible_for_table_consumer']=eligible
            if not record['label'] and eligible:hard.append(record['score'])
        threshold=max([.5]+[float(np.nextafter(s,1.)) for s in hard])
        model['effect_threshold']=threshold;report['conditional_threshold']=threshold;report['eligible_negative_count']=len(hard)
        for record in report['whole_episode_calibration']:
            decision[record['episode'],record['row']]=bool(record['eligible_for_table_consumer'] and record['score']>=threshold and record['positive_distance']<=model['effect_positive_support_max'])
        models[name]=model;reports[name]=report;decisions[name]=decision
    decisions['appearance_union']={key:decisions['head_context'].get(key,False) or decisions['three_view_geometry'].get(key,False) for key in decisions['head_context']}
    rankings={}
    for name,decision in decisions.items():
        count=0;delays=[]
        for e in views:
            for c in e['segments']:
                hits=[t for t in range(c['entry']+2,c['close']) if all(decision.get((e['id'],t-k),False) for k in (0,1,2))]
                if hits:count+=1;delays.append(hits[0]-c['entry'])
        dimension=184 if name=='appearance_union' else len(choices[name])
        rankings[name]={'supported_entry_windows':count,'mean_entry_delay':float(np.mean(delays)) if delays else 1e9,'dimension':dimension}
    selected=method or min(rankings,key=lambda n:(-rankings[n]['supported_entry_windows'],rankings[n]['mean_entry_delay'],rankings[n]['dimension']))
    components=['head_context','three_view_geometry'] if selected=='appearance_union' else [selected]
    result={'table_method':selected,'table_components':components,'table_ids':models[components[0]]['effect_ids']}
    for name in components:
        result.update({'table_'+name+'_'+k:v for k,v in models[name].items()})
    return result,{'selected':selected,'components':reports,'candidate_entry_coverage':rankings,
                   'current_positive_provenance':current_rows,
                   'rule':'Each branch calibrates only negative observations that can reach the released-table consumer, with other source episodes. The0.5 center compares positive/negative distances; larger eligible-negative scores raise it. Select by whole-episode stable entry-window coverage/delay, then dimension. Appearance union accepts either calibrated view representation, with common open-grip, source and fresh-geometry gates.'}


def fit_source_support(model):
    """Empirical leave-episode-out support of complete table-conditioned sources."""
    from policy import FEATURE_COLUMNS
    ceilings=[];reports=[]
    for arm in (0,1):
        distances=[]
        for i in np.where(model['arms']==arm)[0]:
            ix=np.where((model['arms']==arm)&(model['episode_ids']!=model['episode_ids'][i]))[0]
            d=np.sum(((model['features'][ix][:,FEATURE_COLUMNS]-model['features'][i,FEATURE_COLUMNS])/model['feature_scale'])**2,axis=1)
            j=8*arm;d+=model['state_weight']*np.sum(((model['starts'][ix,j:j+3]-model['starts'][i,j:j+3])/model['start_scale'][arm])**2,axis=1)
            distances.append(float(d.min()))
        ceilings.append(float(max(distances)));reports.append({'arm':arm,'whole_episode_distances':distances,'maximum':max(distances)})
    return {'table_source_support_max':np.asarray(ceilings)},reports


def local_vector(wrist,head,state,arm):
    return np.r_[wrist[:7],head[:2],state[arm*8+3:arm*8+7],state[arm*8:arm*8+3]]


def fit_local(episodes):
    result={};reports=[]
    for arm in (0,1):
        x=[];y=[];ids=[];positive=[];positive_ids=[];negative=[];negative_ids=[];steps=[];quality=[];negative_quality=[]
        for e in episodes:
            view='wrist_2' if arm==0 else 'wrist_1';j=8*arm
            for c in e['segments']:
                if c['arm']!=arm:continue
                close=c['close'];entry=c['entry']
                for t in range(max(entry,close-20),close):
                    f=e['wrist'][view][t];state=e['states'][t]
                    q=state[j+3:j+7].copy();q/=np.linalg.norm(q)
                    goal=e['actions'][close,j+3:j+7].copy();goal/=np.linalg.norm(goal)
                    if q@goal<0:goal=-goal
                    x.append(local_vector(f,e['features']['hsv'][t],state,arm));y.append(np.r_[e['actions'][close,j:j+3]-state[j:j+3],goal-q]);ids.append(e['id'])
                    if t>=close-12:
                        positive.append(local_vector(f,e['features']['hsv'][t],state,arm));positive_ids.append(e['id']);quality.append(float(f[2]*f[8]))
                for t in sorted(set([0,entry,max(entry,close-30),max(entry,close-25),max(entry,close-20)])):
                    if t>close-20:continue
                    negative.append(local_vector(e['wrist'][view][t],e['features']['hsv'][t],e['states'][t],arm))
                    negative_ids.append(e['id'])
                    ff=e['wrist'][view][t];negative_quality.append(float(ff[2]*ff[8]))
                steps.extend(np.linalg.norm(np.diff(e['actions'][entry:c['end'],j:j+3],axis=0),axis=1).tolist())
        x=np.asarray(x);y=np.asarray(y);ids=np.asarray(ids);positive=np.asarray(positive);positive_ids=np.asarray(positive_ids);negative=np.asarray(negative);negative_ids=np.asarray(negative_ids)
        mean=x.mean(0);scale=x.std(0);scale[scale<1e-8]=1
        z=(x-mean)/scale;design=np.c_[np.ones(len(z)),z]
        ridge=.1;coef=np.linalg.solve(design.T@design+np.eye(design.shape[1])*ridge,design.T@y)
        # Current approach support uses observed near-contact samples; its distance
        # envelope is calibrated leave-one-episode-out, never from an outer query.
        nn=[];xyz=[];negative_scores=[];positive_scores=[]
        def distances(a,b):
            return np.maximum(0,np.mean(a*a,1)[:,None]+np.mean(b*b,1)[None,:]-2*a@b.T/a.shape[1])
        for ident in np.unique(ids):
            train=ids!=ident;test=~train
            mm=x[train].mean(0);ss=x[train].std(0);ss[ss<1e-8]=1
            zz=(x[train]-mm)/ss;dd=np.c_[np.ones(sum(train)),zz]
            bb=np.linalg.solve(dd.T@dd+np.eye(dd.shape[1])*ridge,dd.T@y[train])
            xx=(x[test]-mm)/ss;pred=np.c_[np.ones(sum(test)),xx]@bb
            xyz.extend(np.linalg.norm(pred[:,:3]-y[test,:3],axis=1).tolist())
            pp=(positive[positive_ids!=ident]-mm)/ss;nnn=(negative[negative_ids!=ident]-mm)/ss
            for label,values in ((1,positive[positive_ids==ident]),(0,negative[negative_ids==ident])):
                test_values=(values-mm)/ss
                dp=distances(test_values,pp).min(1);dn=distances(test_values,nnn).min(1);score=dn/(dp+dn+1e-12)
                if label:positive_scores.extend(score.tolist());nn.extend(dp.tolist())
                else:negative_scores.extend(score.tolist())
        result[f'local_mean_{arm}']=mean;result[f'local_scale_{arm}']=scale;result[f'local_coef_{arm}']=coef
        result[f'local_bank_{arm}']=(positive-mean)/scale;result[f'local_negative_bank_{arm}']=(negative-mean)/scale;result[f'local_ids_{arm}']=ids
        result[f'local_support_{arm}']=float(max(nn))
        result[f'local_confidence_threshold_{arm}']=float(np.nextafter(max(negative_scores),1.))
        result[f'local_delta_min_{arm}']=y[:,:3].min(0);result[f'local_delta_max_{arm}']=y[:,:3].max(0)
        result[f'local_step_limit_{arm}']=float(max(steps))
        candidates=np.unique(np.r_[quality,negative_quality]);thresholds=(candidates[:-1]+candidates[1:])/2
        losses=[np.mean(np.asarray(quality)<th)+np.mean(np.asarray(negative_quality)>=th) for th in thresholds]
        result[f'local_quality_min_{arm}']=float(thresholds[int(np.argmin(losses))])
        reports.append({'arm':arm,'view':view,'sample_count':len(x),'episode_ids':sorted(set(ids.tolist())),
                        'rank':int(np.linalg.matrix_rank(design)),'condition':float(np.linalg.cond(design)),
                        'leave_episode_out_xyz_error_mean_m':float(np.mean(xyz)),'leave_episode_out_xyz_error_max_m':float(max(xyz)),
                        'support_max':float(max(nn)),'confidence_threshold':result[f'local_confidence_threshold_{arm}'],
                        'positive_count':len(positive),'negative_count':len(negative),
                        'positive_confident':sum(s>=result[f'local_confidence_threshold_{arm}'] for s in positive_scores)})
    result['local_lead']=20
    return result,reports
