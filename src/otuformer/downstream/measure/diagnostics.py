"""Bounded joint support spools and additive diagnostic schemas."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import uuid
import numpy as np
from .records import SpoolRef

SUPPORT_FILE = 'joint_support.jsonl'
JOINT_SECTIONS_FILE = 'joint_sections.csv'
JOINT_INTERVALS_FILE = 'joint_intervals.jsonl'
TAIL_RUNS_FILE = 'tail_runs.jsonl'
SUMMARY_SUFFIXES = ('status','reason','count','min_px','max_px','mean_px','median_px','min_section_index','max_section_index','median_section_index')
TAIL_SUFFIXES = ('status','reason','cutoff_px','check_cutoff_px','candidate_source','candidate_count','excluded_count')
SECTION_DIAGNOSTICS = ('low_status','high_status','low_primary_candidate','low_check_candidate','low_candidate','low_excluded','high_primary_candidate','high_check_candidate','high_candidate','high_excluded','screened_excluded','screened_reason_codes_json')


def metric_columns():
    names=['section_cross_axis_policy','joint_support_status','joint_support_reason','joint_derived_status','joint_derived_reason']
    names += ['joint_'+name+'_px2' for name in ('both_selected','axis1_only','axis2_only','both_secondary','retained')]
    for axis in ('a1','a2'):
        for source in ('', 'joint_'):
            prefix=axis+'_'+source
            names += [prefix+x for x in ('support_lower_px','support_upper_px','source_finite_count')]
            for side in ('low','high'):
                names += [prefix+side+'_'+s for s in TAIL_SUFFIXES]
            names += [prefix+'screened_'+s for s in SUMMARY_SUFFIXES]
            if source:
                names += [prefix+kind+'_'+s for kind in ('raw','filtered') for s in SUMMARY_SUFFIXES]
    return tuple(names)


def file_digest(path):
    digest=hashlib.sha256();size=0
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):
            size+=len(chunk);digest.update(chunk)
    return size,digest.hexdigest()


def compact_support(result, out_dir, shape, save_sections):
    if result.joint is None:
        return result
    joint=result.joint
    reference=None
    if save_sections:
        directory=Path(out_dir)/'.joint-spools'
        directory.mkdir(parents=True,exist_ok=True)
        path=directory/(uuid.uuid4().hex+'.jsonl')
        height,width=shape
        metadata={'object_key':result.ref.object_key,'support_status':joint.support_status,
                  'support_reason':joint.support_reason,'derived_status':joint.derived_status,
                  'derived_reason':joint.derived_reason,'policy':joint.policy,'width':width,'height':height,
                  'support_counts':joint.support_counts,'retained_count':joint.retained_count,
                  'code_definitions':{'1':'both_selected','2':'axis1_only','3':'axis2_only','4':'both_secondary'}}
        with path.open('w',encoding='utf-8',newline='\n') as handle:
            prefix=json.dumps(metadata,ensure_ascii=False,separators=(',',':'))
            handle.write(prefix[:-1]+',"runs":[')
            first=True
            if joint.support_codes is not None:
                x0,y0=joint.support_origin_xy
                for y,row in enumerate(joint.support_codes):
                    boundaries=np.r_[0,np.flatnonzero(np.diff(row)!=0)+1,len(row)]
                    for a,b in zip(boundaries[:-1],boundaries[1:]):
                        if row[a]:
                            if not first:handle.write(',')
                            handle.write(json.dumps([y+y0,int(a)+x0,int(b)+x0,int(row[a])],separators=(',',':')))
                            first=False
            handle.write(']}\n')
        size,digest=file_digest(path)
        reference=SpoolRef(path.name,size,digest,result.ref.object_key,width,height,joint.support_status,joint.derived_status)
    return replace(result,joint=replace(joint,support_codes=None,support_origin_xy=None,support_spool=reference))


def tail_fields(screen):
    row={}
    for side in ('low','high'):
        tail=getattr(screen,side)
        for key in ('status','reason','cutoff_px','check_cutoff_px','candidate_source'):
            row[side+'_'+key]=getattr(tail,key)
        row[side+'_candidate_count']=int(tail.candidate.sum())
        row[side+'_excluded_count']=int(tail.excluded.sum())
    return row


def section_fields(screen,index):
    row={'screened_excluded':bool(screen.excluded[index]),'screened_reason_codes_json':list(screen.reasons[index])}
    for side in ('low','high'):
        tail=getattr(screen,side)
        row[side+'_status']=tail.status
        for key in ('primary_candidate','check_candidate','candidate','excluded'):
            row[side+'_'+key]=bool(getattr(tail,key)[index])
    return row


def aggregate_evidence(result):
    joint=result.joint
    record={'object_key':result.ref.object_key,'sources':{}}
    if joint:
        record['joint']={key:getattr(joint,key) for key in ('policy','support_status','support_reason','derived_status','derived_reason','support_counts','retained_count')}
    for source,profiles,screens in (('original',result.profiles,result.screens),('joint',joint.profiles if joint else (),result.joint_screens)):
        axes=[]
        for p,s in zip(profiles,screens):
            axis={'axis_id':p.axis_id,'source_finite_count':int(np.isfinite(p.section_length_px).sum()),
                  'support_lower_px':p.support_lower_px,'support_upper_px':p.support_upper_px,
                  'screened_status':s.summary.status,'screened_reason':s.summary.reason,**tail_fields(s)}
            for side in ('low','high'):axis[side+'_density']=getattr(s,side).diagnostics
            axes.append(axis)
        record['sources'][source]=axes
    return record


def tail_runs(result):
    joint=result.joint
    for source,profiles,screens in (('original',result.profiles,result.screens),('joint',joint.profiles if joint else (),result.joint_screens)):
        for p,s in zip(profiles,screens):
            for side in ('low','high'):
                t=getattr(s,side)
                row={'object_key':result.ref.object_key,'source':source,'axis_id':p.axis_id,'side':side,
                     'status':t.status,'source_finite_count':int(np.isfinite(p.section_length_px).sum()),
                     'support_lower_px':p.support_lower_px,'support_upper_px':p.support_upper_px,'runs':{}}
                for name in ('primary_candidate','check_candidate','candidate','excluded'):
                    mask=getattr(t,name);changes=np.diff(np.r_[False,mask,False].astype(int))
                    starts,stops=np.flatnonzero(changes==1),np.flatnonzero(changes==-1)-1
                    row['runs'][name]=[[int(a),int(b),float(p.offsets_px[a]),float(p.offsets_px[b])] for a,b in zip(starts,stops)]
                yield row
