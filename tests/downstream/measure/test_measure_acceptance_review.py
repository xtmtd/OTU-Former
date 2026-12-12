"""Input trust boundaries and method availability regressions from acceptance review."""
from dataclasses import replace
import struct
import zlib
import numpy as np
import pytest
from tests.downstream.measure.support.helpers import measure, options
from tests.downstream.measure.support.helpers import mask_run, two_mask_dir, run
from otuformer.downstream.measure.inputs import decode_mask_png, MeasureInputError
from otuformer.data.masks import MaskDecodeError


def test_skeleton_summary_preserves_actual_raw_pruned_and_physical_values(tmp_path):
    import csv
    from types import SimpleNamespace
    from otuformer.downstream.measure.artifacts import MeasurementTables, summarize_metrics
    from tests.downstream.measure.support.helpers import make_ref
    mask=np.ones((5,21),bool)
    result=measure(mask,options=options(skeleton_length=True,skeleton_prune_length_px=1.))
    ring=np.zeros((11,11),bool);ring[2:9,2:9]=True;ring[4:7,4:7]=False
    unavailable=measure(ring,options=options(skeleton_length=True,skeleton_prune_length_px=1.))
    tables=MeasurementTables(tmp_path/'tables',skeleton_enabled=True,save_sections=False)
    try:
        job=SimpleNamespace(view='unknown',view_source='none',pixel_size_um=2.,scale_source='batch')
        rows=[tables._metric_row(job,r) for r in (result,unavailable)]
        path=tmp_path/'metrics.csv'
        with path.open('w') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader()
            for row in rows:writer.writerow({k:'' if v is None else v for k,v in row.items()})
        summaries={r['metric']:r for r in summarize_metrics(path,[{'source_id':'mask'}],2)}
        for kind,status in [('raw','skeleton_status'),('pruned','skeleton_pruned_status')]:
            for name in ('path_px','chord_px','path_um','chord_um','ratio'):
                metric=f'skeleton_{kind}_{name}'
                values=[float(r[metric]) for r in rows if r[status]=='available' and r[metric] is not None]
                assert values
                assert summaries[metric]['count']==len(values)
                assert summaries[metric]['mean']==pytest.approx(np.mean(values))
        assert rows[1]['skeleton_status']=='unavailable'
    finally:tables.close()


@pytest.mark.parametrize('depth',[8,16])
def test_supported_grayscale_labels_preserve_pixels_and_final_ids(tmp_path,depth):
    from otuformer.downstream.measure.inputs import prepare_measure, decode_job
    from otuformer.downstream.measure.records import MeasureOptions
    values=[0,1,2,255 if depth==8 else 513]
    raw=b'\0'+(bytes(values) if depth==8 else struct.pack('>HHHH',*values))
    png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',4,1,depth,0,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b'')
    pixels,ids=decode_mask_png(png,'labels',reference='ids.png')
    np.testing.assert_array_equal(pixels,[values]);assert ids==tuple(values[1:])
    masks=tmp_path/'labels';masks.mkdir();(masks/'labels.png').write_bytes(png)
    prepared=prepare_measure(MeasureOptions(mask_dir=masks,mask_kind='labels',out_dir=tmp_path/'out'))
    assert [o.label_id for o in prepared.jobs[0].objects]==values[1:]
    for ref,mask in decode_job(prepared.jobs[0]):
        np.testing.assert_array_equal(mask,pixels==ref.label_id)


@pytest.mark.parametrize('depth',[2,4])
@pytest.mark.parametrize('kind',['labels','binary'])
def test_packed_grayscale_never_reencoded_into_object_ids(tmp_path,depth,kind):
    # PNG grayscale [0,1,2,3], packed at the ORIGINAL bit depth.
    from otuformer.downstream.measure.inputs import prepare_measure
    from otuformer.downstream.measure.records import MeasureOptions
    packed=bytes([0b00011011]) if depth==2 else bytes([0x01,0x23])
    raw=b'\0'+packed
    png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',4,1,depth,0,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b'')
    with pytest.raises(MaskDecodeError,match='original'):
        decode_mask_png(png,kind,reference='packed.png')
    masks=tmp_path/'packed';masks.mkdir();(masks/'packed.png').write_bytes(png)
    prepared=prepare_measure(MeasureOptions(mask_dir=masks,mask_kind=kind,out_dir=tmp_path/'out'))
    assert all(o.issues for job in prepared.jobs for o in job.objects)
    assert not any(o.label_id in (85,170,17,34,51) for job in prepared.jobs for o in job.objects)


@pytest.mark.parametrize('depth',[1,2,4])
def test_binary_packed_endpoints_rejected_even_when_pillow_makes_binary(depth):
    # Only zero and the maximum packed value; Pillow would yield0/255.
    packed=bytes([((1<<depth)-1) << (8-2*depth)])
    png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',2,1,depth,0,0,0,0))+chunk(b'IDAT',zlib.compress(b'\0'+packed))+chunk(b'IEND',b'')
    with pytest.raises(MaskDecodeError,match='original 8-bit grayscale'):
        decode_mask_png(png,'binary',reference='packed-binary.png')


@pytest.mark.parametrize('kind,depth,color,width,scanline', [
    ('labels', 2, 0, 4, b'\x1b'),
    ('binary', 2, 0, 2, b'\x30'),
    ('alpha', 16, 6, 2, struct.pack('>8H', 0, 0, 0, 127, 0, 0, 0, 256)),
])
def test_mask_rejects_misplaced_ihdr_before_decoding(tmp_path, kind, depth, color, width, scanline):
    from otuformer.downstream.measure.inputs import prepare_measure, decode_job
    from otuformer.downstream.measure.records import MeasureOptions

    masks = tmp_path / 'masks'
    masks.mkdir()
    header = struct.pack('>IIBBBBB', width, 1, depth, color, 0, 0, 0)
    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'tEXt', b'Comment\0fixture') + chunk(b'IHDR', header)
           + chunk(b'IDAT', zlib.compress(b'\0' + scanline)) + chunk(b'IEND', b''))
    (masks / 'bad.png').write_bytes(png)
    prepared = prepare_measure(MeasureOptions(mask_dir=masks, mask_kind=kind, out_dir=tmp_path / 'out'))
    (job,) = prepared.jobs
    assert [issue.code for ref in job.objects for issue in ref.issues] == ['unreadable_mask']
    (ref, mask), = decode_job(job)
    assert mask is None and 'IHDR' in ref.issues[0].message


def test_mask_rejects_second_ihdr_that_changes_label_depth():
    def header(depth):
        return chunk(b'IHDR', struct.pack('>IIBBBBB', 4, 1, depth, 0, 0, 0, 0))

    png = (b'\x89PNG\r\n\x1a\n' + header(8) + header(2)
           + chunk(b'IDAT', zlib.compress(b'\0\x1b')) + chunk(b'IEND', b''))
    with pytest.raises(MaskDecodeError, match='IHDR'):
        decode_mask_png(png, 'labels', reference='duplicate-header.png')


def test_mask_rejects_nonstandard_ihdr_length():
    header = struct.pack('>IIBBBBB', 1, 1, 8, 0, 0, 0, 0) + b'\0'
    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
           + chunk(b'IDAT', zlib.compress(b'\0\1')) + chunk(b'IEND', b''))
    with pytest.raises(MaskDecodeError, match='IHDR'):
        decode_mask_png(png, 'labels', reference='bad-length.png')


def test_mask_rejects_multiframe_png_instead_of_measuring_only_first(tmp_path):
    from PIL import Image
    from otuformer.downstream.measure.inputs import prepare_measure, decode_job
    from otuformer.downstream.measure.records import MeasureOptions

    masks = tmp_path / 'masks'
    masks.mkdir()
    first, second = [Image.frombytes('L', (2, 1), bytes([0, label])) for label in (7, 13)]
    first.save(masks / 'animation.png', save_all=True, append_images=[second], duration=100)
    first.save(masks / 'static.png')
    prepared = prepare_measure(MeasureOptions(mask_dir=masks, mask_kind='labels', out_dir=tmp_path / 'out'))
    animated, static = prepared.jobs
    (ref, mask), = decode_job(animated)
    assert mask is None and ref.issues[0].code == 'unsupported_mask_format'
    assert 'single-frame' in ref.issues[0].message
    (ref, mask), = decode_job(static)
    assert not ref.issues and ref.label_id == 7
    np.testing.assert_array_equal(mask, [[False, True]])


def test_display_histogram_near_constant_edges_strictly_increase():
    from otuformer.downstream.measure.visualization import histogram
    mask=np.zeros((44,36),bool);mask[1:42,1:34]=True
    result=measure(mask,options=options(filter_high_valley_ratio=.3),override_angle_deg=.0001)
    values=result.profiles[0].section_length_px.copy()
    edges,counts,missing=histogram(values)
    assert np.all(np.diff(edges)>0)
    assert counts.sum()+missing==len(values)
    np.testing.assert_array_equal(values,result.profiles[0].section_length_px)
    assert result.screens[0].high.reason=='unrepresentable_histogram_edges'


def test_overlap_metadata_names_any_two_and_three_way_and_source_tables():
    from otuformer.downstream.measure.visualization import _diagnostic_metadata
    mask=np.zeros((160,220),bool);mask[5:150,60:160]=True;mask[75:80,10:210]=True
    result=measure(mask,options=options(filter_high_valley_ratio=.3),override_angle_deg=0.)
    data=_diagnostic_metadata(result);axis=data['sources']['original'][0]
    assert result.screens[0].low.status=='disabled'
    assert axis['any_two_or_more_excluded_count']==5
    assert axis['all_three_excluded_count']==0
    assert 'continuity_low_high_overlap_count' not in axis
    assert data['evidence_join']['full_masks']['original']['sections']=='sections.csv'
    assert data['evidence_join']['full_masks']['joint']['sections']=='joint_sections.csv'


def test_near_constant_high_histogram_does_not_abort_measurement():
    mask=np.zeros((44,36),bool);mask[1:42,1:34]=True
    original=measure(mask,override_angle_deg=.0001)
    filtered=measure(mask,options=options(filter_high_valley_ratio=.3),override_angle_deg=.0001)
    assert filtered.status=='measured'
    assert filtered.screens[0].high.status=='unavailable'
    assert filtered.screens[0].high.reason=='unrepresentable_histogram_edges'
    assert filtered.metrics==original.metrics
    both=measure(mask,options=options(filter_low_valley_ratio=.3,filter_high_valley_ratio=.3),override_angle_deg=.0001)
    low_only=measure(mask,options=options(filter_low_valley_ratio=.3),override_angle_deg=.0001)
    for a,b in zip(both.screens,low_only.screens):
        np.testing.assert_array_equal(a.low.excluded,b.low.excluded)
        assert a.low.status==b.low.status
    for a,b in zip(original.filters,filtered.filters):
        np.testing.assert_array_equal(a.excluded,b.excluded)
    for a,b in zip(original.profiles,filtered.profiles):
        np.testing.assert_array_equal(a.section_length_px,b.section_length_px)


def test_128bin_unrepresentability_is_checked_independently():
    from otuformer.downstream.measure.filtering import _high_histogram_proposals,tail_decisions
    from tests.downstream.measure.support.helpers import profile_of
    values=np.linspace(33.,33.+96*np.spacing(33.),100)
    p=profile_of(values,support_span=100)
    assert _high_histogram_proposals(p,.3,64)['diagnostics']['bins']==64
    with pytest.raises(FloatingPointError,match='unrepresentable_histogram_edges'):
        _high_histogram_proposals(p,.3,128)
    _,high=tail_decisions(p,low_ratio=None,high_ratio=.3)
    assert high.status=='unavailable' and high.reason=='unrepresentable_histogram_edges'


def test_other_objects_continue_with_unavailable_high_method(tmp_path):
    from tests.downstream.measure.support.fixtures import write_mask
    masks=two_mask_dir(tmp_path)
    rgba=np.zeros((44,36,4),np.uint8);rgba[1:42,1:34,3]=255
    write_mask(masks/'a.png',rgba)
    prepared=mask_run(tmp_path,masks,'near-constant',cpus=1,filter_high_valley_ratio=.3)
    job=prepared.jobs[0]
    prepared=replace(prepared,jobs=(replace(job,overrides={o.object_key:.0001 for o in job.objects}),)+prepared.jobs[1:])
    outcome=run(prepared)
    assert outcome.exit_code==0
    assert outcome.record['diagnostics']['successful_measurement_object_count']==2


def test_background_drift_and_duplicate_snapshots_checked_before_overwrite(tmp_path,monkeypatch):
    from otuformer.data.provenance import snapshot_bytes
    from otuformer.downstream.measure import runtime
    masks=two_mask_dir(tmp_path);prepared=mask_run(tmp_path,masks,'background',visualise=True,overwrite=True)
    photo=tmp_path/'photo.png';photo.write_bytes((masks/'a.png').read_bytes());_,background=snapshot_bytes(photo)
    job=replace(prepared.jobs[0],background=background)
    prepared=replace(prepared,jobs=(job,job),source_snapshots=(job.snapshot,))
    original=runtime.read_verified_bytes;calls=[]
    def checked(snapshot):
        calls.append(snapshot.path.resolve());return original(snapshot)
    monkeypatch.setattr(runtime,'read_verified_bytes',checked)
    runtime._verify_sources(prepared)
    assert len(calls)==2 and len(set(calls))==2
    out=prepared.options.out_dir;out.mkdir();sentinel=out/'keep';sentinel.write_text('old')
    photo.write_bytes(b'changed')
    with pytest.raises(MeasureInputError):run(prepared)
    assert sentinel.read_text()=='old'


def test_mask_drift_prevents_overwrite_before_output_changes(tmp_path):
    masks=two_mask_dir(tmp_path);out=tmp_path/'existing';out.mkdir();sentinel=out/'keep.txt';sentinel.write_text('old results')
    prepared=mask_run(tmp_path,masks,'existing',overwrite=True)
    (masks/'a.png').write_bytes(b'changed after preflight')
    with pytest.raises(MeasureInputError,match='changed after preflight'):run(prepared)
    assert sentinel.read_text()=='old results'
    assert list(out.iterdir())==[sentinel]


def test_summary_excludes_disabled_and_unavailable_tail_method_counts(tmp_path):
    import csv
    from otuformer.downstream.measure.artifacts import summarize_metrics
    path=tmp_path/'metrics.csv'
    with path.open('w') as handle:
        columns=['source_id','category_id','status','pixel_size_um','view','a1_high_status','a1_high_excluded_count']
        writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader()
        for status,count in [('disabled',0),('unavailable',0),('assessable',0),('assessable',4)]:
            writer.writerow(dict(source_id='s',category_id='',status='measured',pixel_size_um='',view='unknown',a1_high_status=status,a1_high_excluded_count=count))
    rows=summarize_metrics(path,[{'source_id':'s'}],4)
    row=next(r for r in rows if r['metric']=='a1_high_excluded_count')
    assert row['count']==2 and row['mean']==2


def test_definition_semantics_are_table_specific():
    from otuformer.downstream.measure.artifacts import definition_rows
    rows={(r['table'],r['column']):r for r in definition_rows()}
    support=rows['joint_support.jsonl','runs']
    tail=rows['tail_runs.jsonl','runs']
    assert support['unit']=='json' and 'exclusive' in support['definition']
    assert 'row' in support['definition'] and 'code' in support['definition']
    assert 'inclusive' in tail['definition'] and 'primary_candidate' in tail['definition']
    assert rows['joint_support.jsonl','width']['unit']=='px'
    assert rows['joint_support.jsonl','height']['unit']=='px'
    assert 'both_selected' in rows['joint_support.jsonl','code_definitions']['definition']


def test_diagnostic_plot_metadata_names_method_parameters_and_overlap(tmp_path):
    from otuformer.downstream.measure.visualization import render_object
    mask=np.zeros((20,25),bool);mask[2:18,3:22]=True
    result=measure(mask,options=options(filter_high_valley_ratio=.3))
    plots=render_object(None,mask,result,out_dir=tmp_path,pixel_size_um=None)
    record=next(p.diagnostics for p in plots if p.path=='diagnostics.png')
    assert record['interval_policy']=='longest' and record['cross_axis_policy']=='none'
    assert record['methods']['high']=='smoothed_histogram_64_128_sigma1_2'
    axis=record['sources']['original'][0]
    assert axis['high']['ratio']==.3 and 'excluded_count' in axis['high']
    assert 'any_two_or_more_excluded_count' in axis
    assert record['evidence_join']['object_key']==result.ref.object_key


def chunk(kind,data):
    return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data)&0xffffffff)


@pytest.mark.parametrize('foreground',[1,255])
def test_original_8bit_hard_alpha_still_supported(foreground):
    import io
    from PIL import Image
    rgba=np.zeros((2,3,4),np.uint8);rgba[0,1,3]=foreground
    out=io.BytesIO();Image.fromarray(rgba).save(out,format='PNG')
    mask,_=decode_mask_png(out.getvalue(),'alpha',reference='hard8.png')
    np.testing.assert_array_equal(mask,rgba[...,3]!=0)


def test_original_16bit_soft_alpha_rejected_before_pillow_downcast():
    raw=b'\0'+b''.join(struct.pack('>HHHH',100,100,100,a) for a in [127,256,511])
    png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',3,1,16,6,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b'')
    with pytest.raises(MaskDecodeError,match='8-bit RGBA'):decode_mask_png(png,'alpha',reference='soft16.png')
