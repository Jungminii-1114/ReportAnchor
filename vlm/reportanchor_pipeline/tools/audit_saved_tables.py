"""Refresh saved table reviews and compare prospective split routes. No inference."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_pipeline import region_context,attach_quality_audit,export
from extraction_audit import VERSION
from table_split import source_cell_rule_conflicts,plan_table_split


def hashes(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--pdf',type=Path)
    args=ap.parse_args();src=args.input.resolve();out=args.output.resolve()
    if out.exists() or out.is_relative_to(src) or src.is_relative_to(out):
        ap.error('Use a new output directory outside the input directory')
    before=hashes(src);doc=json.loads((src/'document_result.json').read_text(encoding='utf-8'))
    pdf=None
    if args.pdf:
        import pymupdf
        if hashlib.sha256(args.pdf.read_bytes()).hexdigest()!=doc['document']['sha256']:
            ap.error('PDF identity does not match saved results')
        pdf=pymupdf.open(args.pdf)
    checked=0;new_reviews=[];flags=[];routes=[];plans_checked=0
    for pg in doc['pages']:
        page=pdf[pg['pdf_page']-1] if pdf else SimpleNamespace(
            number=pg['pdf_page']-1,rect=SimpleNamespace(height=pg['page_size'][1]))
        for region in pg['selection']['regions']:
            if region.get('kind')!='table':continue
            if pdf and region.get('decision') in {'vlm_candidate','review_required'} and region.get('table_split'):
                matches=[t for t in pg['docling'].get('tables',[]) if t['self_ref'] in region.get('source_refs',[])]
                if len(matches)==1:
                    conflicts=source_cell_rule_conflicts(matches[0].get('data',{}),page)
                    if conflicts:region['table_source_boundary_review']=conflicts
                    parts=[] if (region.get('context_masks') or region.get('separate_text_regions')) else plan_table_split(
                        matches[0].get('data',{}),region['target_bbox'],page,region['table_split'].get('rows_per_part',3))
                    plans_checked+=1
                    old_count=region['table_split'].get('planned_parts',0)
                    if len(parts)!=old_count:
                        routes.append(dict(pdf_page=pg['pdf_page'],region_id=region['region_id'],
                                           previous_parts=old_count,proposed_parts=len(parts),
                                           requires_reextraction=True,conflicts=conflicts))
            v=region.get('vlm',{})
            if not v.get('extraction'):continue
            previous_review=v.get('quality_audit',{}).get('status')=='review_required'
            saved_extraction=json.dumps(v['extraction'],sort_keys=True,ensure_ascii=False)
            context=region_context(pg['docling'],page,region['input_bbox'])
            attach_quality_audit(region,context);checked+=1
            assert json.dumps(v['extraction'],sort_keys=True,ensure_ascii=False)==saved_extraction
            if not previous_review and v['quality_audit']['status']=='review_required':
                new_reviews.append(dict(pdf_page=pg['pdf_page'],region_id=region['region_id']))
            found=[x for x in v['quality_audit']['flags'] if x['code'].startswith(('table_source_','split_cell_'))]
            if found:flags.append(dict(pdf_page=pg['pdf_page'],region_id=region['region_id'],flags=found))
    report=dict(version=VERSION,artifact_type='offline_table_review_not_new_pipeline_run',
                checked_vlm_tables=checked,newly_reviewed_tables=new_reviews,table_flags=flags,
                split_plans_checked=plans_checked,routing_changes=routes,
                routing_note='Saved extractions are retained. Changed routes require a separate pipeline run.',
                inference_calls_this_run=dict(parser=0,docling=0,ocr=0,vlm=0),
                selected_text_unchanged=True,
                limitation='Review flags are not error verdicts. Source and model may both be wrong.')
    doc['saved_table_review']=report
    shutil.copytree(src,out);export(out,doc)
    assert hashes(src)==before,'Input files changed'
    for name,digest in before.items():
        if name.startswith(('responses/','crops/','cache/')):
            assert hashlib.sha256((out/name).read_bytes()).hexdigest()==digest
    old_records=[json.loads(x) for x in (src/'rag_selected.jsonl').read_text(encoding='utf-8').splitlines()]
    new_records=[json.loads(x) for x in (out/'rag_selected.jsonl').read_text(encoding='utf-8').splitlines()]
    get_text=lambda rows:{x['block_id']:x.get('primary_text',x.get('text')) for x in rows}
    assert get_text(old_records)==get_text(new_records),'Selected text changed'
    report.update(inputs_unchanged=True,raw_responses_and_assets_unchanged=True)
    (out/'table_review_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(output=str(out),version=VERSION,checked_vlm_tables=checked,
                         newly_reviewed_tables=new_reviews,routing_changes=routes,
                         model_calls=0,selected_text_unchanged=True,inputs_unchanged=True),ensure_ascii=False,indent=2))
    if pdf:pdf.close()

if __name__=='__main__':main()
