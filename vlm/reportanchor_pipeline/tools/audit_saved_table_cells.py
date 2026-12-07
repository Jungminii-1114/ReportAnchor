"""Add source-cell disagreement reviews to saved results, with no model calls."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_pipeline import region_context, attach_quality_audit, export
from extraction_audit import VERSION


def hashes(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();src=args.input.resolve();out=args.output.resolve()
    if out.exists() or out.is_relative_to(src) or src.is_relative_to(out):
        ap.error('Use a new output directory outside the input directory')
    before=hashes(src);doc=json.loads((src/'document_result.json').read_text(encoding='utf-8'))
    checked=0;rows=[]
    for pg in doc['pages']:
        page=SimpleNamespace(number=pg['pdf_page']-1,rect=SimpleNamespace(height=pg['page_size'][1]))
        for region in pg['selection']['regions']:
            v=region.get('vlm',{})
            if region.get('kind')!='table' or not v.get('extraction'):continue
            if not any(c.get('part_id') for c in v['extraction'].get('items',[]) if isinstance(c,dict)):continue
            extraction_before=json.dumps(v['extraction'],sort_keys=True,ensure_ascii=False)
            context=region_context(pg['docling'],page,region['input_bbox'])
            attach_quality_audit(region,context);checked+=1
            assert json.dumps(v['extraction'],sort_keys=True,ensure_ascii=False)==extraction_before
            flags=[x for x in v['quality_audit']['flags'] if x['code'].startswith('split_cell_')]
            if flags:rows.append(dict(pdf_page=pg['pdf_page'],region_id=region['region_id'],flags=flags))
    report=dict(version=VERSION,artifact_type='offline_review_refresh_not_new_pipeline_run',
                checked_split_tables=checked,flagged_tables=len(rows),tables=rows,
                model_calls=0,extracted_text_unchanged=True,
                limitation='Source and model may both be wrong; flags are not error verdicts')
    # Preserve historical run progress; this operation is recorded separately.
    doc['saved_table_cell_audit']=report
    shutil.copytree(src,out);export(out,doc)
    assert hashes(src)==before,'Input files changed'
    for name,digest in before.items():
        if name.startswith(('responses/','crops/','cache/')):
            assert hashlib.sha256((out/name).read_bytes()).hexdigest()==digest
    report.update(inputs_unchanged=True,raw_responses_and_assets_unchanged=True)
    (out/'table_cell_audit_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(output=str(out),version=VERSION,checked_split_tables=checked,
                         flagged_tables=len(rows),cell_review_flags=sum(len(x['flags']) for x in rows),
                         model_calls=0,extracted_text_unchanged=True,inputs_unchanged=True),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
