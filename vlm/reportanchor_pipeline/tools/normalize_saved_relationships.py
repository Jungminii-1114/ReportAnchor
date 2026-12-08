"""Complete eligible relationship types in a new saved-result copy; no model calls."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from relationship_format import normalize_relationship_types
from run_pipeline import vlm_result_fields,attach_quality_audit,region_context,export,coverage


def hashes(root):
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*')) if p.is_file()}


def normalize_saved(source,output):
    source=Path(source).resolve();output=Path(output).resolve()
    if output==source or source in output.parents or output in source.parents or output.exists():
        raise ValueError('Use a new output folder outside the input folder')
    before=hashes(source)
    result=json.loads((source/'document_result.json').read_text(encoding='utf-8-sig'))
    if not result.get('document',{}).get('sha256'):raise ValueError('Source identity missing')
    changed=[]
    for page in result['pages']:
        proxy=SimpleNamespace(number=page['pdf_page']-1,rect=SimpleNamespace(height=page['page_size'][1]))
        for region in page.get('selection',{}).get('regions',[]):
            vlm=region.get('vlm',{});extraction=vlm.get('extraction')
            if vlm.get('status')!='schema_valid_content_unverified' or not extraction:continue
            _,audit=normalize_relationship_types(extraction,region['kind'])
            if not audit:continue
            vlm.update(vlm_result_fields(region,extraction))
            context=region_context(page.get('docling',{}),proxy,region['input_bbox'])
            masks=region.get('separate_text_regions',[])+region.get('context_masks',[])
            context=[item for item in context if not any(coverage(item['bbox_pdf_pt'],m['bbox'])>.5 for m in masks)]
            attach_quality_audit(region,context)
            changed.append({'pdf_page':page['pdf_page'],'region_id':region['region_id'],
                            'changes':audit['changes'],'raw_response_path':vlm.get('raw_response_path')})
    report={'version':'saved-relationship-type-completion-1','artifact_type':'offline_postprocessing_not_new_pipeline_run',
            'changed_regions':changed,'completed_fields':sum(len(r['changes']) for r in changed),
            'inference_calls_this_run':{'parser':0,'docling':0,'ocr':0,'vlm':0},
            'semantic_accuracy':'unverified_requires_source_review'}
    result.setdefault('postprocessing',[]).append(report)
    shutil.copytree(source,output)
    export(output,result)
    after=hashes(source)
    if before!=after:raise RuntimeError('Input changed during normalization')
    raw_files=[name for name in before if name.startswith('responses/')]
    if any(hashlib.sha256((output/name).read_bytes()).hexdigest()!=before[name] for name in raw_files):
        raise RuntimeError('Raw model responses changed')
    report.update(inputs_unchanged=True,raw_model_responses_byte_identical=True,raw_response_files=len(raw_files))
    (output/'relationship_normalization_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',required=True,type=Path);ap.add_argument('--output',required=True,type=Path)
    args=ap.parse_args()
    print(json.dumps(normalize_saved(args.input,args.output),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
