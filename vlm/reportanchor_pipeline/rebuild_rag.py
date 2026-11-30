"""Regenerate retrieval files from saved extraction results; no inference calls."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

from run_pipeline import page_records
from rag_selection import VERSION


def rebuild(source,output):
    source=Path(source).resolve()
    source=source/'document_result.json' if source.is_dir() else source
    result=json.loads(source.read_text(encoding='utf-8-sig'))
    doc=result['document']
    if not doc.get('sha256') or not doc.get('doc_id'):
        raise ValueError('Source document identity missing')
    output=Path(output).resolve()
    if output==source.parent or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError('Use a new empty output folder; original extraction files are preserved')
    records=[]
    for entry in sorted(result['pages'],key=lambda e:e['pdf_page']):
        for record in page_records(entry,doc['doc_id'],doc['sha256']):
            record['source_output_root']=str(source.parent)
            records.append(record)
    selected=[r for r in records if r['rag_eligible']]
    for record in selected:
        if not record.get('text','').strip() or not record.get('bbox'):
            raise ValueError('Selected record missing text or source coordinates')
    output.mkdir(parents=True,exist_ok=True)
    for name,items in [('rag_candidates.jsonl',records),('rag_selected.jsonl',selected)]:
        tmp=output/(name+'.tmp')
        with tmp.open('w',encoding='utf-8') as f:
            for record in items:
                f.write(json.dumps(record,ensure_ascii=False)+'\n')
        tmp.replace(output/name)
    indexed={r['pdf_page'] for r in selected}
    gaps=[{'pdf_page':r['pdf_page'],'block_id':r['block_id'],
           'bbox':r['bbox'],'decision':r.get('decision'),
           'reason':'No readable saved extraction; source image review or reprocessing needed.'}
          for r in records if r['rag_selection_reason']=='no_readable_text_for_region']
    report={'rag_policy_version':VERSION,'document':doc,
        'source_result':str(source),
        'source_result_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'input_processed_pages':len(result['pages']),
        'candidate_records':len(records),'selected_records':len(selected),
        'selected_with_review':sum(r['review_required'] for r in selected),
        'selected_without_specific_review_flag':sum(not r['review_required'] for r in selected),
        'excluded_records':len(records)-len(selected),
        'selection_reasons':dict(collections.Counter(r['rag_selection_reason'] for r in records)),
        'pages_with_selected_text':sorted(indexed),
        'pages_without_selected_text':[e['pdf_page'] for e in result['pages'] if e['pdf_page'] not in indexed],
        'regions_without_readable_text':gaps,
        'inference_calls_this_run':{'parser':0,'docling':0,'ocr':0,'vlm':0},
        'semantic_accuracy':'unverified_for_all_records',
        'answer_integration_required':'Pass review_required, review_reasons, source_alternatives and answer_policy to the answering step. Metadata alone does not enforce model behavior.'}
    (output/'rag_selection_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,required=True,help='Existing output folder or document_result.json')
    ap.add_argument('--output',type=Path,required=True,help='New folder for retrieval files only')
    args=ap.parse_args()
    try:
        report=rebuild(args.input,args.output)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        ap.exit(1,str(exc)+'\n')
    print(json.dumps({'output':str(args.output.resolve()),
        'selected_records':report['selected_records'],
        'selected_with_review':report['selected_with_review'],
        'pages_without_selected_text':report['pages_without_selected_text'],
        'regions_without_readable_text':len(report['regions_without_readable_text']),
        'inference_calls_this_run':report['inference_calls_this_run']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
