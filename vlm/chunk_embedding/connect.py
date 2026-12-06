"""Bridge saved ReportAnchor retrieval records to JM blocks/chunks, without inference."""
import argparse
import collections
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import sys

VERSION='reportanchor-jm-bridge-1'
JM_COMMIT='8dd51e054ae2bfe52ebe6d368bb26f04cfaffe1f'
SNAPSHOT_SHA256='d3ccd1deb01cf89d901642b7ae5d63f31f527a4ef0ec25ca0f7237c1b1210c7d'
REVIEW_POLICY='cite_with_uncertainty_do_not_resolve_conflicts'


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def write_jsonl(path,items):
    Path(path).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in items),encoding='utf-8')


def save(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot_hash(path):
    """Pin source content while tolerating Git's Windows CRLF checkout."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def load_jm(jm_root=None):
    path=Path(jm_root).resolve()/'rag_data.py' if jm_root else Path(__file__).with_name('rag_data_snapshot.py')
    if not jm_root and snapshot_hash(path)!=SNAPSHOT_SHA256:
        raise ValueError('Bundled JM snapshot changed; restore it from the delivered ZIP')
    spec=importlib.util.spec_from_file_location('_reportanchor_jm_chunker',path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    for name in ('load_document','build_chunks','validate_chunks','ChunkingConfig'):
        if not hasattr(module,name):
            raise ValueError('Unsupported JM module: missing '+name)
    return module,path


def valid_box(box):
    return (isinstance(box,list) and len(box)==4 and
            all(type(v) in (float,int) and math.isfinite(v) for v in box) and
            box[0]<box[2] and box[1]<box[3])


def locator(page,box):
    return {'type':'pdf_page_bbox','pdf_page':page,'bbox':list(box),
            'units':'pt','coordinate_space':'pymupdf_unrotated_page'}


def chunk_review_context(chunk,source_lookup):
    """Resolve full review/structured inputs before the future answer-node adapter.

    JM's existing EvidenceItem/SourceSpan contracts do not yet forward these
    extra fields automatically. A caller must explicitly use this helper.
    """
    sources=[source_lookup[key] for key in chunk['source_record_ids']]
    return {'chunk_id':chunk['chunk_id'],'review_required':chunk['review_required'],
            'answer_policy':chunk['answer_policy'],
            'source_records':sources,'source_locators':chunk['source_locators'],
            'verification_status':'unverified'}


def connect(input_dir,output_dir,*,jm_root=None,max_chars=1000,overlap_chars=120):
    root=Path(input_dir).resolve();output=Path(output_dir).resolve()
    inputs=root/'rag_selected.jsonl';summary=root/'rag_selection_report.json'
    report=json.loads(summary.read_text(encoding='utf-8-sig'))
    doc=report['document'];docid=doc['doc_id'];sha=doc['sha256'];count=doc['page_count']
    if not re.fullmatch(r'[0-9a-f]{64}',sha) or type(count) is not int or count<1:
        raise ValueError('Invalid source document identity/page count')
    records=read_jsonl(inputs)
    if not records:
        raise ValueError('No selected retrieval records')
    if report.get('selected_records')!=len(records):
        raise ValueError('Selected record count differs from the selection report')
    if output==root or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError('Use a new empty output directory; original files are preserved')
    ids=set();blocks=[];by_page=collections.defaultdict(list);indices=collections.Counter()
    for record in sorted(records,key=lambda r:r['pdf_page']):
        page=record['pdf_page'];key=record['block_id'];text=record.get('text')
        if (record.get('doc_id')!=docid or record.get('version_sha256')!=sha or
                type(page) is not int or not 1<=page<=count or not key or key in ids or
                record.get('rag_eligible') is not True or not isinstance(text,str) or not text.strip()):
            raise ValueError('Invalid/mixed/duplicate selected record: '+str(key))
        if record.get('verification_status')!='unverified' or type(record.get('review_required')) is not bool:
            raise ValueError('Expected v12 unverified record with explicit review state: '+key)
        if record.get('coordinate_system')!='pymupdf_unrotated_page_pt' or not valid_box(record.get('bbox')):
            raise ValueError('Unsupported or invalid source coordinates: '+key)
        ids.add(key)
        components=[{'source_block_id':key,'role':'primary','source_locator':locator(page,record['bbox'])}]
        # Review text can contain alternatives covering a larger area than its
        # primary extraction. Use an enclosing region, and keep each exact box.
        if record['review_required']:
            for alternative in record.get('source_alternatives',[]):
                if alternative.get('pdf_page')!=page or not valid_box(alternative.get('bbox')):
                    raise ValueError('Invalid alternative source location: '+key)
                components.append({'source_block_id':alternative['block_id'],'role':'alternative',
                                   'source_locator':locator(page,alternative['bbox'])})
        boxes=[c['source_locator']['bbox'] for c in components]
        enclosing=[min(b[0] for b in boxes),min(b[1] for b in boxes),
                   max(b[2] for b in boxes),max(b[3] for b in boxes)]
        block={'doc_id':docid,'version_sha256':sha,'block_id':key,'pdf_page':page,
            'block_index':indices[page],'kind':record.get('kind','text'),'text':text,
            'source_locator':locator(page,enclosing),'source_components':components,
            'extraction_method':record['extraction_method'],'verification_status':'unverified',
            'review_required':record['review_required'],
            'review_reasons':copy.deepcopy(record.get('review_reasons',[])),
            'answer_policy':record['answer_policy'],
            'source_record_ref':{'file':'source_records.jsonl','block_id':key},
            'text_origin':'prepared_extraction_record_not_a_verbatim_pdf_quote',
            'locator_precision':'enclosing_extraction_region_not_character_coordinates'}
        indices[page]+=1;blocks.append(block);by_page[page].append(text)
    pages=[]
    for page in range(1,count+1):
        text='\n'.join(by_page[page])
        pages.append({'doc_id':docid,'version_sha256':sha,'pdf_page':page,'text':text,
                      'char_count':len(text.strip()),'text_origin':'selected_extraction_records'})
    jm,jm_file=load_jm(jm_root)
    config=jm.ChunkingConfig(max_chars,overlap_chars)
    chunker_hash=snapshot_hash(jm_file)
    manifest={'doc_id':docid,'version_sha256':sha,'page_count':count,
        'document_title':Path(doc.get('file_name',docid)).stem,'title_verified_by_human':False,
        'source_url':None,'metadata':{'parser':VERSION,'parser_version':VERSION,
        'upstream_jm_commit':JM_COMMIT if jm_root is None else None,
        'chunker_source_sha256':chunker_hash,'semantic_accuracy':'unverified',
        'source_text_origin':'selected_extraction_records_including_review_wrappers'}}
    output.mkdir(parents=True,exist_ok=True)
    save(output/'manifest.json',manifest);write_jsonl(output/'pages.jsonl',pages)
    write_jsonl(output/'blocks.jsonl',blocks)
    shutil.copyfile(inputs,output/'source_records.jsonl')
    document=jm.load_document(output)
    chunks=jm.build_chunks(document,config)
    validation=jm.validate_chunks(document,chunks,config)
    block_lookup={b['block_id']:b for b in blocks};source_lookup={r['block_id']:r for r in records}
    for chunk in chunks:
        linked=[block_lookup[key] for key in chunk['source_block_ids']]
        review=any(b['review_required'] for b in linked)
        chunk.update(bridge_version=VERSION,review_required=review,
            answer_policy=REVIEW_POLICY if review else 'use_as_unverified_source_with_citation',
            source_record_ids=[b['block_id'] for b in linked],
            source_records_file='source_records.jsonl',
            block_reviews=[{'block_id':b['block_id'],'review_required':b['review_required'],
                           'review_reasons':b['review_reasons'],'answer_policy':b['answer_policy']} for b in linked],
            source_locators=[component for b in linked for component in b['source_components']],
            structured_source_refs=[{'file':'source_records.jsonl','block_id':b['block_id']}
                for b in linked if source_lookup[b['block_id']].get('structured_data') or
                (source_lookup[b['block_id']].get('vlm') or {}).get('extraction')],
            text_origin='prepared_extraction_record_not_a_verbatim_pdf_quote')
        resolved=chunk_review_context(chunk,source_lookup)
        if resolved['review_required']!=any(r['review_required'] for r in resolved['source_records']):
            raise ValueError('Review metadata lost during chunking')
    # Extra metadata must not change JM's source offsets, text, or chunk identity.
    jm.validate_chunks(document,chunks,config)
    write_jsonl(output/'chunks.jsonl',chunks)
    final={'bridge_version':VERSION,'document':doc,'input':str(root),'output':str(output),
        'input_selected_sha256':file_hash(inputs),'copied_source_sha256':file_hash(output/'source_records.jsonl'),
        'jm_commit':JM_COMMIT if jm_root is None else None,'jm_chunker_sha256':chunker_hash,
        'source_records':len(records),'blocks':len(blocks),'pages':count,'chunks':len(chunks),
        'review_source_records':sum(r['review_required'] for r in records),
        'review_chunks':sum(c['review_required'] for c in chunks),
        'pages_without_selected_text':[p for p in range(1,count+1) if not by_page[p]],
        'validation':validation,'review_metadata_preserved':True,'full_source_records_preserved':True,
        'structured_data_handling':'Full table/diagram and alternative data retained by source record reference; character chunking does not establish semantic row boundaries.',
        'answer_node_status':'Not connected: existing JM answer nodes must explicitly forward this review context.',
        'model_calls':0,'embeddings_created':False}
    save(output/'bridge_report.json',final)
    return final


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,required=True,help='v12 retrieval output directory')
    ap.add_argument('--output',type=Path,required=True,help='New empty JM dataset directory')
    ap.add_argument('--jm-root',type=Path,help='Optional JM checkout containing rag_data.py; defaults to bundled pinned JM code')
    ap.add_argument('--max-chars',type=int,default=1000)
    ap.add_argument('--overlap-chars',type=int,default=120)
    args=ap.parse_args()
    try:
        report=connect(args.input,args.output,jm_root=args.jm_root,
                       max_chars=args.max_chars,overlap_chars=args.overlap_chars)
    except (OSError,ValueError,KeyError,TypeError,ImportError) as exc:
        ap.exit(1,str(exc)+'\n')
    print(json.dumps({k:report[k] for k in ('output','blocks','chunks','review_chunks',
        'review_metadata_preserved','full_source_records_preserved','model_calls','embeddings_created')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
