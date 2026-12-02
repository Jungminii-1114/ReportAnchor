"""Source-constrained evidence-group coverage; not LLM answer accuracy or semantic verification."""
import argparse
import csv
import json
from pathlib import Path
import re
import unicodedata

def read(path):
    return [json.loads(l) for l in Path(path).read_text(encoding='utf-8-sig').splitlines() if l.strip()]
def norm(s):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',s).replace('\\n',' ').replace(',','')).casefold()
def accepts(criterion,chunk,doc_id):
    if chunk['doc_id']!=doc_id:return False
    if criterion.get('pdf_pages') and not set(chunk['pdf_pages']).intersection(criterion['pdf_pages']):return False
    text=norm(chunk['search_text'])
    return all(any(norm(option) in text for option in alternatives) for alternatives in criterion['terms'])

def evaluate(root,rubric,k=5):
    root=Path(root);rules={r['query_id']:r for r in rubric['questions']};reports=[];summary=[]
    for file in sorted(root.glob('*/search_results.jsonl')):
        model=file.parent.name;results=read(file);model_rows=[]
        for result in results:
            qid=result['query']['query_id']
            if qid not in rules:continue
            rule=rules[qid];checks=[]
            for criterion in rule['criteria']:
                hits=[{'rank':h['rank'],'chunk_id':h['chunk']['chunk_id'],'pdf_pages':h['chunk']['pdf_pages'],
                       'review_required':h['chunk'].get('review_required'),
                       'role':h['chunk'].get('search_projection',{}).get('role','mixed_v14')}
                      for h in result['hits'][:k] if accepts(criterion,h['chunk'],rule['doc_id'])]
                checks.append({'criterion':criterion['label'],'found':bool(hits),'matching_hits':hits})
            count=sum(c['found'] for c in checks)
            row={'model':model,'query_id':qid,'query':result['query']['query'],
                 'criteria_found':count,'criteria_total':len(checks),'coverage':count/len(checks),
                 'status':'all_reference_groups_found' if count==len(checks) else ('partial' if count else 'not_found'),
                 'evaluation_scope':rule.get('scope','reference_term_groups_not_semantic_correctness'),
                 'checks':checks,'top_hits':[{'rank':h['rank'],'pdf_pages':h['chunk']['pdf_pages'],
                   'chunk_id':h['chunk']['chunk_id'],'text':h['chunk']['search_text'],
                   'review_required':h['chunk'].get('review_required')} for h in result['hits'][:k]]}
            model_rows.append(row);reports.append(row)
        if model_rows:
            summary.append({'model':model,'questions':len(model_rows),
                'all_groups_found':sum(r['status']=='all_reference_groups_found' for r in model_rows),
                'partial':sum(r['status']=='partial' for r in model_rows),
                'not_found':sum(r['status']=='not_found' for r in model_rows),
                'macro_reference_group_coverage':sum(r['coverage'] for r in model_rows)/len(model_rows)})
    if not reports:raise ValueError('모델별 search_results.jsonl을 찾지 못했습니다.')
    output=root/'evidence_evaluation'
    output.mkdir(exist_ok=True)
    (output/'evidence_report.json').write_text(json.dumps({'rubric_version':rubric['version'],
        'warning':'Reference term-group co-occurrence with document/page constraints, not a semantic proof, PDF verification or answer accuracy.',
        'top_k':k,'summary':summary,'questions':reports},ensure_ascii=False,indent=2),encoding='utf-8')
    with (output/'evidence_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    # Readable Markdown intentionally includes full retrieved text, preserving review labels.
    lines=['# 질문별 검색 근거 확인','',
           '예상 근거의 표현·수치가 같은 청크에 있는지 검사한 결과입니다. 실제 PDF 정확도나 LLM 답변 점수가 아닙니다.','']
    for row in reports:
        lines += ['## '+row['model']+' · '+row['query'],'',
                  f"근거 항목: {row['criteria_found']}/{row['criteria_total']} ({row['status']})",'']
        for c in row['checks']:
            ranks=', '.join(str(h['rank']) for h in c['matching_hits'])
            lines.append(f"- {'찾음' if c['found'] else '못 찾음'}: {c['criterion']}"+(f' (검색 순위 {ranks})' if ranks else ''))
        lines.append('')
        for hit in row['top_hits']:
            lines += [f"### {hit['rank']}위 · PDF {hit['pdf_pages']}쪽 · 검토 필요 {hit['review_required']}",'',
                      '```text',hit['text'],'```','']
    (output/'질문별_검색결과.md').write_text('\n'.join(lines),encoding='utf-8')
    return {'output':str(output),'summary':summary}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True)
    p.add_argument('--rubric',default=str(Path(__file__).with_name('embedding_rubric_v15.json')))
    p.add_argument('--top-k',type=int,default=5);a=p.parse_args()
    if a.top_k<1:p.error('top-k >=1')
    r=json.loads(Path(a.rubric).read_text(encoding='utf-8-sig'))
    print(json.dumps(evaluate(a.input,r,a.top_k),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
