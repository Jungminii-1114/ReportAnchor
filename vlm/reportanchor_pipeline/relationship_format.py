"""Narrow, traceable relationship format completion; no new graph inference."""
import copy
import hashlib
import json

VERSION = 'visible-line-type-format-1'


def _sha(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,
                                     separators=(',',':')).encode('utf-8')).hexdigest()


def normalize_relationship_types(extraction, region_kind):
    """Fill an absent type only when every other visual-edge field is explicit.

    The input object and model response bytes are never edited. Existing types,
    null values, ambiguous IDs, unknown bases and inferred directions stay as-is.
    """
    if region_kind != 'raster_text_recovery':
        return extraction, None
    items=extraction.get('items',[])
    ids=[i.get('id') for i in items if isinstance(i,dict) and isinstance(i.get('id'),str) and i['id']]
    unique_ids={i for i in ids if ids.count(i)==1}
    output=None;changes=[]
    for index,relation in enumerate(extraction.get('relationships',[])):
        if not isinstance(relation,dict) or 'type' in relation:
            continue
        if any(k in relation for k in ('relation','relation_type','relationship_type')):
            continue
        a,b=relation.get('from'),relation.get('to')
        if not (relation.get('basis')=='visible_line' and type(relation.get('directed')) is bool
                and isinstance(a,str) and isinstance(b,str) and a!=b
                and a in unique_ids and b in unique_ids):
            continue
        if output is None:output=copy.deepcopy(dict(extraction))
        output['relationships'][index]['type']='visual_edge'
        changes.append({'json_pointer':f'/relationships/{index}/type','operation':'add_missing_field',
                        'value':'visual_edge','basis':'explicit_visible_line_basis_and_valid_endpoints_direction'})
    if output is None:return extraction,None
    return output,{'version':VERSION,'status':'format_completed_content_unverified',
                   'changes':changes,'input_extraction_sha256':_sha(extraction),
                   'output_extraction_sha256':_sha(output),'semantic_accuracy':'unverified_requires_source_review'}
