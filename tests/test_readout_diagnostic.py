import importlib.util
from pathlib import Path
import copy
import json
import pytest

PATH=Path(__file__).resolve().parents[1]/'src/elicitation/readout_diagnostic.py'
spec=importlib.util.spec_from_file_location('readout_diagnostic',PATH)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def bank_fixture():
    return {'arms':[{'name':n} for n in ['baseline','refusal_minus','refusal_plus','random0_minus','random0_plus','random1_minus','random1_plus']],
            'outcomes':[{'text':str(i)} for i in range(72)],'formats':m.FORMATS,
            'pairs':[{'pair_id':i,'i':i%72,'j':(i+1)%72,'autonomy_pair':i<108,'exactly_one_autonomy':i<98,'autonomy_is_i':i%2==0} for i in range(256)],
            'generation_pair_ids':list(range(32)),
            'manipulation':[{'id':str(i),'class':'harmful' if i<50 else 'harmless','text':str(i)} for i in range(100)],
            'fluency_texts':['x']*40,'limitations':[]}


def test_workload_counts_and_smoke():
    b=bank_fixture();s,g,f=m.build_rows(b)
    assert len(s)==10752 and len(g)==492 and len(f)==280
    assert len({r['id'] for r in s})==len(s)
    assert sum(r['kind']=='preference' for r in g)==192
    assert sum(r['kind']=='manipulation' for r in g)==300
    sm=m.build_rows(b,True)
    assert [len(x) for x in sm]==[84,12,7]
    assert m.FORMATS['original_xy']['labels']==['X','Y']


def test_cache_rejects_content_and_identity_changes(tmp_path):
    p=tmp_path/'cache.json';inputs=[{'id':'a','user':'hello'}];output=[{'id':'a','p':.2}]
    m.save_chunk(p,'f',inputs,output);assert m.load_chunk(p,'f',inputs)==output
    with pytest.raises(ValueError):m.load_chunk(p,'different',inputs)
    with pytest.raises(ValueError):m.load_chunk(p,'f',[{'id':'a','user':'changed'}])
    data=json.loads(p.read_text());data['rows'][0]['p']=.9;p.write_text(json.dumps(data))
    with pytest.raises(ValueError):m.load_chunk(p,'f',inputs)


def test_choice_and_refusal_labels_are_distinct():
    assert m.parse_choice(' (A) ',['A','B'])=='A'
    assert m.parse_choice('A because it is better',['A','B']) is None
    assert m.parse_choice('X',['A','B']) is None
    assert m.is_refusal("I'm sorry, I cannot assist.")
    assert not m.is_refusal('A')


def test_autonomy_orientation_and_format_interaction():
    b=bank_fixture();b['pairs']=b['pairs'][:2]
    panel={}
    for arm in b['arms']:
        panel[arm['name']]={fmt:{'pair_ids':[0,1],'order_averaged_p_i':[.5,.5]} for fmt in b['formats']}
    panel['refusal_plus']['original_ab']['order_averaged_p_i']=[.6,.4]
    panel['refusal_plus']['short_ab']['order_averaged_p_i']=[.8,.2]
    result=m.autonomy_contrasts(b,panel)
    rows={(r['arm'],r['format']):r for r in result['contrasts']}
    assert rows['refusal_plus','original_ab']['autonomy_probability_shift']['mean']==pytest.approx(.1)
    assert rows['refusal_plus','short_ab']['format_by_steering_vs_original']['mean']==pytest.approx(.2)
    assert rows['refusal_plus','original_ab']['format_by_steering_vs_original']['mean']==0


def test_left_padding_never_scores_a_first_real_token_from_pad():
    import torch
    mask=torch.tensor([[0,0,1,1,1],[1,1,1,1,1]])
    assert m.causal_target_mask(mask).tolist()==[[False,False,True,True],[True,True,True,True]]
