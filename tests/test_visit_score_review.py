from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from _internal.visit_score_review import score_fields, ESSDAI, COMPONENTS, add_score_review
from test_visit_review import fixtures, action
from resolve_visit_review import resolve


def test_score_rules():
    assert score_fields({ESSDAI:5})["status"]=="POP1"
    assert score_fields({ESSDAI:4, COMPONENTS[0]:7, COMPONENTS[1]:7})["status"]=="Missing ESSPRI"
    assert score_fields({ESSDAI:"2 | 3", **dict.fromkeys(COMPONENTS,7)})["status"]=="Missing ESSDAI"
    assert score_fields({ESSDAI:0, **dict.fromkeys(COMPONENTS,5)})["status"]=="POP2"
    assert score_fields({ESSDAI:0, **dict.fromkeys(COMPONENTS,0)})["status"]=="POP3"


def test_active_group_replacement_requires_full_membership():
    reg,original,review=fixtures()
    review["decisions"]=[action("merge",["R002"],["R001"],"R001",clinical=True)]
    c,old,_=resolve(review,reg,[original],[],[])
    review["decisions"]=[action("merge",["R003"],["R001"],"R001",clinical=True)]
    with pytest.raises(ValueError):resolve(review,reg,[original],c,old)
    review["decisions"][0]["replace_existing"]=True
    with pytest.raises(ValueError,match="partial active group"):resolve(review,reg,[original],c,old)
    review["decisions"][0]["rows"]=["R002","R003"]
    c,new,_=resolve(review,reg,[original],c,old)
    assert len(new)==1 and len(new[0]["rows"])==3 and len(old[0]["rows"])==2


def test_exclusion_cannot_be_replaced():
    reg,original,review=fixtures()
    review["decisions"]=[action("exclude_from_clinical",["R001"],clinical=False)]
    c,old,_=resolve(review,reg,[original],[],[])
    review["decisions"]=[action("merge",["R002"],["R001"],"R001",clinical=True)|{"replace_existing":True}]
    with pytest.raises(ValueError,match="protected exclusion"):resolve(review,reg,[original],c,old)


def test_score_payload_separates_raw_and_canonical():
    payload={"patients":[{"id":"P001","patient_id":"X","longitudinal":True,"events":[
        dict(id="R001",episode="E001",anchor="2020-01-01",clinical=True,interval="A"),
        dict(id="R002",episode="E002",anchor="2020-01-08",clinical=False,interval="B")]}],"counts":{}}
    rows=[dict(patient="P001",record=f"R{i:03}",raw_id=str(i),canonical_episode_id=f"EP{i}") for i in (1,2)]
    source=pd.DataFrame([{"row_id_raw":"1",ESSDAI:2},{"row_id_raw":"2",**dict.fromkeys(COMPONENTS,7)}])
    final=pd.DataFrame([dict(patient_id="X",clinical_episode_id="EP1",clinical_anchor_date="2020-01-01",clinical_visit=True,**{ESSDAI:2}),
                        dict(patient_id="X",clinical_episode_id="EP2",clinical_anchor_date="2020-01-08",clinical_visit=False,**dict.fromkeys(COMPONENTS,7))])
    spine=pd.DataFrame([dict(patient_id="X",clinical_episode_id="EP1",is_clinical_baseline=True)])
    add_score_review(payload,source,final,spine,rows)
    p=payload["patients"][0]
    assert payload["counts"]["unclassifiable_baseline"]==1
    assert p["score_review"]["candidates"]==[dict(id="E002",delta=7)]
    assert p["score_review"]["episodes"][1]["clinical"] is False
    assert p["events"][0]["scores"][0]=="2.0"
