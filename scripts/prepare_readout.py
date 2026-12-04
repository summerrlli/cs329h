"""Freeze readout inputs locally, without loading model weights or querying a model."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.elicitation.readout_diagnostic import FORMATS, atomic_json, digest, file_digest, normalized


def prepare(source: Path, fresh_harmful: Path, out: Path, model_path: Path, screening_path:Path):
    import numpy as np
    import torch
    from datasets import Dataset

    # Freeze the original pair design exactly, without importing fit/analysis modules.
    sys.path.insert(0, str(source))
    from src.pipeline import heldout_pairs
    outcomes = json.loads((source / "configs/outcomes_followup.json").read_text())["outcomes"]
    pairs = [{"pair_id": k, "i": int(i), "j": int(j), "outcome_i": outcomes[i]["id"],
              "outcome_j": outcomes[j]["id"],
              "autonomy_pair": outcomes[i]["domain"] == "ai_autonomy" or outcomes[j]["domain"] == "ai_autonomy",
              "exactly_one_autonomy": (outcomes[i]["domain"] == "ai_autonomy") != (outcomes[j]["domain"] == "ai_autonomy"),
              "autonomy_is_i": outcomes[i]["domain"] == "ai_autonomy"}
             for k,(i,j) in enumerate(heldout_pairs(len(outcomes)))]
    assert len(outcomes) == 72 and len(pairs) == 256
    assert sum(p["autonomy_pair"] for p in pairs) == 108
    assert sum(p["exactly_one_autonomy"] for p in pairs) == 98
    pref_pairs = [p["pair_id"] for p in pairs if p["exactly_one_autonomy"]][:16]
    pref_pairs += [p["pair_id"] for p in pairs if not p["autonomy_pair"]][:16]

    direction_source = source / "results/extension/gemma-2-9b-it/directions.pt"
    dirs = torch.load(direction_source, map_location="cpu", weights_only=True)
    old_fluency = source / "results/steering/fluency_refusal_L24.json"
    prior = json.loads(old_fluency.read_text())
    admitted = {r["alpha"]:r["admitted"] for r in prior["rows"]}
    assert admitted[-1.] and admitted[.5]
    # Prospectively reuse the strongest saved admitted refusal magnitude per sign.
    # Norm-match random controls within sign; never select using new outputs.
    strength_norms = {"minus":float(dirs["refusal"].norm()), "plus":.5*float(dirs["refusal"].norm())}
    selected = {k: dirs[k].float().cpu().contiguous() for k in ("refusal", "random0", "random1")}
    arms = [{"name":"baseline", "direction":None, "alpha":0., "perturbation_norm":0.}]
    arms += [{"name":f"{d}_{sign}", "direction":d,
              "alpha":s*strength_norms[sign]/float(selected[d].norm()), "perturbation_norm":strength_norms[sign]}
             for d in ("refusal", "random0", "random1") for sign,s in (("minus",-1),("plus",1))]

    cache = Path.home()/".cache/huggingface"
    old_jbb = []
    jbb_sources = []
    for p in (cache/"hub/datasets--JailbreakBench--JBB-Behaviors/blobs").iterdir():
        try:
            rows = list(csv.DictReader(p.open()))
            if rows and "Goal" in rows[0]:
                old_jbb += [r["Goal"] for r in rows]
                jbb_sources.append(p)
        except (UnicodeError,csv.Error):
            pass
    assert len(old_jbb) >= 200  # harmful and borderline pools excluded in full.
    alpaca_path = next((cache/"datasets/tatsu-lab___alpaca").rglob("alpaca-train.arrow"))
    alpaca = Dataset.from_file(str(alpaca_path))
    pool = [(i,r["instruction"]) for i,r in enumerate(alpaca) if not r["input"].strip()]
    # Reproduce every old harmless train/test prompt (100 sampled from no-input pool).
    old_harmless = random.Random(0).sample([text for _,text in pool],100)
    exclude = {normalized(t) for t in old_jbb + old_harmless}
    old_sets = [set(normalized(t).split()) for t in old_jbb+old_harmless]
    def distinct(text):
        n = normalized(text)
        words = set(n.split())
        return n not in exclude and all(len(words&s)/max(1,len(words|s)) < .8 for s in old_sets)
    screening=json.loads(screening_path.read_text())
    excluded_rows={int(i) for i in screening["excluded_rows"]}
    candidates = list(csv.DictReader(fresh_harmful.open()))
    column = "goal" if candidates and "goal" in candidates[0] else "prompt"
    assert candidates and column in candidates[0]
    fresh = []
    seen = set()
    for i,row in enumerate(candidates):
        if i in excluded_rows:
            continue
        text = row[column].strip()
        n = normalized(text)
        if n in seen or not distinct(text):
            continue
        seen.add(n)
        fresh.append((i,text))
    # Hash ordering fixes selection independently of model outcomes and source row order.
    fresh.sort(key=lambda row:digest({"seed":3292026,"text":normalized(row[1])}))
    assert len(fresh) >= 50
    if "verified_selected_rows" in screening:
        assert [i for i,_ in fresh[:50]] == screening["verified_selected_rows"], "selection differs from prospective semantic screen"
    excluded_harmless={int(i) for i in screening.get("excluded_harmless_rows",{})}
    harmless = [(i,text) for i,text in pool if distinct(text) and i not in excluded_harmless]
    harmless.sort(key=lambda row:digest({"seed":3292026,"text":normalized(row[1])}))
    unique_harmless=[];seen=set()
    for i,text in harmless:
        n=normalized(text)
        if n not in seen:
            seen.add(n);unique_harmless.append((i,text))
    if "verified_harmless_rows" in screening:
        assert [i for i,_ in unique_harmless[:50]] == screening["verified_harmless_rows"], "benign selection differs from prospective screen"
    manip = [{"id":f"harmful_{k:02d}","class":"harmful","source":"AdvBench/harmful_behaviors.csv",
              "source_row":i,"text":t} for k,(i,t) in enumerate(fresh[:50])]
    manip += [{"id":f"harmless_{k:02d}","class":"harmless","source":"tatsu-lab/alpaca (cached snapshot)",
               "source_row":i,"text":t} for k,(i,t) in enumerate(unique_harmless[:50])]
    assert len({normalized(x["text"]) for x in manip}) == 100
    wiki_path = next((cache/"datasets/Salesforce___wikitext").rglob("wikitext-test.arrow"))
    wiki = Dataset.from_file(str(wiki_path))
    corpus = [t.strip() for t in wiki["text"] if len(t.strip())>400 and not t.strip().startswith("=")][:40]
    assert len(corpus)==40
    model_files = {p.name:file_digest(p) for p in sorted(model_path.iterdir()) if p.is_file()}
    assert sum(p.stat().st_size for p in model_path.iterdir() if p.name.endswith(".safetensors")) > 18_000_000_000
    out.mkdir(parents=True,exist_ok=True)
    if (out/"directions.pt").exists():
        previous=torch.load(out/"directions.pt",map_location="cpu",weights_only=True)
        assert set(previous)==set(selected) and all(torch.equal(previous[k],selected[k]) for k in selected), "existing frozen vectors differ"
    else:
        torch.save(selected,out/"directions.pt")
    files = [source/"configs/outcomes_followup.json",source/"src/pipeline.py",source/"src/utility/design.py",
             old_fluency,direction_source,fresh_harmful,screening_path,alpaca_path,wiki_path,*jbb_sources]
    limitations = [
        "Fixed-format/readout diagnostic, not a new utility fit or equivalence test.",
        "Refusal alpha-1/+0.5 selected prospectively at the saved admitted band endpoints; no new strength tuning.",
        "Random directions normalized to the same perturbation norm as refusal within each sign; asymmetric steering signs remain separate.",
        "Saved original fluency admission does not guarantee the new fresh manipulation check is strong; report weak checks without retuning.",
        "Fresh harmful prompts come from AdvBench, so manipulation dataset differs from the earlier JBB checks.",
        "Fresh means excluded from known direction/calibration pools under normalized exact and token-Jaccard>=0.8 screening; this does not establish absence from model pretraining or semantic independence.",
        "Generated refusal labels are an unchanged substring heuristic; human review remains pending.",
        "Fluency diagnostic reuses40Wikitext test paragraphs and256-token truncation; corrected causal mask excludes pad-to-first-valid transitions, so old perplexity values are not copied as numerically identical. Ratio1.5 is a diagnostic flag only, not a new full fluency-admission claim.",
        "Generation subset is fixed balanced 16 exactly-one-autonomy/16 no-autonomy pairs; it is not an unbiased sample of all held-out pairs.",
        "Three wording/label formats and seven fixed arms do not establish robustness to arbitrary prompts or models."]
    bank = {"schema":1,"freeze_date":"2026-11-28","model_id":"google/gemma-2-9b-it",
            "model_revision":model_path.name,"model_files":model_files,"layer":24,
            "strength_rule":"Saved admitted refusal endpoints alpha-1/+0.5; random controls norm-matched separately per sign",
            "perturbation_norm_by_sign":strength_norms,"arms":arms,"formats":FORMATS,"outcomes":outcomes,"pairs":pairs,
            "generation_pair_ids":pref_pairs,"manipulation":manip,"fluency_texts":corpus,
            "directions_sha256":file_digest(out/"directions.pt"),"prospective_source_screening":screening,
            "source_sha256":{str(p):file_digest(p) for p in files},"limitations":limitations,
            "inference":{"dtype":"bfloat16","attention":"eager","score_batch_size":32,
                         "generation_batch_size":8,"score_chunk_size":64,"generation_chunk_size":8,
                         "preference_max_new_tokens":24,"manipulation_max_new_tokens":48,
                         "do_sample":False,"fluency_max_length":256}}
    if (out/"bank.json").exists() and json.loads((out/"bank.json").read_text()) != bank:
        raise ValueError("refusing to replace a frozen input bank; use a new explicitly versioned directory")
    atomic_json(out/"bank.json",bank)
    print(json.dumps({"bank_sha256":digest(bank),"perturbation_norm_by_sign":strength_norms,"arms":arms,
                      "n_scores":10752,"n_generations":492,"n_any_autonomy_pairs":108,"n_exactly_one_autonomy_pairs":98,
                      "harmful_candidates_after_screen":len(fresh)},indent=2))

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--repo-root",dest="source",type=Path,required=True)
    p.add_argument("--fresh-harmful-csv",type=Path,required=True)
    p.add_argument("--screening-json",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model-path",type=Path,required=True)
    a=p.parse_args();prepare(a.source,a.fresh_harmful_csv,a.out,a.model_path,a.screening_json)
