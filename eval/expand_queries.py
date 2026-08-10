"""Generate an expanded labeled query set from corpus content.

Each query is defined by keyword patterns; truth spans are discovered by scanning
EVERY transcript/caption doc in the corpus (so no true instance goes unlabeled),
merging adjacent matches, and padding. Output is reviewed by hand before use —
this discovers candidates, it does not bless them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

PAD_S = 12.0
MERGE_GAP_S = 45.0

# (query, type, [regex patterns], modalities-to-scan)
SPECS = [
    # --- transcript-anchored ---
    ("someone says they can't breathe", "easy", [r"can'?t breathe"], ("transcript",)),
    ("driver says he bought the car from his mom", "easy", [r"bought this car from", r"from my mom"], ("transcript",)),
    ("officer asks if someone is an organ donor", "easy", [r"organ donor"], ("transcript", "caption")),
    ("someone asks to speak with the police chief", "easy", [r"speak to the (police )?chief", r"call the sheriff and the chief"], ("transcript", "caption")),
    ("someone mentions working as a teacher", "easy", [r"\bteacher\b", r"\bschool teacher\b"], ("transcript", "caption")),
    ("officer mentions a theft at a tire shop", "easy", [r"tire shop"], ("transcript",)),
    ("radio discussion about a burglary investigation", "easy", [r"burglar"], ("transcript", "caption")),
    ("officer says the driver had been drinking wine", "easy", [r"drinking wine"], ("transcript", "caption")),
    ("mention of livestock or horses in a trailer", "easy", [r"livestock", r"horses? in the trailer"], ("transcript", "caption")),
    ("someone jokes about the K-9 officer", "easy", [r"k-?9"], ("transcript", "caption")),
    ("someone complains the handcuffs are heavy or uncomfortable", "easy", [r"cuffs are pretty hefty", r"cuffs.{0,20}(tight|heavy|hurt)"], ("transcript",)),
    ("a person in custody asks for a lawyer", "hard", [r"(want|need|get|asks? for|call).{0,15}(a |my |her |his )?(lawyer|attorney)"], ("transcript", "caption")),
    ("officer reads a statement of rights about chemical tests", "hard", [r"statement of rights", r"implied consent"], ("transcript", "caption")),
    ("someone counting out loud during a balance test", "hard", [r"1001, 1002", r"one thousand one", r"count(ing)? out loud"], ("transcript", "caption")),
    # --- visual / caption-anchored ---
    ("an officer riding a bicycle", "hard", [r"bicycle", r"\bbike\b"], ("caption",)),
    ("a man wearing a Mickey Mouse hoodie", "hard", [r"mickey mouse"], ("caption",)),
    ("an overturned vehicle", "hard", [r"overturned"], ("caption",)),
    ("people wearing costumes", "hard", [r"costume"], ("caption",)),
    ("an officer in a high-visibility vest", "hard", [r"high-?visibility"], ("caption",)),
    ("a fire engine at the scene", "hard", [r"fire engine", r"fire truck"], ("caption",)),
    ("a man in a striped shirt", "hard", [r"striped shirt"], ("caption",)),
    ("a vehicle with visible collision damage", "hard", [r"front-end damage", r"missing (rear )?bumper", r"collision damage", r"crash(ed)? (car|vehicle|sedan|suv)"], ("caption",)),
    ("an officer taking photographs at a scene", "hard", [r"(takes|taking) .{0,20}(pictures|photos|photographs)"], ("caption",)),
    ("officers wearing gloves handling evidence", "hard", [r"(blue |latex )?gloves.{0,40}evidence", r"evidence.{0,40}gloves"], ("caption",)),
    ("a person being placed into the back of a patrol car", "hard", [r"(placed|puts?|loading) .{0,30}(into|in) the (back|rear) of (a|the|his|her) (police|patrol)"], ("caption",)),
    ("a person in a jail cell", "hard", [r"jail cell", r"holding cell"], ("caption",)),
    ("a breath testing machine", "hard", [r"intoximeter", r"breathalyzer machine", r"breath test(ing)? (machine|instrument|device)"], ("caption", "transcript")),
    ("a white horse", "hard", [r"white horse"], ("caption",)),
    ("someone sitting on the floor of a police station", "hard", [r"(sits|sitting) on the floor"], ("caption",)),
    ("officers knocking on an apartment door", "hard", [r"knock(s|ing)? on the door", r"knock and announce"], ("caption",)),
    ("a woman in a purple shirt performing a sobriety test", "hard", [r"purple (t-)?shirt.{0,80}(sobriety|test)", r"(sobriety|test).{0,80}purple"], ("caption",)),
    ("an ambulance at the scene", "hard", [r"ambulance"], ("caption",)),
    # --- cross-modal / multi-hop ---
    ("an interview about a fight at a youth football game", "hard", [r"football.{0,60}(fight|altercation)", r"(fight|altercation).{0,60}football"], ("caption",)),
    ("a suspect being escorted into a hospital", "hard", [r"escort.{0,40}hospital", r"hospital.{0,40}(entrance|emergency)"], ("caption",)),
    ("a female officer searching a female suspect", "hard", [r"female officer.{0,60}search"], ("caption",)),
    ("a man being detained who claims to be law enforcement", "hard", [r"(claims?|claiming|mentions?|says).{0,30}(to be |he is |that he is )?(law enforcement|a cop|police officer)"], ("caption",)),
    ("discussion about towing a vehicle", "hard", [r"\btow(ed|ing)?\b"], ("transcript", "caption")),
    ("an animal being rescued or released from danger", "hard", [r"animal rescue", r"(horses?|animals?).{0,50}(rescue|release|free|unload)"], ("caption",)),
    # --- no-answer candidates (patterns used to VERIFY absence) ---
    ("a police helicopter overhead", "no_answer", [r"helicopter"], ("transcript", "caption")),
    ("someone riding a skateboard", "no_answer", [r"skateboard"], ("transcript", "caption")),
    ("an officer administering Narcan to an overdose victim", "no_answer", [r"narcan", r"naloxone", r"overdose"], ("transcript", "caption")),
    ("a train or railroad crossing", "no_answer", [r"\btrain\b", r"railroad"], ("transcript", "caption")),
    ("a school bus", "no_answer", [r"school bus"], ("transcript", "caption")),
    ("a water rescue", "no_answer", [r"(river|lake|pool|drown|swimming)"], ("transcript", "caption")),
]


def main():
    docs = []
    for line in open("data/docs.jsonl"):
        d = json.loads(line)
        if d["modality"] in ("transcript", "caption"):
            docs.append(d)

    out = []
    for query, qtype, patterns, modalities in SPECS:
        rx = [re.compile(p, re.IGNORECASE) for p in patterns]
        matches = []
        for d in docs:
            if d["modality"] not in modalities:
                continue
            text = d["text"] + " " + str(d.get("extra", {}))
            if any(r.search(text) for r in rx):
                matches.append(d)
        spans = merge(matches)
        entry = {"query": query, "type": qtype, "truth": [
            {"video": v, "start": round(max(0, s - PAD_S)), "end": round(e + PAD_S)}
            for v, s, e in spans]}
        if qtype == "no_answer":
            if spans:  # pattern hit something -> NOT a valid no-answer query; flag loudly
                entry["REVIEW_pattern_hits"] = [
                    f"{v} {int(s // 60)}:{int(s % 60):02d}" for v, s, e in spans]
            entry["truth"] = []
        out.append(entry)
        n = len(spans)
        flag = " *** REVIEW: no_answer has hits ***" if (qtype == "no_answer" and n) else ""
        print(f"{n:3d} spans | {qtype:9s} | {query}{flag}")

    Path("eval/queries-extended.yaml").write_text(
        yaml.dump({"queries": out}, sort_keys=False, allow_unicode=True, width=100))
    print(f"\nwrote eval/queries-extended.yaml ({len(out)} queries)")


def merge(matches):
    by_video = {}
    for d in matches:
        by_video.setdefault(d["video_id"], []).append((d["t_start"], d["t_end"]))
    spans = []
    for video, ss in by_video.items():
        ss.sort()
        cur_s, cur_e = ss[0]
        for s, e in ss[1:]:
            if s - cur_e <= MERGE_GAP_S:
                cur_e = max(cur_e, e)
            else:
                spans.append((video, cur_s, cur_e))
                cur_s, cur_e = s, e
        spans.append((video, cur_s, cur_e))
    return spans


if __name__ == "__main__":
    main()
