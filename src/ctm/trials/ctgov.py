"""Step 6 (demo mode): live search of ClinicalTrials.gov API v2. No local index, ~0 MB RAM.

Returns the same `Trial` objects the TREC pipeline uses, so `checker.check_trial` works unchanged.
"""
import re
from dataclasses import asdict, dataclass, field

import requests

from ..config import CTGOV_PAGE_SIZE
from ..data import Trial

API = "https://clinicaltrials.gov/api/v2/studies"
FIELDS = ",".join([
    "NCTId", "BriefTitle", "Condition", "BriefSummary", "EligibilityCriteria", "MinimumAge", "MaximumAge",
    "Sex", "OverallStatus", "Phase", "LocationCity", "LocationState", "LocationCountry", "LeadSponsorName",
])


@dataclass
class TrialMeta:
    nct_id: str
    url: str
    status: str
    phases: list[str] = field(default_factory=list)
    min_age: str = ""
    max_age: str = ""
    sex: str = "ALL"
    sponsor: str = ""
    locations: list[str] = field(default_factory=list)
    n_locations: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _filters(age: int | None, sex: str | None) -> str:
    parts = []
    if age is not None:
        parts.append(f"(AREA[MinimumAge]RANGE[MIN, {age} years] OR AREA[MinimumAge]MISSING)")
        parts.append(f"(AREA[MaximumAge]RANGE[{age} years, MAX] OR AREA[MaximumAge]MISSING)")
    if sex in ("male", "female"):
        parts.append(f"(AREA[Sex]ALL OR AREA[Sex]{sex.upper()})")
    return " AND ".join(parts)


def _parse(study: dict) -> tuple[Trial, TrialMeta]:
    p = study.get("protocolSection", {})
    ident = p.get("identificationModule", {})
    elig = p.get("eligibilityModule", {})
    locs = p.get("contactsLocationsModule", {}).get("locations", [])
    nct = ident.get("nctId", "")
    places = []
    for loc in locs:
        place = ", ".join(x for x in (loc.get("city"), loc.get("state") or loc.get("country")) if x)
        if place and place not in places:
            places.append(place)
    trial = Trial(
        doc_id=nct,
        title=ident.get("briefTitle", ""),
        condition=", ".join(p.get("conditionsModule", {}).get("conditions", [])),
        summary=p.get("descriptionModule", {}).get("briefSummary", ""),
        eligibility=elig.get("eligibilityCriteria", ""),
    )
    meta = TrialMeta(
        nct_id=nct, url=f"https://clinicaltrials.gov/study/{nct}",
        status=p.get("statusModule", {}).get("overallStatus", ""),
        phases=p.get("designModule", {}).get("phases", []),
        min_age=elig.get("minimumAge", ""), max_age=elig.get("maximumAge", ""), sex=elig.get("sex", "ALL"),
        sponsor=p.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name", ""),
        locations=places[:5], n_locations=len(places),
    )
    return trial, meta


def search(condition: str, age: int | None = None, sex: str | None = None, recruiting: bool = True,
           page_size: int = CTGOV_PAGE_SIZE, timeout: float = 20) -> list[tuple[Trial, TrialMeta]]:
    params = {"query.cond": condition, "pageSize": page_size, "fields": FIELDS, "format": "json"}
    if recruiting:
        params["filter.overallStatus"] = "RECRUITING"
    adv = _filters(age, sex)
    if adv:
        params["filter.advanced"] = adv
    resp = requests.get(API, params=params, timeout=timeout,
                        headers={"User-Agent": "clinical-intake-agent/0.1 (research demo)"})
    resp.raise_for_status()
    hits = [_parse(s) for s in resp.json().get("studies", [])]
    return sorted(hits, key=lambda h: -_topicality(condition, h[0]))


def _topicality(term: str, trial: Trial) -> int:
    """2 if the term is in the trial's listed conditions, 1 if in the title, else 0.
    query.cond also matches synonyms and secondary conditions, which surfaces off-topic trials."""
    words = [w for w in re.findall(r"[a-z0-9]+", term.lower()) if len(w) > 2]
    cond, title = trial.condition.lower(), trial.title.lower()
    if words and all(w in cond for w in words):
        return 2
    if words and all(w in title for w in words):
        return 1
    return 0
