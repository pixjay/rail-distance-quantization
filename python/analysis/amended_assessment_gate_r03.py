"""Pair/seal/reference binding for the unchanged final scoring arithmetic."""

from pathlib import Path

from bind_amended_reference_r03 import paths as amended_paths
from final_test_r16 import check_freeze as core_freeze
from final_test_r16 import digest, load
from final_test_r16 import pair_paths as original_paths
from restartable_parked_membership import BASE, DEFAULT_CONTEXT, check_context
from restartable_parked_membership import require_pair as member_pair

BINDING = BASE / "r16-amended-assessment-binding-r01.json"


def check_freeze(freeze):
    c, f = check_context()
    if freeze.resolve() != Path(c["core_freeze"]).resolve():
        raise ValueError("Original model/metric freeze required")
    frozen = core_freeze(freeze)
    binding = load(BINDING)
    if binding["purpose"] != "prospective-amended-assessment-binding" or binding[
        "membership_sha256"
    ] != digest(DEFAULT_CONTEXT):
        raise ValueError("Fixed amended assessment binding required")
    for name, h in binding["files"].items():
        if digest(Path(name)) != h:
            raise ValueError("Assessment source/reference changed: " + name)
    identities = load(amended_paths(base=BASE)["audit"] / "binding-identities.json")
    for group in ("source_files_sha256", "derived_files_sha256"):
        for name, h in identities[group].items():
            if digest(Path(name)) != h:
                raise ValueError("Bound reference changed: " + name)
    return frozen


def pair_paths(base, slot):
    if slot == "s02":
        return original_paths(base, slot)
    if slot != "s01":
        raise ValueError("Unknown group")
    p = amended_paths(base)
    return dict(qualification=p["native"], video=p["video"], assessment=p["audit"])


def require_pair(base, freeze):
    check_freeze(freeze)
    records = member_pair(base)
    first = records[0]
    view = amended_paths(base)["view"]
    if {p.name for p in view.iterdir()} != {r["run"] for r in first["sources"]}:
        raise ValueError("Exact eleven-source view required")
    for row in first["sources"]:
        link = view / row["run"]
        if not link.is_symlink() or link.resolve() != Path(row["folder"]).resolve():
            raise ValueError("Source view changed")
    first = dict(first, session_path=str(view.resolve()))
    return [first, records[1]]
