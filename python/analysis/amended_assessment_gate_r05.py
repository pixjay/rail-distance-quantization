"""Both amended groups require sealed sources and complete unchanged reference gates."""

from pathlib import Path

from bind_amended_reference_r03 import paths as first_paths
from bind_s02_completion_reference_r02 import paths as second_paths
from final_test_r16 import digest, load
from s02_completion_membership_r02 import BASE, check_context
from s02_completion_membership_r02 import require_pair as member_pair


def check_freeze(freeze):
    c, f = check_context()
    if freeze.resolve() != Path(c["core_freeze"]).resolve():
        raise ValueError("Original experiment/model freeze required")
    return f


def pair_paths(base, slot):
    if slot not in ("s01", "s02"):
        raise ValueError("Unknown group")
    p = (first_paths if slot == "s01" else second_paths)(base)
    return dict(qualification=p["native"], video=p["video"], assessment=p["audit"])


def require_pair(base, freeze):
    check_freeze(freeze)
    records = member_pair(base)
    result = []
    for record in records:
        p = (first_paths if record["slot"] == "s01" else second_paths)(base)
        if {x.name for x in p["view"].iterdir()} != {
            r["run"] for r in record["sources"]
        }:
            raise ValueError("Exact eleven-source view required")
        for source in record["sources"]:
            link = p["view"] / source["run"]
            if (
                not link.is_symlink()
                or link.resolve() != Path(source["folder"]).resolve()
            ):
                raise ValueError("Source view changed")
        identities = load(p["audit"] / "binding-identities.json")
        for group in ("source_files_sha256", "derived_files_sha256"):
            for name, h in identities[group].items():
                if digest(Path(name)) != h:
                    raise ValueError("Bound reference changed: " + name)
        if not load(p["audit"] / "result.json")["reference_complete"]:
            raise ValueError("Complete reference gate required")
        result.append(dict(record, session_path=str(p["view"].resolve())))
    return result
