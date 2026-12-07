"""Export the five fixed r07 replay references into an isolated non-actuating sketch."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from phase02_export_core import array, literal
from phase02_models import mlp_predict, transform
from phase02_qat import forward, quantized_weight
from phase03_r07_data import digest, load, save, verify_hashes
from phase03_r07_quantization import check_freeze


def export(freeze, ptq, qat, out):
    frozen, root = check_freeze(freeze)
    data = root / frozen["data_directory"]
    reference = root / frozen["checkpoint"]
    inputs = {str(freeze): digest(freeze), str(__file__): digest(Path(__file__))}
    for directory in (ptq, qat):
        if load(directory / "identity-before-computation.json")[
            "freeze_sha256"
        ] != digest(freeze):
            raise ValueError("Matching r07 calibration/checkpoints required")
        hashes = {
            str(directory / name): sha
            for name, sha in load(directory / "checksums.json").items()
        }
        verify_hashes(hashes)
        inputs.update(hashes)
    membership = load(data / "replay-membership.json")
    members = load(data / "training-membership.json")
    indices = membership["indices"]
    if not membership["training_only"] or len(set(indices)) != 120:
        raise ValueError("Frozen120-row training replay required")
    with np.load(data / "training.npz") as z:
        x = z["features"][indices]
    with np.load(reference) as z:
        mean, scale = z["feature_mean"], z["feature_scale"]
    specs = [("Float32", reference, 32, 32, None)]
    selected = load(qat / "summary.json")["selected"]
    for wb, ab in ((8, 8), (4, 4)):
        name = f"W{wb}A{ab}"
        specs.append(
            ("PTQ-" + name, reference, wb, ab, load(ptq / (name + "-results.json")))
        )
        chosen = selected[name]
        specs.append(
            (
                "QAT-" + name,
                qat / (chosen["candidate"] + "-checkpoint.npz"),
                wb,
                ab,
                chosen,
            )
        )
    out.mkdir(parents=True, exist_ok=False)
    save(out / "inputs-before-export.json", inputs)
    sketch = out / "c3_model_replay"
    sketch.mkdir()
    assets = "#pragma once\n"
    models = []
    expected = []
    registry = []
    for number, (name, checkpoint, wb, ab, metadata) in enumerate(specs):
        with np.load(checkpoint) as z:
            p = [z["p" + str(i)] for i in range(6)]
            np.testing.assert_array_equal(mean, z["feature_mean"])
            np.testing.assert_array_equal(scale, z["feature_scale"])
        ranges = metadata["ranges"] if metadata else [0, 0]
        scales = metadata["weight_scales"] if metadata else [None, None]
        speed = (
            forward(p, transform(x, mean, scale), wb, ab, scales, ranges)[0]
            if metadata
            else mlp_predict(p, transform(x, mean, scale))
        )
        expected.append(speed)
        for i in range(6):
            values = quantized_weight(p[i], wb, scales[i // 2]) if i in (0, 2) else p[i]
            assets += array(f"m{number}p{i}", values)
        activation_scales = [v / (2**ab - 1) if ab != 32 else 0 for v in ranges]
        models.append(
            '{"'
            + name
            + '",'
            + ",".join(f"m{number}p{i}" for i in range(6))
            + ","
            + str(ab)
            + ",{"
            + ",".join(literal(v) for v in ranges)
            + "},{"
            + ",".join(literal(v) for v in activation_scales)
            + "}}"
        )
        registry.append(
            dict(
                model=name,
                revision="r07",
                source_checkpoint=str(checkpoint.relative_to(root)),
                checkpoint_sha256=digest(checkpoint),
                weight_bits=wb,
                activation_bits=ab,
                candidate=metadata.get("candidate") if metadata else "r06-seed-23",
                ranges=ranges,
                weight_scales=scales,
                storage="Dequantized Float32 arrays",
                arithmetic="Float32",
                head="Float32",
                device_executed=False,
            )
        )
    asset_id = (
        "r07-"
        + hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:24]
    )
    expected = np.stack(expected)
    assets += (
        array("featureMean", mean)
        + array("featureScale", scale)
        + array("replayFeatures", x)
        + array("expectedSpeed", expected)
    )
    assets += (
        "static const replay::Model models[] = {"
        + ",".join(models)
        + "};\nstatic const unsigned kModelCount=5;\n"
    )
    assets += 'static const char replayAssetId[]="' + asset_id + '";\n'
    (sketch / "ReplayAssets.h").write_text(assets)
    source = Path(__file__).resolve().parent.parent / "firmware/c3_model_replay"
    for name in ("ReplayCore.h", "c3_model_replay.ino"):
        shutil.copy2(source / name, sketch / name)
    host = r"""#include <cstdio>
#include <cmath>
#include <cassert>
#include "c3_model_replay/ReplayCore.h"
#include "c3_model_replay/ReplayAssets.h"
int main() {
 assert(replay::quantize(.5f,2,3,1)==0);
 assert(replay::quantize(1.5f,2,3,1)==2);
 assert(replay::quantize(9,2,3,1)==3);
 unsigned failures=0;float maximum=0;
 for(unsigned m=0;m<kModelCount;m++) for(unsigned i=0;i<120;i++) {
  float result=replay::predict(models[m],replayFeatures+52*i,featureMean,featureScale);
  float expected=expectedSpeed[m*120+i],difference=std::fabs(result-expected);
  if(!std::isfinite(result) || difference>.0001f+.0001f*std::fabs(expected)) failures++;
  if(difference>maximum) maximum=difference;
  std::printf("%s,%u,%.9g,%.9g,%.9g\n",models[m].id,i,result,expected,difference);
 }
 std::fprintf(stderr,"rows=600 failures=%u max_difference_m_s=%.9g\n",failures,maximum);
 return failures ? 1:0;
}
"""
    (out / "host.cpp").write_text(host)
    np.savez(out / "host-replay-expected.npz", features=x, expected_speed_m_s=expected)
    save(
        out / "models-and-replay.json",
        dict(
            revision="r07",
            asset_id=asset_id,
            models=registry,
            rows=120,
            row_indices=indices,
            row_members=[members[i] for i in indices],
            training_only=True,
            tolerance=dict(absolute_m_s=0.0001, relative=0.0001),
            warmup_passes=5,
            measured_passes=10,
            device_executed=False,
            radio_disabled=True,
            ir_pin=3,
            ir_driven_low=True,
            final_test=False,
        ),
    )
    shutil.copy2(__file__, out / "export-source.py")
    check_freeze(freeze)
    verify_hashes(inputs)
    save(
        out / "checksums.json",
        {
            str(p.relative_to(out)): digest(p)
            for p in out.rglob("*")
            if p.is_file() and p.name != "checksums.json"
        },
    )
    print("Exported", asset_id, "with600 expected speeds; no device commands.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "ptq", "qat", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    export(*(getattr(args, k).resolve() for k in ("freeze", "ptq", "qat", "out")))
