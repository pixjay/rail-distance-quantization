"""Export frozen training-only Float32 dense replay, without device access."""

import argparse
import shutil
from pathlib import Path

import numpy as np
from phase02_models import mlp_predict, transform
from phase02_train_r02 import load, read, save, sha


def replay_indices(rows):
    groups = {
        name: []
        for name in ["stationary-pre", "stationary-post", "step01", "step02", "step03"]
    }
    for i, r in enumerate(rows):
        if r["split"] != "training" or r["supervision_eligible"] != "True":
            continue
        for name in groups:
            if r["run"].startswith(name):
                groups[name].append(i)
    result = []
    for name, indices in groups.items():
        if len(indices) < 24:
            raise ValueError("At least 24 training rows per frozen group required")
        result.extend(
            indices[int(i)] for i in np.linspace(0, len(indices) - 1, 24).astype(int)
        )
    if len(set(result)) != 120:
        raise ValueError("Distinct replay rows required")
    return result


def literal(value):
    value = np.float32(value)
    if not np.isfinite(value):
        raise ValueError("Finite C++ literal required")
    return format(float(value), ".9e") + "f"


def array(name, x):
    x = np.asarray(x, np.float32)
    return (
        "static const float "
        + name
        + "["
        + str(x.size)
        + "] = {"
        + ",".join(literal(v) for v in x.ravel())
        + "};\n"
    )


def export(dataset, comparison, out):
    out.mkdir(exist_ok=False)
    checkpoint = comparison / "mlp-7-checkpoint.npz"
    paths = [dataset / "windows.csv", dataset / "features.npy", checkpoint]
    inputs = {str(p): sha(p) for p in paths}
    save(out / "input-hashes-before-export.json", inputs)
    rows = read(dataset / "windows.csv")
    indices = replay_indices(rows)
    x = np.load(dataset / "features.npy", allow_pickle=False)[indices]
    with np.load(checkpoint, allow_pickle=False) as z:
        parameters = [z["p" + str(i)] for i in range(6)]
        mean = z["feature_mean"]
        scale = z["feature_scale"]
    expected = mlp_predict(parameters, transform(x, mean, scale))
    header = (
        "#pragma once\n"
        + "".join(array("p" + str(i), v) for i, v in enumerate(parameters))
        + array("feature_mean", mean)
        + array("feature_scale", scale)
    )
    (out / "model.h").write_text(header)
    (out / "replay.h").write_text(
        "#pragma once\n"
        + array("replay_features", x)
        + array("expected_speed", expected)
    )
    shutil.copy2(
        Path(__file__).with_name("phase02_dense_core.h"), out / "phase02_dense_core.h"
    )
    shutil.copy2(Path(__file__), out / Path(__file__).name)
    plan = Path(
        "tests/results/quantization-distance-pilot-r00/phase-03/experiment-freeze-r02.md"
    )
    shutil.copy2(plan, out / plan.name)
    (out / "replay.cpp").write_text(
        """#include <cstdio>
#include <cmath>
#include "model.h"
#include "replay.h"
#include "phase02_dense_core.h"
int main() {
  float maximum=0; int failures=0;
  for(int i=0;i<120;i++) {
    float result=dense_speed(replay_features+52*i);
    float difference=std::fabs(result-expected_speed[i]);
    if(!std::isfinite(result) || difference>0.0001f+0.0001f*std::fabs(expected_speed[i])) failures++;
    if(difference>maximum) maximum=difference;
    std::printf("%d,%.9g,%.9g,%.9g\\n",i,result,expected_speed[i],difference);
  }
  std::fprintf(stderr,"rows=120 failures=%d maximum_difference_m_s=%.9g\\n",failures,maximum);
  return failures ? 1:0;
}
"""
    )
    save(
        out / "replay-membership.json",
        dict(
            indices=indices,
            rows=[rows[i] for i in indices],
            training_only=True,
            features=52,
            expected_model="mlp-7",
            normalization_in_cpp=True,
            tolerance=dict(absolute_m_s=0.0001, relative=0.0001),
            device_executed=False,
        ),
    )
    assert all(sha(p) == h for p, h in inputs.items())
    save(
        out / "checksums.json",
        {
            p.name: sha(p)
            for p in out.iterdir()
            if p.is_file() and p.name != "checksums.json"
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("comparison", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    export(a.dataset.resolve(), a.comparison.resolve(), a.output.resolve())
