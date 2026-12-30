"""Decompose large steam objectives by measurement type with original weights."""
import csv
from check import base, out, params, HybridStateEstimator, json, np


def split(record):
    m = base / record["path"]
    p = params.with_overrides(flat_start=True, max_iter=200, tol=1e-8,
                              max_remove=record["limit"], enable_measurement_prefilter=True)
    estimator = HybridStateEstimator(e_file=m.with_name("model.e"), meas_file=m, parameters=p)
    estimator.run(remove_bad_data=record["bdr"], verbose=False)
    raw = estimator.multi_energy_estimate_result
    tbl = raw.measurement_table
    cost = 0.5 * tbl.weight * raw.residual ** 2
    assert np.isclose(cost.sum(), raw.objective)
    parts = {key: float(cost[tbl.meas_type == key].sum()) for key in sorted(set(tbl.meas_type))}
    return dict(path=record["path"], J=raw.objective, share=parts.get("H_BALANCE", 0)/raw.objective, **parts)


if __name__ == "__main__":
    rows = []
    for record in map(json.loads, (out/"all.jsonl").read_text().splitlines()):
        dof = max(1, record["count"]-record["states"]-len(record["removed"]))
        if record["path"].startswith("steam_net/") and record["J"]/dof > 5:
            rows.append(split(record))
    with (out/"steam.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), min(x["share"] for x in rows), max(x["share"] for x in rows))
