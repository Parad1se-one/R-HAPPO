"""Build the offline research showcase from versioned numerical evidence.

No network, simulator, paper PDF, or browser is needed. Run with --check in CI.
All selections and derived statistics are exported alongside their source hashes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html as html_tools
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from html.parser import HTMLParser

import yaml

ROOT = Path(__file__).resolve().parents[1]


def number(value):
    if value == "":
        return None
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    try:
        result = float(value)
    except ValueError:
        return value
    if not math.isfinite(result):
        raise ValueError(f"Non-finite source value: {value}")
    return result


class Sources:
    def __init__(self, root):
        self.root, self.files = root, {}

    def read(self, path):
        raw = (self.root / path).read_bytes()
        self.files[path] = {"path": path, "sha256": hashlib.sha256(raw).hexdigest(),
                            "bytes": len(raw)}
        return raw.decode("utf-8")

    def csv(self, path):
        rows = [{k: number(v) for k, v in row.items()}
                for row in csv.DictReader(self.read(path).splitlines())]
        self.files[path]["rows"] = len(rows)
        return rows


def chart_row(row, name):
    return {"name": name, "iqm": row["iqm"],
            "ci": [row.get("ci_low", row.get("iqm_ci_low")),
                   row.get("ci_high", row.get("iqm_ci_high"))],
            "n": row.get("n_seeds", row.get("n_runs", row.get("n")))}


def build_evidence(root=ROOT):
    s = Sources(root)
    citation = yaml.safe_load(s.read("CITATION.cff"))
    groups = {}

    def csvs(group, *paths):
        groups.setdefault(group, {"sources": []})["sources"].extend(paths)
        return [s.csv(path) for path in paths]

    primary, poi, paired, per_seed = csvs("primary",
        "data/primary_smac27m/iqm_summary.csv",
        "data/primary_smac27m/probability_of_improvement.csv",
        "data/primary_smac27m/paired_differences.csv", "data/primary_smac27m/per_seed.csv")
    protocol_path = "data/primary_smac27m/analysis_protocol.json"
    groups["primary"].update(rows=[chart_row(r, {"happo": "HAPPO", "rhappo": "R-HAPPO"}[r["method"]]) for r in primary],
        poi=poi[0], paired=paired, per_seed=per_seed,
        protocol=json.loads(s.read(protocol_path)))
    groups["primary"]["sources"].append(protocol_path)

    order, order_poi = csvs("order", "data/matched_order_smac27m/iqm_summary.csv",
        "data/matched_order_smac27m/probability_of_improvement.csv")
    labels = {"happo_random_all": "HAPPO · 自由顺序", "happo_random_topo": "HAPPO · 拓扑顺序",
              "rhappo_random_topo": "R-HAPPO · 拓扑顺序"}
    groups["order"].update(rows=[chart_row(r, labels[r["variant"]]) for r in order], contrasts=order_poi)

    evaluation, eval_poi, a2po, a2po_poi = csvs("composition",
        "data/evaluation_protocol/iqm_summary.csv", "data/evaluation_protocol/probability_of_improvement.csv",
        "data/smac_a2po/smac27m_a2po_vs_r_a2po_official_completed_iqm_summary.csv",
        "data/smac_a2po/smac27m_a2po_vs_r_a2po_official_current_probability_of_improvement.csv")
    clip = [chart_row(r, {"clip_happo_shuffle": "clip-HAPPO", "r_clip_happo_shuffle": "R-clip-HAPPO"}[r["method"]])
            for r in evaluation if r["group"] == "smac_27m_clip"]
    groups["composition"].update(clip=clip, a2po=[chart_row(r, "R-A2PO" if r["variant"].startswith("r_") else "A2PO") for r in a2po],
        clip_poi=[r for r in eval_poi if r["group"] == "smac_27m_clip"][0], a2po_poi=a2po_poi[0])

    shapes, = csvs("graph", "data/extended/graph_shapes/reproduced_table6.csv")
    names = {"3x9_balanced": "平衡树", "3x9_deep": "深链", "3x9_wide": "宽星形"}
    graph_rows, presets = [], {}
    for row in shapes:
        path = f"rhappo/configs/dags/smac_27m_vs_30m_{row['variant']}.yaml"
        graph = yaml.safe_load(s.read(path))
        groups["graph"]["sources"].append(path)
        parents = defaultdict(list)
        for a, b in graph["edges"]:
            parents[b].append(a)
        def ancestors(node):
            result = set()
            for parent in parents[node]:
                result.add(parent)
                result.update(ancestors(parent))
            return result
        def depth(node):
            return max((depth(p) + 1 for p in parents[node]), default=0)
        n = graph["n_agents"]
        graph_rows.append(dict(chart_row(row, names[row["variant"]]),
            depth=max(depth(i) for i in range(n)), retained=sum(len(ancestors(i)) for i in range(n)),
            full=n*(n-1)//2, graph_path=path))
        if row["variant"] == "3x9_balanced":
            presets["tree"] = {"edges": [edge for edge in graph["edges"] if max(edge) < 9], "source": path}
    groups["graph"]["rows"] = graph_rows

    other = []
    for task, stem, budget in [("3s5z_vs_3s6z", "smac3s5z_vs_3s6z", 10000000), ("mmm2", "smacMMM2", 20000000)]:
        summary, p = csvs("smac", f"data/smac_{task}/{stem}_happo_vs_rhappo_current_summary.csv",
                          f"data/smac_{task}/{stem}_happo_vs_rhappo_current_probability_of_improvement.csv")
        other.append({"task": "MMM2" if task == "mmm2" else task, "budget": budget,
            "rows": [chart_row(r, "R-HAPPO" if r["variant"].startswith("rhappo") else "HAPPO") for r in summary], "poi": p[0]})
    groups["smac"]["sources"].extend(["data/evaluation_protocol/iqm_summary.csv", "data/evaluation_protocol/probability_of_improvement.csv"])
    other.insert(0, {"task": "3s5z", "budget": 10000000,
        "rows": [chart_row(r, "R-HAPPO" if r["method"].startswith("rhappo") else "HAPPO") for r in evaluation if r["group"] == "smac_3s5z_main"],
        "poi": [r for r in eval_poi if r["group"] == "smac_3s5z_main"][0]})
    groups["smac"]["tasks"] = other

    continuous, ant = csvs("mujoco", "data/continuous_control_endpoint_summary.csv", "data/traces/ant_compression_diagnostics_iqm.csv")
    groups["mujoco"].update(tasks=[{"task": name, "rows": [chart_row(r, "R-HAPPO" if r["variant"] == "rhappo" else "HAPPO")
        for r in continuous if r["task"] == key]} for key, name in [("ant_return", "Ant"), ("walker2d_main", "Walker2d"), ("halfcheetah_sanity", "HalfCheetah")]], ant=ant)
    identity = "provenance/environment_identity.json"
    groups["mujoco"]["environment_identity"] = json.loads(s.read(identity))
    groups["mujoco"]["sources"].append(identity)

    endpoints, diagnostics = csvs("e1", "data/extended/mainmap_masks/paired_training_endpoints.csv",
                                "data/extended/mainmap_masks/per_seed_checkpoint_diagnostics.csv")
    e1_protocol_path = "provenance/protocols/E1_SHOWCASE_PROTOCOL.json"
    e1_protocol = json.loads(s.read(e1_protocol_path))
    e1_additional = [e1_protocol_path, e1_protocol["graph_reference"], *e1_protocol["code_references"]]
    for path in e1_additional:
        s.read(path)
    groups["e1"]["sources"].extend(e1_additional)
    stages = []
    for target in sorted({r["target"] for r in diagnostics}):
        rows = [r for r in diagnostics if r["target"] == target and r["scope"] == "all_agents"]
        assert all(r["n_actors"] == e1_protocol["n_actors"] for r in rows)
        stages.append({"step": target, "n": len(rows), "scope": "all_agents", "n_actors": e1_protocol["n_actors"], **{key: statistics.median(r[key] for r in rows) for key in
            ["full_to_semantic_covariance_ratio", "full_to_random_covariance_ratio", "full_ess_fraction",
             "semantic_ess_fraction", "random_ess_fraction", "semantic_relative_mean_gap", "random_relative_mean_gap"]},
            "semantic_paired_rms_relative": statistics.median(math.sqrt(r["semantic_paired_gap_covariance"]/e1_protocol["independent_buffers"])/r["full_mean_gradient_norm"] for r in rows)})
    groups["e1"].update(endpoints=endpoints, diagnostics=diagnostics, stages=stages,
        means={arm: statistics.mean(r[arm] for r in endpoints) for arm in ["full", "semantic", "random"]},
        seeds=[r["seed"] for r in endpoints], buffers=e1_protocol["independent_buffers"], random_masks=e1_protocol["random_masks_per_actor"], retained=next(r["retained"] for r in graph_rows if r["name"] == "平衡树"), full=351,
        display_protocol=e1_protocol,
        scope="Exploratory three paired seeds (11–13), 10M per arm; per-seed median of last ten evaluation wins, then arithmetic mean over three seeds. Diagnostics from successful Semantic checkpoints; stage summaries are seed medians in the all-27-actor scope of buffer-mean actor-gradient covariance/ESS. Sample-mean gaps and paired RMS sampling errors have comparable magnitude; population mean shift remains unresolved.")

    wins, fixed = csvs("grf", "data/extended/football/win_evaluations.csv", "data/extended/football/corrected_endpoints.csv")
    grid = defaultdict(list)
    for row in wins:
        grid[(row["arm"], row["step"])].append(row["win_rate"])
    curves, arms = {}, []
    for arm, name in [("happo_shuffle", "HAPPO"), ("rhappo_shuffle", "R-HAPPO"), ("mappo", "MAPPO")]:
        curve = [{"step": step, "mean": statistics.mean(values)} for (a, step), values in sorted(grid.items()) if a == arm]
        assert len(curve) == 48 and all(len(v) == 5 for (a, _), v in grid.items() if a == arm)
        endpoints = [r for r in fixed if r["arm"] == arm and r["metric"] == "win"]
        peak = max(curve, key=lambda r: r["mean"])
        arms.append({"name": name, "arm": arm, "peak": peak, "endpoint_mean": statistics.mean(r["endpoint"] for r in endpoints),
                     "endpoints": endpoints})
        curves[arm] = curve
    config_path = "data/extended/football/scientific_configurations.json"
    football_configs = json.loads(s.read(config_path))
    groups["grf"]["sources"].append(config_path)
    scenario = football_configs[0]["scenario"]
    assert len(football_configs) == 15
    assert all(c["scenario"] == scenario for c in football_configs)
    groups["grf"].update(arms=arms, curves=curves, n_seeds=5, requested_steps=5000000, actual_steps=5004800,
        scenario=scenario, scientific_configurations=football_configs,
        scope="Exploratory benchmark_academy_counterattack_hard with ten controlled left players; native win rate; peak is maximum of five-seed means on 48 common evaluation steps. Fixed endpoint is per-seed median of last ten common evaluations, then arithmetic mean across seeds.")

    for family in ["gap_factorial", "gap_stress"]:
        cells, = csvs("gap", f"data/extended/{family}/factorial_cells.csv")
        groups["gap"][family] = cells
    groups["gap"].update(scope="Three-agent two-step controlled game; each of 24 cells per family has 128 outer fits. Exact joint/GAE × clipping off/on × fresh/reused data; MSE reference is the same fitted cell Full population surrogate gradient.",
        metric="conditional_gradient_gap_norm = mean over fits of norm of exact conditional restricted-minus-Full gradient; observed_mean_gap_norm = mean over fits of norm of sample-mean gap; reused-data covariance is null.",
        scale_labels={"gap_factorial": {"0": "0×", "1": "1×", "4": "4×"}, "gap_stress": {"0": "RMS 0", "1": "RMS 0.1", "4": "RMS 0.4"}})

    coparent, coparent_exact, error_pairs, audit = csvs("structure", "data/extended/coparent/paired_comparisons.csv",
        "data/extended/coparent/exact_source_summary.csv", "data/extended/graph_errors/paired_results.csv", "data/extended/graph_errors/all_graph_audit.csv")
    groups["structure"].update(coparent=[r for r in coparent if r["metric"] == "endpoint"],
        safe_full_gradient_gap=max(r["max_abs_safe_full_gradient"] for r in coparent_exact),
        ancestor_full_gradient_gap=max(r["max_abs_actor1_ancestor_full_gradient"] for r in coparent_exact),
        graph_errors=[r for r in error_pairs if r["cohort"] == "new20"],
        enumeration={"rows": len(audit), "graphs": len({r["graph_id"] for r in audit}),
                     "true_edge_supergraphs": len({r["graph_id"] for r in audit if r["contains_true_edges"] == "True"})},
        scope="Four-agent controlled learning: coparent 3 couplings × 3 arms × 10 seeds × 200K, with contrasts named dag_safe-minus-ancestor and dag_safe-minus-full; graph errors 7 arms × 20 new paired seeds, measured at 200K and 1M. E5R return differences reference the correct supplied graph; intervals are stored paired-bootstrap CIs. The 64-graph enumeration is a separate exact audit.")

    for key in ["scripts/build_demo.py", "demo/src/index.html", "demo/src/style.css", "demo/src/app.js", "demo/src/en.json"]:
        s.read(key)
    return {"schema_version": 1, "date": "2026-12-05", "version": citation["version"],
        "method": "R-HAPPO", "full_name": "Rooted-Forest Heterogeneous-Agent Proximal Policy Optimization",
        "publication": "AAAI 2027 Main Technical Track — accepted", "paper_title": citation["preferred-citation"]["title"],
        "groups": groups, "presets": presets, "sources": sorted(s.files.values(), key=lambda r: r["path"])}


HAN = re.compile(r"[\u4e00-\u9fff]")
JS_STRING = re.compile(r"'(?:\\.|[^'\\])*'")


def english_text(value, catalog):
    if value == "中文":
        return value  # The language selector names each language in its own script.
    if HAN.search(value):
        if value not in catalog["text"]:
            raise ValueError(f"Missing English translation: {value!r}")
        return catalog["text"][value]
    return value.translate(str.maketrans({"，": ", ", "。": ".", "；": "; ", "：": ": ", "、": ", "}))


class EnglishTemplate(HTMLParser):
    """Translate only text and human-facing attributes, retaining template markup."""
    def __init__(self, catalog):
        super().__init__(convert_charrefs=True)
        self.catalog, self.parts = catalog, []

    def handle_decl(self, decl):
        self.parts.append(f"<!{decl}>")

    def handle_comment(self, data):
        self.parts.append(f"<!--{data}-->")

    def handle_starttag(self, tag, attrs):
        raw = self.get_starttag_text()
        for key, value in attrs:
            if value and HAN.search(value):
                translated = html_tools.escape(english_text(value, self.catalog), quote=True)
                raw = raw.replace('"' + value + '"', '"' + translated + '"')
                raw = raw.replace("'" + value + "'", "'" + translated + "'")
        if tag == "html":
            raw = raw.replace('lang="zh-CN"', 'lang="en"')
        self.parts.append(raw)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        self.parts.append(f"</{tag}>")

    def handle_data(self, data):
        self.parts.append(html_tools.escape(english_text(data, self.catalog), quote=False))


def english_app(source, catalog):
    """Compile single-quoted JavaScript/CSS UI strings with a strict catalog."""
    def translate(match):
        value = match.group()[1:-1]
        translated = english_text(value, catalog)
        return json.dumps(translated, ensure_ascii=False) if translated != value else match.group()
    return JS_STRING.sub(translate, source)


def rendered_files(root=ROOT):
    evidence = json.dumps(build_evidence(root), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    catalog = json.loads((root / "demo/src/en.json").read_text())
    template = (root / "demo/src/index.html").read_text()
    app = (root / "demo/src/app.js").read_text()
    css = (root / "demo/src/style.css").read_text()
    parser = EnglishTemplate(catalog)
    parser.feed(template)
    parser.close()
    outputs = {"demo/evidence.json": evidence}
    for locale, page, code in [("zh", template, app), ("en", "".join(parser.parts), english_app(app, catalog))]:
        for key, value in {"STYLE": english_app(css, catalog) if locale == "en" else css, "APP": code,
                           "LOCALE": json.dumps({"labels": catalog["display_labels"] if locale == "en" else {}}, ensure_ascii=False),
                           "EVIDENCE": evidence.replace("</", "<\\/")}.items():
            page = page.replace("@@" + key + "@@", value)
        if "@@" in page:
            raise ValueError("Unresolved demo template marker")
        outputs["demo/index.en.html" if locale == "en" else "demo/index.html"] = page
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, content in rendered_files().items():
        path = ROOT / name
        if args.check:
            if not path.exists() or path.read_text() != content:
                raise SystemExit(f"Stale demo output: {name}; run python scripts/build_demo.py")
        else:
            path.write_text(content)
    print("PASS: bilingual offline demo is current" if args.check else "Built Chinese/English HTML and demo/evidence.json")


if __name__ == "__main__":
    main()
