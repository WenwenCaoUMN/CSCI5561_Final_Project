"""Cross-check the current 6144-D figures, tables, and exported workbook values."""

import csv
import json
from pathlib import Path
import posixpath
import statistics
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from feature_schema import digest_file


ROOT = Path(__file__).resolve().parent
SIM = ROOT / "outputs" / "video_similarity_20261218"
EDIT = ROOT / "outputs" / "edit_sensitivity_20261218"
DEG = ROOT / "outputs" / "degradation_sensitivity_20261220"
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def close(actual, expected):
    if not np.isclose(float(actual), float(expected), atol=1e-12, rtol=0):
        raise ValueError(f"Values differ: {actual} versus {expected}")


def column(index):
    label = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        label = chr(65 + remainder) + label
    return label


def check_box_statistics(row, values):
    assert len(values) == int(row["n"]) == 6
    assert int(row["embedding_dimension"]) == 6144
    ordered = sorted(values)
    q1, q3 = ordered[1], ordered[4]
    iqr = q3 - q1
    inside = [value for value in ordered if q1 - 1.5*iqr <= value <= q3 + 1.5*iqr]
    expected = dict(mean_delta=statistics.mean(values), sd=statistics.stdev(values),
                    minimum=ordered[0], lower_whisker=min(inside), q1=q1,
                    median=statistics.median(values), q3=q3, upper_whisker=max(inside),
                    maximum=ordered[-1], outliers=len(values)-len(inside))
    for name, value in expected.items():
        close(row[name], value)


def workbook_cells(path):
    with zipfile.ZipFile(path) as archive:
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = ["".join(item.itertext()) for item in
                       ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("s:si", NS)]
        rels = {item.attrib["Id"]: item.attrib["Target"] for item in
                ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))}
        sheets = {}
        for sheet in ET.fromstring(archive.read("xl/workbook.xml")).findall("s:sheets/s:sheet", NS):
            rel_id = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            target = rels[rel_id]
            target = target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/" + target)
            cells = {}
            for cell in ET.fromstring(archive.read(target)).findall("s:sheetData/s:row/s:c", NS):
                kind = cell.attrib.get("t")
                if kind == "e":
                    raise ValueError(f"Spreadsheet error in {sheet.attrib['name']}!{cell.attrib['r']}")
                value = cell.find("s:v", NS)
                if kind == "inlineStr":
                    text = "".join(cell.find("s:is", NS).itertext())
                elif value is None:
                    continue
                elif kind == "s":
                    text = strings[int(value.text)]
                else:
                    text = value.text
                cells[cell.attrib["r"]] = text
            sheets[sheet.attrib["name"]] = cells
        return sheets


def main():
    data = json.loads((SIM / "workbook_data.json").read_text(encoding="utf-8"))
    assert data["summary"]["embedding_dimension"] == 6144
    matrix = np.asarray(data["matrices"]["fused"])
    np.testing.assert_array_equal(matrix, data["matrices"]["video"])
    catalog = data["catalog"]
    lookup = {row["stem"]: index for index, row in enumerate(catalog)}
    vectors = np.stack([np.load(ROOT / "vcavectors" / f"vca_with_text_{row['stem']}.npy").astype(np.float64)
                        for row in catalog])
    assert vectors.shape == (144, 6144)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    np.testing.assert_allclose(matrix, vectors @ vectors.T, atol=1e-12, rtol=0)
    assert (SIM / "video_similarity_matrix.csv").read_bytes() == (SIM / "fused_similarity_matrix.csv").read_bytes()

    pairs = read_csv(SIM / "all_pairs.csv")
    assert len(pairs) == 10296
    for row in pairs:
        expected = matrix[lookup[row["video_a"]], lookup[row["video_b"]]]
        close(row["fused_cosine"], expected)
        close(row["delta"], 1 - expected)
    assert all(float(a["fused_cosine"]) >= float(b["fused_cosine"]) for a, b in zip(pairs, pairs[1:]))

    observations = read_csv(EDIT / "edit_delta_observations.csv")
    assert len(observations) == 120
    grouped = {}
    for row in observations:
        assert int(row["embedding_dimension"]) == 6144
        expected = matrix[lookup[row["reference"]], lookup[row["edited"]]]
        close(row["cosine"], expected)
        close(row["delta"], 1 - expected)
        grouped.setdefault((row["topic"], row["edit"]), []).append(float(row["delta"]))
    means = {key: statistics.mean(values) for key, values in grouped.items()}
    for row in read_csv(EDIT / "edit_delta_summary.csv"):
        key = row["topic"], row["edit"]
        assert len(grouped[key]) == 4
        close(row["mean"], means[key])
        close(row["sd"], statistics.stdev(grouped[key]))
    for row in read_csv(EDIT / "edit_bar_summary.csv"):
        values = [mean for (topic, edit), mean in means.items() if edit == row["edit"]]
        assert len(values) == 6
        close(row["mean_delta"], statistics.mean(values))
        close(row["sd_across_topics"], statistics.stdev(values))
    for row in read_csv(EDIT / "edit_heatmap_values.csv"):
        for edit, value in row.items():
            if edit == "topic":
                continue
            expected = means[row["topic"], edit] if row["topic"] != "Overall mean" else statistics.mean(
                mean for (topic, name), mean in means.items() if name == edit)
            close(value, expected)
    provenance = json.loads((EDIT / "provenance.json").read_text())
    assert provenance["source_sha256"] == digest_file(SIM / "workbook_data.json")
    assert provenance["observations_sha256"] == digest_file(EDIT / "edit_delta_observations.csv")
    for short, full in (("mean_sd", "edit_sensitivity_mean_sd"),
                        ("mean_bar", "edit_manipulation_mean_bar"), ("heatmap", "edit_sensitivity_heatmap")):
        assert digest_file(EDIT / "Figures" / f"{short}.pdf") == digest_file(EDIT / f"{full}.pdf")

    degraded = read_csv(DEG / "original_degraded_pairs.csv")
    assert len(degraded) == 108
    for row in degraded:
        expected = matrix[lookup[row["original_stem"]], lookup[row["degraded_stem"]]]
        close(row["cosine"], expected)
        close(row["delta"], 1 - expected)
    degradation_provenance = json.loads((DEG / "provenance.json").read_text())
    assert degradation_provenance["dimension"] == 6144
    assert degradation_provenance["data_sha256"] == digest_file(DEG / "original_degraded_pairs.csv")
    topic_groups = {}
    for row in degraded:
        topic_groups.setdefault((row["topic"], row["degradation"]), []).append(float(row["delta"]))
    topic_boxes = read_csv(DEG / "degradation_topic_summary.csv")
    assert len(topic_boxes) == len(topic_groups) == 18
    assert len({(row["topic"], row["degradation"]) for row in topic_boxes}) == 18
    for row in topic_boxes:
        check_box_statistics(row, topic_groups[row["topic"], row["degradation"]])
    overall_boxes = read_csv(DEG / "degradation_overall_summary.csv")
    assert len(overall_boxes) == len({row["degradation"] for row in overall_boxes}) == 3
    for row in overall_boxes:
        topic_means = [statistics.mean(values) for (topic, degradation), values in topic_groups.items()
                       if degradation == row["degradation"]]
        check_box_statistics(row, topic_means)

    condition_groups = {}
    for row in degraded:
        condition_groups.setdefault((int(row["video_order"]), row["degradation"]), []).append(float(row["delta"]))
    condition_boxes = read_csv(DEG / "degradation_video_condition_summary.csv")
    condition_labels = {1: ("Original", 1), 2: ("Background music", 6), 3: ("Brightness", 4),
                        4: ("Camera angle", 2), 5: ("Focal length", 5), 6: ("Scene", 3)}
    assert len(condition_boxes) == len(condition_groups) == 18
    assert len({(row["video_condition_order"], row["degradation"]) for row in condition_boxes}) == 18
    for row in condition_boxes:
        expected_label, expected_order = condition_labels[int(row["video_condition_order"])]
        assert row["video_condition"] == expected_label and int(row["video_order"]) == expected_order
        check_box_statistics(row, condition_groups[expected_order, row["degradation"]])

    book = workbook_cells(SIM / "all_video_similarity.xlsx")
    assert set(book) == {"All pairs", "Video matrix", "Fused matrix", "Catalog"}
    for name in ("Video matrix", "Fused matrix"):
        assert "6144" in book[name]["A2"]
        for i in range(144):
            for j in range(144):
                close(book[name][f"{column(j+2)}{i+5}"], matrix[i, j])
    for index, row in enumerate(pairs, 6):
        for col, key in zip("ABCDEF", data["pair_headers"]):
            actual = book["All pairs"][f"{col}{index}"]
            if col in "EF":
                close(actual, row[key])
            else:
                assert actual == row[key]
    named = workbook_cells(SIM / "video_by_video_similarity.xlsx")["Video similarity matrix"]
    assert "6144" in named["A3"]
    for i in range(144):
        for j in range(144):
            close(named[f"{column(j+2)}{i+6}"], matrix[i, j])
    print("Verified 6144-D matrix, 10,296 pairs, 120 edit pairs, 108 degradation pairs, 18 topic boxes, three overall boxes, 18 recording-condition boxes, figure copies, and all exported workbook comparison values.")


if __name__ == "__main__":
    main()
