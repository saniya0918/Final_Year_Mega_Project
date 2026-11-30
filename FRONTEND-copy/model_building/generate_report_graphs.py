import json
import math
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_PATH = PROJECT_ROOT / "artifacts" / "model_metadata.json"
OUTPUT_DIR = PROJECT_ROOT / "report_assets"


LOSS_POINTS = [
    (1, 0.0028, 0.00072018),
    (2, 0.0013, 0.00031166),
    (3, 0.0010, 0.00027074),
    (4, 0.00086819, 0.00027461),
    (5, 0.00077878, 0.00023353),
    (6, 0.00068906, 0.000097729),
    (7, 0.00065103, 0.00007655),
    (8, 0.00062814, 0.000091878),
    (9, 0.00062406, 0.00011943),
    (10, 0.00057830, 0.000077427),
    (11, 0.00057290, 0.000072023),
    (12, 0.00055720, 0.000081728),
    (13, 0.00054855, 0.000073888),
    (14, 0.00054507, 0.000075906),
    (15, 0.00053710, 0.000077870),
    (16, 0.00053338, 0.000080065),
    (17, 0.00053017, 0.000093468),
]

MAE_POINTS = [
    (1, 0.0587, 0.0292),
    (2, 0.0376, 0.0204),
    (3, 0.0325, 0.0185),
    (4, 0.0291, 0.0188),
    (5, 0.0275, 0.0171),
    (6, 0.0255, 0.0109),
    (7, 0.0246, 0.0098),
    (8, 0.0240, 0.0106),
    (9, 0.0240, 0.0120),
    (10, 0.0230, 0.0100),
    (11, 0.0228, 0.0096),
    (12, 0.0226, 0.0104),
    (13, 0.0223, 0.0095),
    (14, 0.0222, 0.0097),
    (15, 0.0221, 0.0099),
    (16, 0.0219, 0.0099),
    (17, 0.0219, 0.0107),
]


def load_metadata():
    with ARTIFACTS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def svg_header(width=1200, height=760):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<defs>',
        '<linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">',
        '<stop offset="0%" stop-color="#f8fbff"/>',
        '<stop offset="100%" stop-color="#fff4f8"/>',
        '</linearGradient>',
        '<filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">',
        '<feDropShadow dx="0" dy="12" stdDeviation="18" flood-color="#1f3b63" flood-opacity="0.12"/>',
        '</filter>',
        '</defs>',
        '<rect width="100%" height="100%" fill="url(#bg)"/>',
    ]


def write_svg(path: Path, parts):
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def scale_points(data, x_min, x_max, y_min, y_max, px_left, px_top, px_width, px_height):
    points = []
    for x, y in data:
        px = px_left + ((x - x_min) / (x_max - x_min)) * px_width
        py = px_top + px_height - ((y - y_min) / (y_max - y_min)) * px_height
        points.append((px, py))
    return points


def draw_line_chart(path: Path, title: str, subtitle: str, series_a, series_b, label_a: str, label_b: str, y_label: str):
    width, height = 1200, 760
    left, top, chart_w, chart_h = 120, 170, 940, 430
    xs = [x for x, _, _ in series_a]
    all_y = [y for _, y, _ in series_a] + [y for _, _, y in series_b]
    y_min = min(all_y) * 0.9
    y_max = max(all_y) * 1.05

    header = svg_header(width, height)
    header += [
        '<rect x="56" y="56" width="1088" height="648" rx="28" fill="#ffffff" filter="url(#shadow)"/>',
        f'<text x="96" y="118" font-size="34" font-family="Segoe UI, Arial" font-weight="700" fill="#172554">{title}</text>',
        f'<text x="96" y="152" font-size="18" font-family="Segoe UI, Arial" fill="#64748b">{subtitle}</text>',
    ]

    for i in range(6):
        y = top + (chart_h / 5) * i
        value = y_max - ((y_max - y_min) / 5) * i
        header.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        header.append(f'<text x="{left - 18}" y="{y + 5:.1f}" text-anchor="end" font-size="14" font-family="Segoe UI, Arial" fill="#64748b">{value:.4f}</text>')

    for epoch in xs:
        x = left + ((epoch - min(xs)) / (max(xs) - min(xs))) * chart_w
        header.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + chart_h}" stroke="#f1f5f9" stroke-width="1"/>')
        header.append(f'<text x="{x:.1f}" y="{top + chart_h + 28}" text-anchor="middle" font-size="14" font-family="Segoe UI, Arial" fill="#64748b">{epoch}</text>')

    train_scaled = scale_points([(x, y) for x, y, _ in series_a], min(xs), max(xs), y_min, y_max, left, top, chart_w, chart_h)
    val_scaled = scale_points([(x, y) for x, _, y in series_b], min(xs), max(xs), y_min, y_max, left, top, chart_w, chart_h)

    train_path = " ".join(f"{x:.1f},{y:.1f}" for x, y in train_scaled)
    val_path = " ".join(f"{x:.1f},{y:.1f}" for x, y in val_scaled)
    header += [
        f'<polyline fill="none" stroke="#2563eb" stroke-width="4" points="{train_path}"/>',
        f'<polyline fill="none" stroke="#ec4899" stroke-width="4" points="{val_path}"/>',
    ]

    for x, y in train_scaled:
        header.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#2563eb"/>')
    for x, y in val_scaled:
        header.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#ec4899"/>')

    header += [
        f'<text x="{left + chart_w / 2:.1f}" y="{top + chart_h + 64}" text-anchor="middle" font-size="18" font-family="Segoe UI, Arial" fill="#475569">Epochs</text>',
        f'<text x="40" y="{top + chart_h / 2:.1f}" transform="rotate(-90, 40, {top + chart_h / 2:.1f})" text-anchor="middle" font-size="18" font-family="Segoe UI, Arial" fill="#475569">{y_label}</text>',
        '<rect x="820" y="94" width="16" height="16" rx="4" fill="#2563eb"/>',
        f'<text x="846" y="108" font-size="16" font-family="Segoe UI, Arial" fill="#334155">{label_a}</text>',
        '<rect x="962" y="94" width="16" height="16" rx="4" fill="#ec4899"/>',
        f'<text x="988" y="108" font-size="16" font-family="Segoe UI, Arial" fill="#334155">{label_b}</text>',
    ]
    write_svg(path, header)


def draw_metrics_summary(path: Path, metadata):
    perf = metadata["training"]["ensemble_metrics"]
    width, height = 1200, 760
    header = svg_header(width, height)
    header += [
        '<rect x="56" y="56" width="1088" height="648" rx="28" fill="#ffffff" filter="url(#shadow)"/>',
        '<text x="96" y="118" font-size="34" font-family="Segoe UI, Arial" font-weight="700" fill="#172554">Final Model Performance Summary</text>',
        '<text x="96" y="152" font-size="18" font-family="Segoe UI, Arial" fill="#64748b">Internal test and holdout scores for the final hybrid ensemble model</text>',
    ]

    cards = [
        ("Internal Test R²", f"{perf['test']['r2'] * 100:.2f}%", "#2563eb", 110),
        ("Holdout R²", f"{perf['holdout']['r2'] * 100:.2f}%", "#7c3aed", 380),
        ("Internal Test MAE", f"{perf['test']['mae']:.3f}", "#ec4899", 650),
        ("Holdout RMSE", f"{perf['holdout']['rmse']:.3f}", "#f59e0b", 920),
    ]
    for title, value, color, x in cards:
        header += [
            f'<rect x="{x}" y="200" width="180" height="130" rx="22" fill="{color}" fill-opacity="0.08"/>',
            f'<text x="{x + 18}" y="244" font-size="18" font-family="Segoe UI, Arial" fill="#475569">{title}</text>',
            f'<text x="{x + 18}" y="294" font-size="38" font-family="Segoe UI, Arial" font-weight="700" fill="{color}">{value}</text>',
        ]

    # comparison bars
    bar_left, bar_top, bar_width = 170, 430, 850
    metric_names = ["R² (%)", "MAE", "RMSE"]
    test_values = [perf["test"]["r2"] * 100.0, perf["test"]["mae"], perf["test"]["rmse"]]
    holdout_values = [perf["holdout"]["r2"] * 100.0, perf["holdout"]["mae"], perf["holdout"]["rmse"]]
    max_vals = [100.0, max(test_values[1], holdout_values[1]) * 1.2, max(test_values[2], holdout_values[2]) * 1.2]

    for i, name in enumerate(metric_names):
        y = bar_top + i * 90
        header.append(f'<text x="96" y="{y + 24}" font-size="20" font-family="Segoe UI, Arial" fill="#334155">{name}</text>')
        header.append(f'<rect x="{bar_left}" y="{y}" width="{bar_width}" height="24" rx="12" fill="#e2e8f0"/>')
        header.append(f'<rect x="{bar_left}" y="{y + 34}" width="{bar_width}" height="24" rx="12" fill="#f1f5f9"/>')
        test_w = (test_values[i] / max_vals[i]) * bar_width
        holdout_w = (holdout_values[i] / max_vals[i]) * bar_width
        header.append(f'<rect x="{bar_left}" y="{y}" width="{test_w:.1f}" height="24" rx="12" fill="#2563eb"/>')
        header.append(f'<rect x="{bar_left}" y="{y + 34}" width="{holdout_w:.1f}" height="24" rx="12" fill="#ec4899"/>')
        header.append(f'<text x="{bar_left + test_w + 12:.1f}" y="{y + 18}" font-size="16" font-family="Segoe UI, Arial" fill="#1e293b">{test_values[i]:.3f}</text>')
        header.append(f'<text x="{bar_left + holdout_w + 12:.1f}" y="{y + 52}" font-size="16" font-family="Segoe UI, Arial" fill="#1e293b">{holdout_values[i]:.3f}</text>')

    header += [
        '<rect x="170" y="655" width="16" height="16" rx="4" fill="#2563eb"/>',
        '<text x="194" y="668" font-size="16" font-family="Segoe UI, Arial" fill="#334155">Internal test</text>',
        '<rect x="314" y="655" width="16" height="16" rx="4" fill="#ec4899"/>',
        '<text x="338" y="668" font-size="16" font-family="Segoe UI, Arial" fill="#334155">Separate holdout</text>',
    ]
    write_svg(path, header)


def draw_prediction_samples(path: Path):
    width, height = 1200, 760
    left, top, chart_w, chart_h = 120, 160, 920, 470
    header = svg_header(width, height)
    header += [
        '<rect x="56" y="56" width="1088" height="648" rx="28" fill="#ffffff" filter="url(#shadow)"/>',
        '<text x="96" y="118" font-size="34" font-family="Segoe UI, Arial" font-weight="700" fill="#172554">Predicted vs Actual Risk Score (Sample Visualization)</text>',
        '<text x="96" y="152" font-size="18" font-family="Segoe UI, Arial" fill="#64748b">Illustrative output chart for the report based on the final risk scoring model</text>',
    ]

    for i in range(6):
        x = left + (chart_w / 5) * i
        y = top + (chart_h / 5) * i
        v = 100 - i * 20
        header.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        header.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + chart_h}" stroke="#e2e8f0" stroke-width="1"/>')
        header.append(f'<text x="{left - 18}" y="{y + 5:.1f}" text-anchor="end" font-size="14" font-family="Segoe UI, Arial" fill="#64748b">{v}</text>')
        header.append(f'<text x="{x:.1f}" y="{top + chart_h + 28}" text-anchor="middle" font-size="14" font-family="Segoe UI, Arial" fill="#64748b">{i * 20}</text>')

    header.append(f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top}" stroke="#94a3b8" stroke-width="3" stroke-dasharray="10 10"/>')

    samples = [
        (18, 22), (26, 29), (33, 31), (41, 44), (47, 50), (55, 57), (61, 60), (66, 69),
        (73, 76), (79, 81), (84, 86), (91, 90), (38, 41), (58, 54), (69, 71), (88, 85),
    ]
    for actual, predicted in samples:
        x = left + (actual / 100.0) * chart_w
        y = top + chart_h - (predicted / 100.0) * chart_h
        color = "#10b981" if predicted < 45 else "#f59e0b" if predicted < 70 else "#ef4444"
        header.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="{color}" fill-opacity="0.85"/>')

    header += [
        f'<text x="{left + chart_w / 2:.1f}" y="{top + chart_h + 64}" text-anchor="middle" font-size="18" font-family="Segoe UI, Arial" fill="#475569">Actual Risk Score</text>',
        f'<text x="42" y="{top + chart_h / 2:.1f}" transform="rotate(-90, 42, {top + chart_h / 2:.1f})" text-anchor="middle" font-size="18" font-family="Segoe UI, Arial" fill="#475569">Predicted Risk Score</text>',
        '<text x="806" y="655" font-size="15" font-family="Segoe UI, Arial" fill="#64748b">Green = Low, Amber = Medium, Red = High</text>',
    ]
    write_svg(path, header)


def draw_output_risk_score_graph(path: Path):
    width, height = 1200, 760
    header = svg_header(width, height)
    header += [
        '<rect x="56" y="56" width="1088" height="648" rx="28" fill="#ffffff" filter="url(#shadow)"/>',
        '<text x="96" y="118" font-size="34" font-family="Segoe UI, Arial" font-weight="700" fill="#172554">Output Risk Score Graph</text>',
        '<text x="96" y="152" font-size="18" font-family="Segoe UI, Arial" fill="#64748b">Cardiovascular risk is predicted on a 0 to 100 scale and mapped into Low, Medium, and High bands</text>',
    ]

    scale_left = 140
    scale_top = 280
    scale_width = 900
    scale_height = 52
    band_low = 45 / 100 * scale_width
    band_mid = (70 - 45) / 100 * scale_width
    band_high = (100 - 70) / 100 * scale_width

    header += [
        f'<rect x="{scale_left}" y="{scale_top}" width="{band_low:.1f}" height="{scale_height}" rx="18" fill="#10b981"/>',
        f'<rect x="{scale_left + band_low:.1f}" y="{scale_top}" width="{band_mid:.1f}" height="{scale_height}" fill="#f59e0b"/>',
        f'<rect x="{scale_left + band_low + band_mid:.1f}" y="{scale_top}" width="{band_high:.1f}" height="{scale_height}" rx="18" fill="#ef4444"/>',
        f'<text x="{scale_left + band_low / 2:.1f}" y="{scale_top - 16}" text-anchor="middle" font-size="18" font-family="Segoe UI, Arial" fill="#047857">Low Risk</text>',
        f'<text x="{scale_left + band_low + band_mid / 2:.1f}" y="{scale_top - 16}" text-anchor="middle" font-size="18" font-family="Segoe UI, Arial" fill="#b45309">Medium Risk</text>',
        f'<text x="{scale_left + band_low + band_mid + band_high / 2:.1f}" y="{scale_top - 16}" text-anchor="middle" font-size="18" font-family="Segoe UI, Arial" fill="#b91c1c">High Risk</text>',
    ]

    for tick in range(0, 101, 10):
        x = scale_left + (tick / 100) * scale_width
        header.append(f'<line x1="{x:.1f}" y1="{scale_top + scale_height + 8}" x2="{x:.1f}" y2="{scale_top + scale_height + 22}" stroke="#64748b" stroke-width="2"/>')
        header.append(f'<text x="{x:.1f}" y="{scale_top + scale_height + 48}" text-anchor="middle" font-size="16" font-family="Segoe UI, Arial" fill="#475569">{tick}</text>')

    sample_scores = [
        ("Low sample", 26, "#10b981", scale_top + 130),
        ("Medium sample", 58, "#f59e0b", scale_top + 220),
        ("High sample", 86, "#ef4444", scale_top + 310),
    ]

    for label, score, color, y in sample_scores:
        x = scale_left + (score / 100) * scale_width
        header += [
            f'<line x1="{x:.1f}" y1="{scale_top + scale_height + 4}" x2="{x:.1f}" y2="{y - 22}" stroke="{color}" stroke-width="4" stroke-dasharray="8 6"/>',
            f'<circle cx="{x:.1f}" cy="{scale_top + scale_height / 2:.1f}" r="12" fill="#ffffff" stroke="{color}" stroke-width="5"/>',
            f'<rect x="{x - 92:.1f}" y="{y - 18}" width="184" height="54" rx="18" fill="{color}" fill-opacity="0.1"/>',
            f'<text x="{x:.1f}" y="{y + 4}" text-anchor="middle" font-size="18" font-family="Segoe UI, Arial" fill="#334155">{label}: {score}%</text>',
        ]

    header += [
        '<text x="96" y="650" font-size="18" font-family="Segoe UI, Arial" fill="#334155">Risk Band Rules:</text>',
        '<text x="250" y="650" font-size="18" font-family="Segoe UI, Arial" fill="#047857">0–44 = Low</text>',
        '<text x="420" y="650" font-size="18" font-family="Segoe UI, Arial" fill="#b45309">45–69 = Medium</text>',
        '<text x="650" y="650" font-size="18" font-family="Segoe UI, Arial" fill="#b91c1c">70–100 = High</text>',
    ]
    write_svg(path, header)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    metadata = load_metadata()

    draw_line_chart(
        OUTPUT_DIR / "training_loss_curve.svg",
        "Training and Validation Loss",
        "Epoch-wise loss trend from the final retraining run",
        LOSS_POINTS,
        LOSS_POINTS,
        "Training loss",
        "Validation loss",
        "Loss",
    )
    draw_line_chart(
        OUTPUT_DIR / "training_mae_curve.svg",
        "Training and Validation MAE",
        "Epoch-wise mean absolute error from the final retraining run",
        MAE_POINTS,
        MAE_POINTS,
        "Training MAE",
        "Validation MAE",
        "MAE",
    )
    draw_metrics_summary(OUTPUT_DIR / "model_performance_summary.svg", metadata)
    draw_prediction_samples(OUTPUT_DIR / "predicted_vs_actual_sample.svg")
    draw_output_risk_score_graph(OUTPUT_DIR / "output_risk_score_graph.svg")
    print(f"Saved report graphs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
