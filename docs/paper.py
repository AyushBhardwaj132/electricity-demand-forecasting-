"""Create the university report from the completed offline experiment."""
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, NextPageTemplate, PageBreak, PageTemplate,
    Paragraph, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
WIDTH, HEIGHT = A4
INK = colors.HexColor("#152842")
BLUE = colors.HexColor("#164B75")
GAP = 18
MARGIN = 42
COLUMN = (WIDTH - 2 * MARGIN - GAP) / 2

REFERENCES = [
    ('R. Andrew, “Indian energy and emissions data,” GRID-INDIA (POSOCO).', 'https://robbieandrew.github.io/india/index.html'),
    ('J. W. Taylor, “Short-term electricity demand forecasting using double seasonal exponential smoothing,” J. Oper. Res. Soc., vol. 54, pp. 799–805, 2003.', 'https://doi.org/10.1057/palgrave.jors.2601589'),
    ('S. J. Taylor and B. Letham, “Forecasting at scale,” Amer. Stat., vol. 72, no. 1, pp. 37–45, 2018.', 'https://doi.org/10.1080/00031305.2017.1380080'),
    ('T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” Proc. ACM SIGKDD, 2016, pp. 785–794.', 'https://arxiv.org/abs/1603.02754'),
    ('S. Hochreiter and J. Schmidhuber, “Long short-term memory,” Neural Comput., vol. 9, no. 8, pp. 1735–1780, 1997.', 'https://doi.org/10.1162/neco.1997.9.8.1735'),
    ('K. Cho et al., “Learning phrase representations using RNN encoder–decoder for statistical machine translation,” Proc. EMNLP, 2014, pp. 1724–1734.', 'https://arxiv.org/abs/1406.1078'),
    ('Y. Nie, N. H. Nguyen, P. Sinthong, and J. Kalagnanam, “A time series is worth 64 words: Long-term forecasting with transformers,” ICLR, 2023.', 'https://arxiv.org/abs/2211.14730'),
    ('R. F. Engle, “Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation,” Econometrica, vol. 50, no. 4, pp. 987–1007, 1982.', 'https://doi.org/10.2307/1912773'),
    ('T. Bollerslev, “Generalized autoregressive conditional heteroskedasticity,” J. Econometrics, vol. 31, no. 3, pp. 307–327, 1986.', 'https://doi.org/10.1016/0304-4076(86)90063-1'),
]

TITLE = "TerraWatt: Multi-Region Electricity Demand Forecasting Using Time Series Analysis and Machine Learning"
BODY = ParagraphStyle("body", fontName="Times-Roman", fontSize=9.8, leading=12.7, textColor=INK, spaceAfter=7)
CAPTION = ParagraphStyle("caption", parent=BODY, fontSize=8, leading=9.5)
HEADING = ParagraphStyle("heading", parent=BODY, fontName="Times-Bold", fontSize=11, spaceBefore=8, keepWithNext=True)


def paragraph(text, style=BODY):
    return Paragraph(escape(text), style)


def section(title, *paragraphs):
    return [paragraph(title, HEADING), *(paragraph(item) for item in paragraphs)]


def figure(path, caption):
    image = Image(str(path))
    image.drawWidth = COLUMN - 6
    image.drawHeight = image.drawWidth * image.imageHeight / image.imageWidth
    return [image, paragraph(caption, CAPTION)]


def table(rows, widths):
    result = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DFEDF5")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, BLUE),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return result


def number(value):
    return f"{float(value):.2f}" if value not in (None, "") else "—"


def footer(canvas, doc):
    canvas.setFillColor(BLUE)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(MARGIN, 26, "TERRAWATT  /  CSET 369")
    canvas.drawRightString(WIDTH-MARGIN, 26, str(doc.page))


def build():
    analysis = json.loads((RESULTS / "analysis.json").read_text(encoding="utf-8"))
    dataset = analysis["dataset"]
    selected = json.loads((RESULTS / "best_models.json").read_text(encoding="utf-8"))
    with (RESULTS / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        metrics = list(csv.DictReader(stream))
    measured = {(row["region"], row["model"]): row for row in metrics}
    india = selected["India"]
    india_metrics = measured["India", india["selected_model"]]
    naive = measured["India", "Seasonal naive"]
    test_beat = sum(float(measured[region, choice["selected_model"]]["test_rmse"]) <
                    float(measured[region, "Seasonal naive"]["test_rmse"])
                    for region, choice in selected.items()
                    if measured[region, choice["selected_model"]]["test_rmse"])
    national_analysis = analysis["regions"]["India"]
    weekdays = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    levels, differences = national_analysis["levels"], national_analysis["first_difference"]
    differencing_summary = (
        " At the 5% level, the joint pattern supports first differencing."
        if levels["adf_p"] >= 0.05 and levels["kpss_p"] < 0.05
        and differences["adf_p"] < 0.05 and differences["kpss_p"] >= 0.05 else ""
    )
    weekly = national_analysis["weekly_effect_mu"]
    highest = max(range(7), key=weekly.__getitem__)
    lowest = min(range(7), key=weekly.__getitem__)
    advanced = [row for row in metrics if row["region"] == "India" and row["status"] == "ok"
                and row["model"] in {"XGBoost", "Prophet", "LSTM", "GRU", "PatchTST"}]
    top_advanced = min(advanced, key=lambda row: float(row["validation_rmse"])) if advanced else None
    advanced_summary = (
        f"Among advanced national candidates, {top_advanced['model']} led validation at "
        f"{number(top_advanced['validation_rmse'])} MU RMSE and obtained "
        f"{number(top_advanced['test_rmse'])} MU on test. " if top_advanced else ""
    )
    output = RESULTS / "TerraWatt_University_Report.pdf"
    doc = BaseDocTemplate(str(output), pagesize=A4, title=TITLE, author="Ayush Bhardwaj")
    cover = Frame(MARGIN, 48, WIDTH-2*MARGIN, HEIGHT-98, id="cover")
    columns = [Frame(MARGIN + i*(COLUMN+GAP), 48, COLUMN, HEIGHT-94,
                     leftPadding=0, rightPadding=0, id=f"column{i}") for i in range(2)]
    doc.addPageTemplates([PageTemplate(id="cover", frames=[cover], onPage=footer),
                          PageTemplate(id="paper", frames=columns, onPage=footer)])
    title_style = ParagraphStyle("title", fontName="Times-Bold", fontSize=27, leading=31, alignment=TA_CENTER, textColor=INK)
    byline = ParagraphStyle("byline", parent=BODY, fontSize=12, leading=16, alignment=TA_CENTER)
    winner_rows = [["Series", "Selected model", "Val. RMSE", "Test RMSE", "Test MAE", "MAPE %"]]
    for region, winner in selected.items():
        row = measured[region, winner["selected_model"]]
        winner_rows.append([region, winner["selected_model"], number(row["validation_rmse"]),
                            number(row["test_rmse"]), number(row["test_mae"]), number(row["test_mape"])])

    national_rows = [["Model", "Val. RMSE", "Test RMSE", "Test MAE", "MAPE %"]]
    national_candidates = sorted(
        (row for row in metrics if row["region"] == "India" and row["status"] == "ok"),
        key=lambda row: (float(row["validation_rmse"]), float(row["validation_mae"])),
    )
    for row in national_candidates:
        national_rows.append([row["model"], number(row["validation_rmse"]),
                              number(row["test_rmse"]), number(row["test_mae"]), number(row["test_mape"])])

    story = [
        Spacer(1, 87), paragraph(TITLE, title_style), Spacer(1, 24),
        paragraph("Ayush Bhardwaj · S24CSEU0132", byline),
        paragraph("Bennett University · CSET 369 Time Series Analysis", byline), Spacer(1, 51),
        *section("Abstract",
                 "Daily forecasts of electricity energy met can support short-term planning across Indian power regions. "
                 "This study uses published POSOCO/GRID-INDIA observations for the national series and five regional series. "
                 "Daily alignment retains reporting gaps for historical display and fits models on a common uninterrupted window. "
                 "A chronological rolling-origin experiment compares weekly seasonal naive, ARIMA, SARIMA, Holt–Winters, "
                 "XGBoost, Prophet, LSTM, GRU, a compact patch Transformer and regional VAR. "
                 "Each method forecasts seven days at shared origins using information available at the time. "
                 "Validation RMSE selects the model for each region, with MAE breaking ties. "
                 f"For India, {india['selected_model']} was selected and its held-out RMSE was {number(india_metrics['test_rmse'])} MU. "
                 f"Selected configurations strictly improved held-out RMSE over weekly persistence in {test_beat} of {len(selected)} series. "
                 "ARCH and GARCH estimate conditional variability of daily changes. "
                 "A FastAPI service and React dashboard expose observations, model comparisons and seven-day forecasts from saved artifacts. "
                 "The study's sampled origins and reliance on served energy constrain its interpretation."),
        paragraph("Index terms—Electricity demand, rolling-origin evaluation, time series, India, PatchTST.", CAPTION),
        NextPageTemplate("paper"), PageBreak(),
        *section("I. INTRODUCTION",
                 "Daily energy met captures the amount of electricity served. A seven-day path helps illustrate how demand changes through the week and gives a common horizon for comparing statistical and machine learning methods.",
                 "The objective is to identify a useful forecasting configuration independently for each geography. A common set of dates supports within-series comparison. The held-out period estimates the performance of the validation-selected configuration."),
        *section("II. RELATED WORK",
                 "Taylor [2] examined multiple seasonal periods in short-term load forecasting. Weekly seasonality is a useful reference for daily observations. Taylor and Letham [3] described a decomposable framework for trend and recurring patterns that motivates the Prophet candidate.",
                 "Chen and Guestrin [4] introduced XGBoost as a tree boosting system. Here it models lag and calendar relationships. Hochreiter and Schmidhuber [5] and Cho et al. [6] describe recurrent gating mechanisms used by the sequence models. Nie et al. [7] use patches as Transformer tokens. The project compares these approaches at identical seven-day origins.",
                 "Engle [8] and Bollerslev [9] model conditional variance. TerraWatt applies these models to daily demand changes and displays the implied standard deviation."),
        *section("III. DATA AND PREPROCESSING",
                 f"Daily EnergyMet observations use Million Units (MU) and come from the POSOCO/GRID-INDIA archive [1]. "
                 f"The common modeling block contains {dataset['model_days']:,} days from {dataset['model_start']} through {dataset['model_end']}. "
                 "The pipeline parses dates, rejects duplicates, marks absent dates and retains observed spikes. "
                 "IQR flags describe atypical values. Weekly STL separates trend and seasonality.",
                 f"India minus the five-region sum exceeds 1 MU on {dataset['national_regional_nonmatching_days_at_1_mu']:,} days with six observations. "
                 f"The maximum absolute discrepancy is {dataset['national_regional_max_difference_mu']:.2f} MU. India uses its published series."),
        *figure(RESULTS / "plots/India_history.png", "Fig. 1. Observed national energy met, STL trend and average weekly seasonal effect."),
        *section("IV. EXPERIMENTAL METHOD",
                 "The chronological split reserves the last 15% for the test period and the preceding 15% for validation. "
                 "Four nonoverlapping weeks are sampled per period. At each origin, expanding training data ends before the first predicted day. "
                 "Model hyperparameters are chosen on validation. Test outcomes enter neither tuning nor selection.",
                 "First-differenced ARIMA candidates vary AR and MA order. SARIMA candidates use weekly seasonality. Holt–Winters uses additive trend and weekly seasonality, with damping tested on validation. "
                 "ADF and KPSS report evidence about unit roots and level stationarity. VAR uses the five regional first differences and reconstructs levels by cumulative addition.",
                 "XGBoost uses lags 1, 7, 14 and 30, two shifted rolling means and calendar variables. Recursive inputs use its prior predictions. "
                 "LSTM, GRU and PatchTST receive 30 historical values and return seven direct estimates. An internal chronological split chooses the stopping epoch. Prophet fits trend and weekly and annual effects.",
                 "MAE is the mean absolute residual, RMSE is the square root of mean squared residuals, and MAPE averages absolute percentage errors on nonzero actuals. "
                 "Validation RMSE determines rank, followed by MAE. Each winner is refit on all available aligned observations."),
        *section("V. RESULTS AND DISCUSSION",
                 f"The India test RMSE was {number(india_metrics['test_rmse'])} MU for {india['selected_model']} and "
                 f"{number(naive['test_rmse'])} MU for the seasonal-naive baseline. The selected "
                 f"configuration outperformed the baseline on held-out RMSE in {test_beat} of {len(selected)} series. "
                 + advanced_summary,
                 f"The national weekly STL effect was highest on {weekdays[highest]} ({weekly[highest]:.1f} MU) "
                 f"and lowest on {weekdays[lowest]} ({weekly[lowest]:.1f} MU). "
                 f"On levels, the national ADF and KPSS p-values were {national_analysis['levels']['adf_p']:.3g} "
                 f"and {national_analysis['levels']['kpss_p']:.3g}. On first differences they were "
                 f"{differences['adf_p']:.3g} and {differences['kpss_p']:.3g}." + differencing_summary),
        paragraph("TABLE I. VALIDATION WINNERS AND HELD-OUT ERRORS", CAPTION),
        table(winner_rows, [23, 64, 44, 43, 41, COLUMN-215]),
        Spacer(1, 7),
        paragraph("TABLE II. NATIONAL DEMAND MODEL COMPARISON", CAPTION),
        table(national_rows, [74, 44, 44, 43, COLUMN-205]),
        Spacer(1, 7),
        *figure(RESULTS / "plots/India_forecast.png", "Fig. 2. Selected India model on test weeks and the seven dates after the cutoff."),
        *section("VI. CONCLUSION AND FUTURE WORK",
                 "Region-level selection gives a reproducible seven-day benchmark that can be rerun as new observations are published. The evaluation uses four weeks per period. Additional origins would improve coverage of extreme demand and annual conditions. The project forecasts realized energy served and excludes weather, holidays and unmet demand. "
                 "ARCH and GARCH variability curves concern daily changes. Calibrated demand intervals, weather inputs and a larger rolling experiment are extensions."),
        paragraph("REFERENCES", HEADING),
    ]
    for index, (citation, url) in enumerate(REFERENCES, 1):
        story.append(Paragraph(f'[{index}] {escape(citation)} <link href="{escape(url)}" color="#164B75">Source</link>', CAPTION))
    doc.build(story)
    print(output)


if __name__ == "__main__":
    build()



