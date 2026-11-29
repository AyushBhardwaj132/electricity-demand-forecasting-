"""Export an editable viva deck and slide previews with desktop PowerPoint on Windows."""
import csv
import json
from pathlib import Path

import win32com.client

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PREVIEWS = ROOT / ".deck-preview"


def rgb(hexadecimal):
    red, green, blue = bytes.fromhex(hexadecimal)
    return red + 256 * green + 65536 * blue


INK = rgb("102744")
TEAL = rgb("08736E")
MUTED = rgb("456178")
PAPER = rgb("F5F9FC")
WHITE = rgb("FFFFFF")


def label(slide, text, left, top, width, height, size, color=INK, bold=False):
    box = slide.Shapes.AddTextbox(1, left, top, width, height)
    frame = box.TextFrame
    frame.MarginLeft = frame.MarginRight = frame.MarginTop = frame.MarginBottom = 0
    frame.WordWrap = -1
    run = frame.TextRange
    run.Text = text
    run.Font.Name = "Aptos"
    run.Font.Size = size
    run.Font.Bold = -1 if bold else 0
    run.Font.Color.RGB = color
    return box


def add_slide(deck, topic, title, notes):
    slide = deck.Slides.Add(deck.Slides.Count + 1, 12)
    slide.FollowMasterBackground = 0
    slide.Background.Fill.Solid()
    slide.Background.Fill.ForeColor.RGB = PAPER
    label(slide, topic.upper(), 50, 28, 850, 22, 14, TEAL, True)
    label(slide, title, 50, 60, 860, 90, 38, INK, True)
    label(slide, f"TERRAWATT   /   CSET 369                                         {slide.SlideIndex:02}",
          50, 500, 860, 20, 12, MUTED)
    slide.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text = notes
    return slide


def bullets(slide, lines, left=50, top=170, width=850):
    for index, (heading, body) in enumerate(lines):
        y = top + index * 90
        label(slide, heading, left, y, width, 30, 22, TEAL, True)
        label(slide, body, left, y + 30, width, 52, 19, INK)


def number(value):
    return "—" if value in (None, "") else f"{float(value):.2f}"


def result_table(slide, rows):
    shape = slide.Shapes.AddTable(len(rows), len(rows[0]), 50, 160, 860, 280)
    table = shape.Table
    for r, values in enumerate(rows, 1):
        for c, value in enumerate(values, 1):
            cell = table.Cell(r, c).Shape
            cell.Fill.Solid()
            cell.Fill.ForeColor.RGB = TEAL if r == 1 else WHITE
            cell.TextFrame.TextRange.Text = value
            font = cell.TextFrame.TextRange.Font
            font.Name = "Aptos"
            font.Size = 17
            font.Color.RGB = WHITE if r == 1 else INK
            font.Bold = -1 if r == 1 else 0


def build():
    analysis = json.loads((RESULTS / "analysis.json").read_text(encoding="utf-8"))
    data = analysis["dataset"]
    chosen = json.loads((RESULTS / "best_models.json").read_text(encoding="utf-8"))
    with (RESULTS / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        metrics = {(row["region"], row["model"]): row for row in csv.DictReader(stream)}
    PREVIEWS.mkdir(exist_ok=True)
    office = win32com.client.DispatchEx("PowerPoint.Application")
    deck = office.Presentations.Add(False)
    try:
        deck.PageSetup.SlideWidth, deck.PageSetup.SlideHeight = 960, 540
        slide = add_slide(deck, "Time Series Analysis", "TerraWatt", "0:00–1:00. Explain daily energy met and the seven-day planning horizon.")
        label(slide, "Multi-Region Electricity Demand Forecasting\nUsing Time Series Analysis and Machine Learning", 50, 169, 865, 125, 31)
        label(slide, "Ayush Bhardwaj  ·  S24CSEU0132\nBennett University  ·  CSET 369", 50, 356, 865, 68, 19, TEAL)
        slide = add_slide(deck, "Dataset", "Published daily energy met", "1:00–2:30. Open the dashboard. Source: " + data["source"])
        bullets(slide, [("Six geographies", "India and five regional grid series."),
                        ("Shared modeling window", f"{data['model_days']:,} days from {data['model_start']} to {data['model_end']}."),
                        ("Aggregate check", f"India differs from the regional sum by over 1 MU on {data['national_regional_nonmatching_days_at_1_mu']} days.")], width=410)
        slide.Shapes.AddPicture(str(RESULTS / "plots/India_history.png"), False, True, 475, 184, 435, 217.5)
        slide = add_slide(deck, "Classical models", "Trend, seasonality and daily changes", "2:30–4:00. Explain weekly STL and the opposite ADF and KPSS nulls.")
        bullets(slide, [("Weekly reference", "Seasonal naive repeats the last seven observations."),
                        ("Univariate statistical models", "ARIMA models first differences. SARIMA and Holt–Winters model recurring weekly effects."),
                        ("Regional dependence", "VAR estimates all five regions jointly in daily changes, then reconstructs levels.")])
        slide = add_slide(deck, "Advanced models", "Trees, recurrence and patch attention", "4:00–5:30. XGBoost: https://arxiv.org/abs/1603.02754\nPatchTST: https://arxiv.org/abs/2211.14730")
        bullets(slide, [("XGBoost and Prophet", "XGBoost learns from past lags and calendar features. Prophet estimates trend and seasonal effects."),
                        ("LSTM, GRU and PatchTST", "Each maps 30 past days to seven estimates. PatchTST attends across overlapping patches."),
                        ("ARCH and GARCH", "Estimate the variability of daily demand changes for a dedicated volatility chart.")])
        slide = add_slide(deck, "Evaluation", "A common seven-day forecast horizon", "5:30–7:00. Describe how expanding windows use only observations available at each origin.")
        bullets(slide, [("Chronological split", "Approximately 70% training, 15% validation and 15% final test."),
                        ("Rolling origins", "Four shared weeks per evaluation period. Compare MAE, RMSE and MAPE."),
                        ("Independent selection", "Choose each region’s configuration by validation RMSE, then validation MAE.")])
        slide = add_slide(deck, "Results", "Validation winners and held-out error", "7:00–9:00. Compare two regions and inspect an actual-versus-predicted test week.")
        rows = [["Series", "Selected model", "Val. RMSE", "Test RMSE", "Test MAPE"]]
        for region, winner in chosen.items():
            row = metrics[region, winner["selected_model"]]
            rows.append([region, winner["selected_model"], number(row["validation_rmse"]),
                         number(row["test_rmse"]), number(row["test_mape"])])
        result_table(slide, rows)
        label(slide, "RMSE in MU. MAPE in percent.", 50, 452, 860, 25, 15, MUTED)
        slide = add_slide(deck, "Demonstration", "Seven dates after the snapshot", "9:00–10:30. Switch regions in the running dashboard and show the selected model and forecast dates.")
        bullets(slide, [("Dashboard", "Show daily demand, monthly averages and the stationarity checks."),
                        ("Model comparison", "Switch between validation and final test, then inspect the volatility chart."),
                        ("Future forecast", "Show seven estimates and confirm the last observed date.")], width=410)
        slide.Shapes.AddPicture(str(RESULTS / "plots/India_forecast.png"), False, True, 475, 164, 435, 261)
        slide = add_slide(deck, "Discussion", "Forecast evidence and limitations", "10:30–11:30. Summarize the baseline comparison and address questions.")
        india = metrics["India", chosen["India"]["selected_model"]]
        naive = metrics["India", "Seasonal naive"]
        bullets(slide, [("National benchmark", f"Held-out RMSE is {number(india['test_rmse'])} MU for {india['model']} and {number(naive['test_rmse'])} MU for weekly persistence."),
                        ("Coverage", "Sampled weeks limit conclusions about rare demand extremes."),
                        ("Extensions", "Evaluate more origins and add weather inputs and calibrated demand intervals.")])
        destination = RESULTS / "TerraWatt_Viva.pptx"
        deck.SaveAs(str(destination), 24)
        deck.Export(str(PREVIEWS), "PNG", 960, 540)
        print(destination)
    finally:
        deck.Close()
        if office.Presentations.Count == 0:
            office.Quit()


if __name__ == "__main__":
    build()

