"""Redraw the saved notebook results from aggregate counts and epoch logs."""
from pathlib import Path
from math import log10

# Rows = true class, columns = prediction. Negative comes first on both axes.
models = {"KNN": ((565, 0), (5, 0)), "CNN": ((563, 2), (1, 4))}
# Training and validation loss from the 20-epoch CNN fit.
train = [.3936,.0713,.0344,.0221,.0202,.0107,.0095,.0093,.0090,.0058,
         .0096,.0049,.0042,.0037,.0041,.0029,.0046,.0040,.0022,.0028]
valid = [.0966,.0864,.0699,.0519,.0598,.0597,.0710,.0637,.0623,.0662,
         .0535,.0534,.0583,.0598,.0606,.0599,.0597,.0638,.0623,.0595]
black, blue, red = "#000000", "#1455A0", "#B22222"
parts = []


def label(x, y, value, size=19, color=black, anchor="middle", weight=400):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                 f'text-anchor="{anchor}" font-weight="{weight}">{value}</text>')


def save(name, height, title):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" '
           f'viewBox="0 0 960 {height}" font-family="Arial, sans-serif">'
           f'<title>{title}</title><rect width="100%" height="100%" fill="#ffffff"/>')
    Path(__file__).with_name(name + ".svg").write_text(
        svg + "\n".join(parts) + "</svg>\n", encoding="utf-8")
    parts.clear()


def matrices():
    for i, (name, rows) in enumerate(models.items()):
        x = 480 * i
        label(x+240, 43, name, 29, black, weight=700)
        label(x+300, 82, "PREDICTED", 16)
        for j, category in enumerate(["Negative", "Positive"]):
            label(x+220+j*160, 111, category)
            label(x+74, 181+j*106, category)
        label(x+74, 140, "ACTUAL", 16)
        for r, row in enumerate(rows):
            for c, count in enumerate(row):
                left, top = x+140+160*c, 125+106*r
                fg = black if not count else (blue if r == c else red)
                parts.append(f'<rect x="{left}" y="{top}" width="160" height="106" fill="none" stroke="black"/>')
                label(left+80, top+47, count, 36, fg, weight=700)
                label(left+80, top+79, ["True negative","False alarm","Missed","Detected"][2*r+c], 17, black)
        fn, tp = rows[1]
        label(x+240, 380, f"{tp} of {tp+fn} candidates detected", 22, black)
    save("matrices", 407, "Confusion matrices for 570 light curves")


def detections():
    label(34, 43, "Candidate detection", 28, black, "start", 700)
    for j, (name, ((_, fp), (fn, tp))) in enumerate(models.items()):
        y = 101 + j*78
        label(35, y+8, name, 24, black, "start", 700)
        for k in range(tp+fn):
            x = 175+k*70
            parts.append(f'<circle cx="{x}" cy="{y}" r="19" fill="none" stroke="{blue if k < tp else red}" stroke-width="2"/>')
            label(x, y+8, "+" if k < tp else "−", 27, blue if k < tp else red, weight=700)
        label(520, y+7, f"{tp} detected   /   {fn} missed   /   {fp} false alarms", 21, black, "start")
    label(35, 244, "Each circle represents one labelled positive. False alarms come from the 565 negatives.", 19, black, "start")
    save("detections", 270, "Counts of detected and missed candidates")


def loss():
    label(32, 42, "CNN loss by epoch", 28, black, "start", 700)
    parts.append('<path d="M528 35h46" stroke="black" stroke-width="3"/>')
    parts.append(f'<path d="M705 35h46" stroke="{blue}" stroke-width="3" stroke-dasharray="8 5"/>')
    label(635, 42, "Training", 21, black, weight=700)
    label(826, 42, "Validation", 21, blue, weight=700)

    def x(epoch):
        return 105 + (epoch-1)*43

    def y(value):
        return round(76 + 102*log10(.5/value), 2)

    for tick in [.5, .1, .05, .01, .005, .002]:
        label(85, y(tick)+6, tick, 17, black, "end")
        parts.append(f'<path d="M105 {y(tick)}H922" stroke="black" stroke-opacity=".15"/>')
    for epoch in (1, 5, 10, 15, 20):
        label(x(epoch), 356, epoch)
    for values, color, dash in [(train, black, "none"), (valid, blue, "8 5")]:
        coords = [(x(i), y(v)) for i, v in enumerate(values, 1)]
        points = " ".join(f"{a},{b}" for a, b in coords)
        parts.append(f'<polyline points="{points}" stroke-dasharray="{dash}" fill="none" stroke="{color}" stroke-width="3"/>')
        for a, b in coords:
            parts.append(f'<circle cx="{a}" cy="{b}" r="4" fill="{color}"/>')
    label(514, 391, "Epoch", 19, black)
    label(32, 391, "Log scale", 16, black, "start")
    save("loss", 410, "Training and validation loss on a logarithmic scale")


if __name__ == "__main__":
    matrices()
    detections()
    loss()
