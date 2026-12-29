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
white, dim, mint, gold = "#f4f7ff", "#b8c9dc", "#5eead4", "#ffbd78"
parts = []


def label(x, y, value, size=19, color=dim, anchor="middle", weight=400):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                 f'text-anchor="{anchor}" font-weight="{weight}">{value}</text>')


def save(name, height, title):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" '
           f'viewBox="0 0 960 {height}" font-family="Arial, sans-serif">'
           f'<title>{title}</title><rect width="100%" height="100%" fill="#0c1829"/>')
    Path(__file__).with_name(name + ".svg").write_text(
        svg + "\n".join(parts) + "</svg>\n", encoding="utf-8")
    parts.clear()


def matrices():
    for i, (name, rows) in enumerate(models.items()):
        x = 480 * i
        label(x+240, 43, name, 29, white, weight=700)
        label(x+300, 82, "PREDICTED", 16)
        for j, category in enumerate(["Negative", "Positive"]):
            label(x+220+j*160, 111, category)
            label(x+74, 181+j*106, category)
        label(x+74, 140, "ACTUAL", 16)
        for r, row in enumerate(rows):
            for c, count in enumerate(row):
                left, top = x+143+160*c, 125+106*r
                bg, fg = ("#123e43", mint) if r == c else ("#392b29", gold)
                parts.append(f'<rect x="{left}" y="{top}" width="154" height="100" rx="8" fill="{bg}"/>')
                label(left+77, top+47, count, 36, fg, weight=700)
                label(left+77, top+79, ["True negative","False alarm","Missed","Detected"][2*r+c], 17, white)
        fn, tp = rows[1]
        label(x+240, 380, f"{tp} of {tp+fn} candidates detected", 22, white)
    save("matrices", 407, "Confusion matrices for 570 light curves")


def detections():
    label(34, 43, "Which candidates did the models flag?", 28, white, "start", 700)
    for j, (name, ((_, fp), (fn, tp))) in enumerate(models.items()):
        y = 101 + j*78
        label(35, y+8, name, 24, white, "start", 700)
        for k in range(tp+fn):
            x = 175+k*70
            parts.append(f'<circle cx="{x}" cy="{y}" r="24" fill="{mint if k < tp else gold}"/>')
            label(x, y+8, "+" if k < tp else "−", 27, "#0c1829", weight=700)
        label(520, y+7, f"{tp} detected   /   {fn} missed   /   {fp} false alarms", 21, white, "start")
    label(35, 244, "Each circle represents one labelled positive. False alarms come from the 565 negatives.", 19, dim, "start")
    save("detections", 270, "Counts of detected and missed candidates")


def loss():
    label(32, 42, "CNN loss by epoch", 28, white, "start", 700)
    label(635, 42, "Training", 21, mint, weight=700)
    label(826, 42, "Validation", 21, gold, weight=700)

    def x(epoch):
        return 105 + (epoch-1)*43

    def y(value):
        return round(76 + 102*log10(.5/value), 2)

    for tick in [.5, .1, .05, .01, .005, .002]:
        label(85, y(tick)+6, tick, 17, dim, "end")
        parts.append(f'<path d="M105 {y(tick)}H922" stroke="#314058"/>')
    for epoch in (1, 5, 10, 15, 20):
        label(x(epoch), 356, epoch)
    for values, color in [(train, mint), (valid, gold)]:
        coords = [(x(i), y(v)) for i, v in enumerate(values, 1)]
        points = " ".join(f"{a},{b}" for a, b in coords)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        for a, b in coords:
            parts.append(f'<circle cx="{a}" cy="{b}" r="4" fill="{color}"/>')
    label(514, 391, "Epoch", 19, white)
    label(32, 391, "Log scale", 16, dim, "start")
    save("loss", 410, "Training and validation loss on a logarithmic scale")


if __name__ == "__main__":
    matrices()
    detections()
    loss()
