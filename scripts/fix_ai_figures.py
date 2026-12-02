"""Small corrections to the AI-generated schematics (report/figures/AI Images -> report/figures/ai/*.png).

Crops captions the image model embedded, and repaints labels it garbled or rendered from the prompt literally.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

D = Path(__file__).resolve().parents[1] / "report" / "figures" / "ai"
FONT = "/Library/Fonts/Arial Unicode.ttf"


def patch(im, box, bg_xy, lines=(), size=17, color=(30, 30, 30), anchor_xy=None, center=False, dy=None):
    dr = ImageDraw.Draw(im)
    bg = im.getpixel(bg_xy)
    dr.rectangle(box, fill=bg)
    f = ImageFont.truetype(FONT, size)
    dy = dy or int(size * 1.3)
    x0, y0 = anchor_xy or (box[0], box[1])
    for i, ln in enumerate(lines):
        if center:
            w = dr.textlength(ln, font=f)
            dr.text(((box[0] + box[2] - w) / 2, y0 + i * dy), ln, font=f, fill=color)
        else:
            dr.text((x0, y0 + i * dy), ln, font=f, fill=color)


im = Image.open(D / "fig1_formulation.jpg").convert("RGB")
patch(im, (262, 248, 352, 326), (300, 335))                  # duplicate "Pool: 3,000 genes"
patch(im, (477, 134, 614, 161), (600, 128), ["|effect| (≈150)"], size=20, anchor_xy=(482, 135))  # garbled "leffectl"
im.crop((0, 0, im.width, 718)).save(D / "fig1_formulation.png")

im = Image.open(D / "fig2_predictor.jpg").convert("RGB")
patch(im, (120, 92, 380, 126), (250, 130))                   # wrong "measured genes only" label
im.crop((0, 0, im.width, 722)).save(D / "fig2_predictor.png")

im = Image.open(D / "fig3_protocol.jpg").convert("RGB")
patch(im, (1178, 255, 1376, 392), (1360, 250),                     # R010: name the cycle of the reserved-screen test
      ["TC1 reserved test,", "frozen choices;", "reused later as", "development", "evidence"], size=21,
      anchor_xy=(1184, 257), dy=26)
patch(im, (300, 402, 590, 436), (350, 400), ["same IL-2 test pools"], size=25, center=True, anchor_xy=(0, 404))
im.save(D / "fig3_protocol.png")

im = Image.open(D / "fig4_tc2_pipeline.jpg").convert("RGB")
patch(im, (1118, 466, 1345, 524), (1130, 462), ["observation: round", "and budget only"], size=19, center=True,
      anchor_xy=(0, 468))
patch(im, (1111, 688, 1343, 728), (1130, 686), ["one-step return only"], size=19, center=True, anchor_xy=(0, 696))
im.save(D / "fig4_tc2_pipeline.png")

# ---- TC3 architecture (report figure fig:tc3arms) -------- ------------------------------------------------------
# Panels (a) and (b) match l2s/torchsim/hist.py. In panel (c) the image model reversed the set-encoder flow, drew the
# inputs twice, omitted Linear 352->64, and fed the concat from the proposals box. The set encoder is redrawn here to
# match SetEncoder.forward and SeqNet._x: token MLP 24->32->32 on both sets; masked mean + masked max over measured
# tokens, mean per rule and max over proposals; concat 352 -> Linear 352->64 + ReLU; the 64-d embedding joins o_t (32)
# and the previous action (9) in the concat before Linear 105->64. Coordinates are given on the 2000-px preview and
# scaled to the 2752-px original.
MONO = "/System/Library/Fonts/Menlo.ttc"
K = 2752 / 2000
GREEN, BLUE, EDGE, LINE = (190, 217, 186), (170, 202, 241), (115, 125, 115), (99, 95, 96)


def s(*v):
    return tuple(int(round(a * K)) for a in v)


def box(dr, xyxy, fill, lines, size=26, font=MONO):
    dr.rounded_rectangle(s(*xyxy), radius=int(8 * K), fill=fill, outline=EDGE, width=2)
    f = ImageFont.truetype(font, int(size * K))
    x0, y0, x1, y1 = s(*xyxy)
    hs = [dr.textbbox((0, 0), ln, font=f) for ln in lines]
    lh = max(b[3] - b[1] for b in hs) + int(6 * K)
    y = (y0 + y1) / 2 - lh * len(lines) / 2
    for ln in lines:
        w = dr.textlength(ln, font=f)
        dr.text(((x0 + x1 - w) / 2, y), ln, font=f, fill=(25, 25, 25))
        y += lh


def arrow(dr, pts, head=True):
    P = [s(*p) for p in pts]
    dr.line(P, fill=LINE, width=3)
    if head:
        (xa, ya), (xb, yb) = P[-2], P[-1]
        import math
        a = math.atan2(yb - ya, xb - xa)
        L = 14
        dr.polygon([(xb, yb), (xb - L * math.cos(a - 0.4), yb - L * math.sin(a - 0.4)),
                    (xb - L * math.cos(a + 0.4), yb - L * math.sin(a + 0.4))], fill=LINE)


im = Image.open(D / "fig9_tc3_arch.jpg").convert("RGB")
dr = ImageDraw.Draw(im)
panel_bg, enc_bg = im.getpixel(s(1010, 190)), im.getpixel(s(1030, 450))
for x0, x1 in ((120, 380), (620, 860), (1380, 1620)):           # subtitles "(narrow)", "(medium)", "(widest)"
    dr.rectangle(s(x0, 146, x1, 192), fill=panel_bg)
dr.rectangle(s(1556, 770, 1716, 849), fill=panel_bg)            # wrong arrow: proposals box -> concat
dr.rounded_rectangle(s(1020, 205, 1556, 968), radius=int(12 * K), fill=enc_bg)   # clear the set encoder

f_title = ImageFont.truetype(FONT, int(28 * K))
w = dr.textlength("set encoder", font=f_title)
dr.text(((s(1020)[0] + s(1556)[0] - w) / 2, s(0, 215)[1]), "set encoder", font=f_title, fill=(25, 25, 25))

box(dr, (1110, 265, 1460, 325), GREEN, ["set embedding (64)"], size=22)
box(dr, (1045, 375, 1530, 455), GREEN, ["concat 352 →", "Linear 352→64 + ReLU"], size=20)
pools = [((1035, 510, 1150, 610), ["masked", "mean", "(meas.)", "→ 32"]),
         ((1160, 510, 1275, 610), ["masked", "max", "(meas.)", "→ 32"]),
         ((1285, 510, 1425, 610), ["mean per", "rule (prop.)", "→ 8×32", "= 256"]),
         ((1435, 510, 1545, 610), ["max", "(all", "prop.)", "→ 32"])]
for xyxy, lines in pools:
    box(dr, xyxy, GREEN, lines, size=16)
box(dr, (1090, 680, 1490, 745), GREEN, ["token MLP 24→32→32 (ReLU)"], size=20)
box(dr, (1035, 800, 1275, 895), BLUE, ["measured genes", "(up to 352 tokens)"], size=18)
box(dr, (1290, 800, 1545, 895), BLUE, ["current proposals:", "8 rules × 32 genes", "= 256 tokens"], size=18)
f_note = ImageFont.truetype(FONT, int(16 * K))
for i, ln in enumerate(["token = 24 channels: 16 projected gene features + y,",
                        "proxy-hit, round, |μ|, σ, support, |corr|, measured flag"]):
    w = dr.textlength(ln, font=f_note)
    dr.text(((s(1020)[0] + s(1556)[0] - w) / 2, s(0, 903 + 24 * i)[1]), ln, font=f_note, fill=(40, 40, 40))
f_small = ImageFont.truetype(FONT, int(16 * K))
dr.text(s(1300, 776), "shared weights", font=f_small, fill=(40, 40, 40))

arrow(dr, [(1155, 800), (1155, 772), (1290, 772), (1290, 745)], head=True)        # measured -> token MLP
arrow(dr, [(1417, 800), (1417, 772), (1290, 772)], head=False)                   # proposals -> token MLP
for x in (1092, 1217, 1355, 1490):                                              # token MLP -> pools
    arrow(dr, [(x if x < 1300 else x, 680), (x, 610)])
for x in (1092, 1217, 1355, 1490):                                              # pools -> concat
    arrow(dr, [(x, 510), (x, 455)])
arrow(dr, [(1285, 375), (1285, 325)])                                           # concat -> embedding
arrow(dr, [(1460, 295), (1571, 295), (1571, 785), (1718, 785)])                 # embedding -> concat (right)
dr.text(s(1578, 752), "64", font=f_small, fill=(40, 40, 40))
im.save(D / "fig9_tc3_arch.png")

# ---- Problem statement and one-round RL loop (report Figure 1, deck slides 2-3) ----------------------------------
# fig0_problem: every label matches the prompt; saved as PNG unchanged.
Image.open(D / "fig0_problem.jpg").convert("RGB").save(D / "fig0_problem.png")
# fig0b_rl_round: the model drew a 9th, blank rule card (there are 8 rules) and a 40-well plate labelled "assay 32
# genes". Remove the blank card and the plate's bottom row, leaving 4 x 8 = 32 wells. Preview coordinates x K.
K2 = 2752 / 2576
im = Image.open(D / "fig0b_rl_round.jpg").convert("RGB")
dr = ImageDraw.Draw(im)
sk = lambda *v: tuple(int(round(a * K2)) for a in v)
dr.rectangle(sk(1820, 566, 2056, 644), fill=im.getpixel(sk(2300, 620)))       # blank 9th card
dr.rectangle(sk(1378, 1213, 1782, 1264), fill=im.getpixel(sk(1385, 1250)))    # bottom row of wells
im.save(D / "fig0b_rl_round.png")
print("ok")
