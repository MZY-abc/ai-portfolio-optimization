# -*- coding: utf-8 -*-
import json, math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
with open(BASE / "verification_data.json", "r", encoding="utf-8") as f:
    D = json.load(f)

def font(sz, bold=False):
    candidates = [
        Path(r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            pass
    try:
        return ImageFont.load_default()
    except Exception:
        return None

def line_chart(title, ylabel, ymin, xmax, series, W=1020, H=540, out=None):
    ml, mr, mt, mb = 92, 26, 74, 74
    img = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(img)
    ft = font(28, True); fs = font(20); fsl = font(16)
    def px(k): return ml + (k - 0) / (xmax - 0) * (W - ml - mr)
    def py(lv): return mt + (0.0 - lv) / (0.0 - ymin) * (H - mt - mb)
    for e in range(0, int(ymin) - 1, -1):
        yy = py(e)
        dr.line([(ml, yy), (W - mr, yy)], fill=(228, 228, 228), width=1)
        dr.text((ml - 14, yy - 11), "1e%d" % e, fill=(110, 110, 110), font=fsl, anchor="ra")
    for k in range(0, xmax + 1, 5):
        xx = px(k)
        dr.line([(xx, mt), (xx, H - mb)], fill=(242, 242, 242), width=1)
        dr.text((xx, H - mb + 16), str(k), fill=(110, 110, 110), font=fsl, anchor="ma")
    dr.line([(ml, mt), (ml, H - mb)], fill=(130, 130, 130), width=2)
    dr.line([(ml, H - mb), (W - mr, H - mb)], fill=(130, 130, 130), width=2)
    dr.text((W / 2, 26), title, fill=(15, 15, 15), font=ft, anchor="mm")
    dr.text((14, (mt + H - mb) / 2), ylabel, fill=(60, 60, 60), font=fs)
    dr.text((W / 2, H - 24), "迭代次数 k", fill=(60, 60, 60), font=fs, anchor="mm")
    ly = mt + 30
    for s in series:
        pts = []
        for k, val in enumerate(s["data"]):
            if k > xmax: break
            pts.append((px(k), py(math.log10(max(val, 1e-60)))))
        if len(pts) >= 2:
            dr.line(pts, fill=s["color"], width=3)
        dr.line([(ml + 10, ly), (ml + 46, ly)], fill=s["color"], width=3)
        dr.text((ml + 54, ly - 12), s["label"], fill=(40, 40, 40), font=fsl)
        ly += 26
    img.save(out if out else BASE / "fig.png")
    return out

def bar_chart(title, bars, W=860, H=470, out=None):
    ml, mr, mt, mb = 70, 24, 74, 90
    img = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(img)
    ft = font(28, True); fs = font(20); fsl = font(16)
    maxv = max(b["v"] for b in bars)
    bw = (W - ml - mr) / len(bars) * 0.56
    for i, b in enumerate(bars):
        cx = ml + (i + 0.5) * (W - ml - mr) / len(bars)
        h = b["v"] / maxv * (H - mt - mb - 30)
        x0, y0 = cx - bw / 2, H - mb - h
        dr.rounded_rectangle([(x0, y0), (x0 + bw, H - mb)], radius=6, fill=b["color"])
        dr.text((cx, y0 - 30), str(b["v"]), fill=(20, 20, 20), font=fs, anchor="mm")
        dr.text((cx, H - mb + 18), b["label"], fill=(50, 50, 50), font=fsl, anchor="ma")
    dr.line([(ml, H - mb), (W - mr, H - mb)], fill=(130, 130, 130), width=2)
    dr.text((W / 2, 26), title, fill=(15, 15, 15), font=ft, anchor="mm")
    img.save(out if out else BASE / "fig.png")
    return out

BLACK=(17,17,17); RED=(231,76,60); ORANGE=(243,156,18); GREEN=(39,174,96); PURPLE=(142,68,173)
PURPLE_L=(195,155,211); BLUE=(41,128,185); BLUE_L=(133,193,233); ORANGE_L=(250,206,140); GREEN_L=(130,224,170)

line_chart("图1 四种受护栏方法的收敛 (R_k, 对数坐标)", "R_k = Δ_k/Δ_0 (对数)", -13, 30, [
  {"label":"基线 baseline", "color":BLACK, "data":D["series"]["baseline"]},
  {"label":"全坏(被护栏) all-bad", "color":RED, "data":D["series"]["bad"]},
  {"label":"交替 alternating", "color":ORANGE, "data":D["series"]["alternating"]},
  {"label":"全好 all-good", "color":GREEN, "data":D["series"]["good"]},
], out=BASE / "fig_convergence.png")

line_chart("图2 学习预处理(度量步) vs 基线 vs Proposition 4.1 界", "R_k (对数)", -40, 30, [
  {"label":"基线 0.81^k", "color":BLACK, "data":D["series"]["baseline"]},
  {"label":"度量步 9^(-k)", "color":PURPLE, "data":D["series"]["metric"]},
  {"label":"Prop 4.1 界 (1/3)^k", "color":PURPLE_L, "data":D["series"]["prop41"]},
], out=BASE / "fig_preconditioning.png")

line_chart("图3 随机提案质量 E[R_k]=(0.81-0.56p)^k  实线=精确, 虚线色=理论界(Thm3.4)", "E[R_k] (对数)", -13, 30, [
  {"label":"p=0.25 精确", "color":GREEN, "data":D["randExact"]["0.25"]},
  {"label":"p=0.50 精确", "color":ORANGE, "data":D["randExact"]["0.5"]},
  {"label":"p=0.75 精确", "color":BLUE, "data":D["randExact"]["0.75"]},
  {"label":"p=0.25 理论", "color":GREEN_L, "data":D["randTheory"]["0.25"]},
  {"label":"p=0.50 理论", "color":ORANGE_L, "data":D["randTheory"]["0.5"]},
  {"label":"p=0.75 理论", "color":BLUE_L, "data":D["randTheory"]["0.75"]},
], out=BASE / "fig_randomized.png")

bar_chart("图4 首次达到 R_k ≤ 10^-6 的迭代次数", [
  {"label":"基线", "v":66, "color":(140,140,140)},
  {"label":"全坏(被护栏)", "v":66, "color":RED},
  {"label":"交替", "v":17, "color":ORANGE},
  {"label":"全好", "v":10, "color":GREEN},
  {"label":"度量步", "v":7, "color":PURPLE},
], out=BASE / "fig_hitting.png")

print("PNG_OK")
