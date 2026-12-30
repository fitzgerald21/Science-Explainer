"""2D typography composited over the render (Skia)."""
import skia, os, numpy as np
from gfx import clamp, ss, se
H = os.path.dirname(os.path.abspath(__file__)); _tf = {}
def tf(n):
    if n not in _tf: _tf[n] = skia.Typeface.MakeFromFile(f"{H}/fonts/{n}.ttf"); assert _tf[n], n
    return _tf[n]
def col(c, a=1.):
    c = c.lstrip("#"); return skia.Color(int(c[:2], 16), int(c[2:4], 16), int(c[4:6], 16), int(255*clamp(a)))
class O:
    def __init__(s, img): s.H, s.W = img.shape[:2]; s.surf = skia.Surface.MakeRasterDirect(skia.ImageInfo.Make(s.W, s.H, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType), img, s.W*4); s.c = s.surf.getCanvas(); s.c.scale(s.W/1920, s.H/1080); s.k = 1920/s.W
    def width(s, t, size, font="inter-500", track=0): return skia.Font(tf(font), size).measureText(t)+track*len(t)
    def text(s, t, x, y, size, a=1., c="#ffffff", font="inter-500", al="l", track=0., shadow=.75):
        if a <= .003: return
        f = skia.Font(tf(font), size); f.setSubpixel(True); f.setEdging(skia.Font.Edging.kAntiAlias); w = s.width(t, size, font, track); x -= w*{"l": 0, "c": .5, "r": 1}[al]
        def go(p):
            if not track: s.c.drawString(t, x, y, f, p); return
            X = x
            for ch in t: s.c.drawString(ch, X, y, f, p); X += f.measureText(ch)+track
        if shadow: go(skia.Paint(Color=col("#000000", shadow*a), AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(size*.16, 4))))
        go(skia.Paint(Color=col(c, a), AntiAlias=True))
    def line(s, x0, y0, x1, y1, a=1., c="#ffffff", w=2.):
        for cc, ww, aa in (("#000000", w+3, .35), (c, w, 1)): s.c.drawLine(x0, y0, x1, y1, skia.Paint(Color=col(cc, a*aa), AntiAlias=True, StrokeWidth=ww, StrokeCap=skia.Paint.kRound_Cap))
    def dot(s, x, y, r, a=1., c="#ffffff"): s.c.drawCircle(x, y, r+1.5, skia.Paint(Color=col("#000000", a*.35), AntiAlias=True)); s.c.drawCircle(x, y, r, skia.Paint(Color=col(c, a), AntiAlias=True))
    def ring(s, x, y, r, a=1., c="#ffffff", w=2., frac=1.): s.c.drawArc(skia.Rect.MakeLTRB(x-r, y-r, x+r, y+r), -90, 360*frac, False, skia.Paint(Color=col(c, a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=w, StrokeCap=skia.Paint.kRound_Cap))
    def label(s, f, p3, t, sub=None, a=1., dx=90, dy=-70, c="#ffffff", size=34):
        """leader line from a 3D point to a text label"""
        if a <= .003: return
        x, y, z = f.proj(p3)*[s.k, s.k, 1]
        if z <= 0: return
        s.label2(x, y, t, sub, a, dx, dy, c, size)
    def label2(s, x, y, t, sub=None, a=1., dx=90, dy=-70, c="#ffffff", size=34):
        e = se(0, 1, a); X, Y = x+dx*e, y+dy*e; sg = 1 if dx >= 0 else -1; al = "l" if sg > 0 else "r"
        wd = max(s.width(t, size, "outfit-500"), s.width(sub, size*.68, "inter-400") if sub else 0)+62; X = min(X, 1885-wd) if sg > 0 else max(X, 35+wd); Y = clamp(Y, 60, 1000)
        s.dot(x, y, 4.5, a, c); s.line(x, y, X, Y, a*.9, c); s.line(X, Y, X+sg*20, Y, a*.9, c); b = ss(.35, 1, a)
        w = max(s.width(t, size, "outfit-500"), s.width(sub, size*.68, "inter-400") if sub else 0); x0 = X+sg*38-(0 if sg > 0 else w); s.c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(x0-16, Y-size*.72, x0+w+16, Y+size*(1.52 if sub else .72)), 12, 12), skia.Paint(Color=col("#0a0614", .5*b), AntiAlias=True))
        s.text(t, X+sg*38, Y+size*.35, size, b, "#ffffff", "outfit-500", al)
        if sub: s.text(sub, X+sg*38, Y+size*.35+size*.92, size*.68, b*.85, "#d5dcec", "inter-400", al)
    def chapter(s, n, t, a):
        if a <= .003: return
        x = 84; s.text(n, x, 104, 25, a, "#ffb347", "outfit-600", track=2); s.text(t.upper(), x+52, 104, 25, a*.95, "#ffffff", "outfit-500", track=4); s.line(x, 124, x+52+ (s.width(t.upper(), 25, "outfit-500", 4))*se(0, 1, a), 124, a*.35, w=1.5)
    def caption(s, t, a, y=960, size=40, sub=None, c="#ffffff"):
        if a <= .003: return
        w = s.width(t, size, "outfit-500")/2; s.c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(960-w-28, y-size*1.12, 960+w+28, y+size*.5), 14, 14), skia.Paint(Color=col("#0a0614", .55*a), AntiAlias=True))
        s.text(t, 960, y, size, a, c, "outfit-500", "c")
        if sub: s.text(sub, 960, y+size*1.05, size*.62, a*.85, "#d5dcec", "inter-400", "c")
    def fade(s, a, c="#000000"):
        if a > .003: s.c.drawRect(skia.Rect.MakeWH(1920, 1080), skia.Paint(Color=col(c, a)))
