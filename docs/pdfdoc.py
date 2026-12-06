"""Tiny matplotlib-only PDF layout helper (headings, wrapped text, mathtext equations, tables, images)."""
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "DejaVu Serif"

W, H = 8.27, 11.69
ML, MR, MT, MB = 0.8, 0.8, 0.75, 0.75


class Doc:
    def __init__(self, path, title_footer=""):
        self.pdf = PdfPages(path)
        self.footer = title_footer
        self.page = 0
        self._new_page()

    def _new_page(self):
        if self.page:
            self._finish_page()
        self.fig = plt.figure(figsize=(W, H))
        self.r = self.fig.canvas.get_renderer()
        self.y = H - MT
        self.page += 1

    def _finish_page(self):
        self.fig.text(W / 2 / W, 0.35 / H, f"{self.footer}   |   page {self.page}",
                      ha="center", va="bottom", fontsize=7.5, color="0.4")
        self.pdf.savefig(self.fig)
        import os
        if os.environ.get("PDFDOC_PNG"):
            self.fig.savefig(os.path.join(os.environ["PDFDOC_PNG"], f"page{self.page:02d}.png"), dpi=80)
        plt.close(self.fig)

    def _place(self, x, s, ha="left", **kw):
        t = self.fig.text(x / W, self.y / H, s, ha=ha, va="top", **kw)
        bb = t.get_window_extent(self.r)
        h = bb.height / self.fig.dpi
        if self.y - h < MB:
            t.remove()
            self._new_page()
            t = self.fig.text(x / W, self.y / H, s, ha=ha, va="top", **kw)
            h = t.get_window_extent(self.r).height / self.fig.dpi
        self.y -= h
        return h

    def space(self, d=0.08):
        self.y -= d

    def need(self, d):
        if self.y - d < MB:
            self._new_page()

    def title(self, s, sub=None):
        self._place(W / 2, s, ha="center", fontsize=17, weight="bold")
        if sub:
            self.space(0.08)
            self._place(W / 2, sub, ha="center", fontsize=10, color="0.25")
        self.space(0.2)

    def h1(self, s):
        self.need(0.9)
        self.space(0.18)
        self._place(ML, s, fontsize=13.5, weight="bold", color="#1f3b6f")
        self.fig.add_artist(plt.Line2D([ML / W, (W - MR) / W], [(self.y - 0.04) / H] * 2,
                                       color="#1f3b6f", lw=0.8))
        self.space(0.12)

    def h2(self, s):
        self.need(0.6)
        self.space(0.1)
        self._place(ML, s, fontsize=11, weight="bold")
        self.space(0.05)

    def p(self, s, size=9.6, width=96, indent=0.0, color="black", style="normal"):
        for para in s.split("\n"):
            lines = textwrap.wrap(para, width=int(width - indent * 14)) or [""]
            for ln in lines:
                self._place(ML + indent, ln, fontsize=size, color=color, style=style)
                self.space(0.025)
        self.space(0.05)

    def bullets(self, items, size=9.4):
        for it in items:
            lines = textwrap.wrap(it, width=92)
            for k, ln in enumerate(lines):
                self._place(ML + 0.15, ("•  " if k == 0 else "    ") + ln, fontsize=size)
                self.space(0.02)
        self.space(0.05)

    def eq(self, s, tag=None, size=12.5):
        s = s.replace(r"\frac", r"\dfrac")
        self.space(0.06)
        y0 = self.y
        h = self._place(W / 2, s, ha="center", fontsize=size)
        if tag:
            self.fig.text((W - MR) / W, (self.y + h / 2) / H, tag, ha="right", va="center",
                          fontsize=8, color="#7a3b00")
        self.space(0.08)

    def src(self, s):
        self._place(ML + 0.3, "Source: " + s, fontsize=8.3, color="#7a3b00", style="italic")
        self.space(0.08)

    def flag(self, s):
        lines = textwrap.wrap("ASSUMPTION / OUTSIDE THE SLIDES: " + s, width=100)
        for ln in lines:
            self._place(ML + 0.3, ln, fontsize=8.3, color="#b00020")
            self.space(0.015)
        self.space(0.08)

    def table(self, rows, cols_x, size=8.6, header=True):
        """rows: list of tuples of strings; cols_x: x positions (in) relative to ML."""
        for i, row in enumerate(rows):
            wraps = []
            for j, cell in enumerate(row):
                wdt = ((cols_x[j + 1] if j + 1 < len(cols_x) else W - ML - MR) - cols_x[j]) * 14.5
                wraps.append(textwrap.wrap(cell, width=max(int(wdt), 8)) or [""])
            n = max(len(w) for w in wraps)
            self.need(n * 0.17 + 0.05)
            y_top = self.y
            for j, w in enumerate(wraps):
                self.y = y_top
                for ln in w:
                    self._place(ML + cols_x[j], ln, fontsize=size,
                                weight="bold" if (header and i == 0) else "normal")
                    self.space(0.01)
            self.y = y_top - n * (size / 72 * 1.25 + 0.01) - 0.04
            self.fig.add_artist(plt.Line2D([ML / W, (W - MR) / W], [(self.y + 0.02) / H] * 2,
                                           color="0.8", lw=0.5))
        self.space(0.08)

    def image(self, path, width_in=6.6):
        img = mpimg.imread(path)
        h_in = width_in * img.shape[0] / img.shape[1]
        self.need(h_in + 0.1)
        x0 = (W - width_in) / 2
        ax = self.fig.add_axes([x0 / W, (self.y - h_in) / H, width_in / W, h_in / H])
        ax.imshow(img); ax.axis("off")
        self.y -= h_in + 0.1

    def close(self):
        self._finish_page()
        self.pdf.close()
