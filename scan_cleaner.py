# -*- coding: utf-8 -*-
"""
扫描件净化工具 (Scan Cleaner)  v1.0
------------------------------------------------
把灰底、发黄、有脏点、微歪的黑白扫描件，批量处理成"复印机效果"的
高对比纯黑白页面，直接输出可打印的 PDF / TIFF / PNG。

用法：
    图形界面：python scan_cleaner.py   或  pythonw scan_cleaner.py
    命令行：  python scan_cleaner.py --cli -i 输入目录 -o 输出目录

处理流程（每一步都可以在界面上调）：
    1. 背景校正      —— 抹掉扫描/拍照造成的灰底、阴影、明暗不均
    2. 对比增强      —— 拉开黑白差距
    3. 自动纠偏      —— 按文字行的投影峰值找角度，把整页摆正
    4. 二值化        —— Otsu / Sauvola / 固定阈值，纯黑纯白，无灰阶
                       灰度模式则跳过二值化，保留笔画的深浅过渡
    5. 去杂点        —— 按面积剔除灰尘、扫描噪点、订书孔
    6. 笔画修整      —— 加粗或减细，模仿复印机的笔画表现
    7. 自动裁边      —— 切掉多余白边，只留内容
    8. 统一 A4       —— 所有页统一版心与页边距，打印时不会一页大一小
"""

from __future__ import annotations

import os
import re
import sys
import json
import time
import queue
import threading
import traceback
from dataclasses import dataclass, asdict, fields

import numpy as np
import cv2
from PIL import Image

APP_NAME = "扫描件净化工具"
VERSION = "1.4"


def _app_dir() -> str:
    """打包成 exe 后 __file__ 指向临时解包目录，参数要存到 exe 所在位置。"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


PARAM_FILE = os.path.join(_app_dir(), "参数.json")
LOG_FILE = os.path.join(_app_dir(), "运行日志.txt")


def _log(msg: str):
    """写运行日志，出问题时能看清卡在哪一步。写不进去就算了。"""
    try:
        line = "%s  %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
    except Exception:
        pass

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".jfif"}
PDF_EXTS = {".pdf"}

# 默认输出：原图所在文件夹下建这个子文件夹
OUT_SUBDIR = "扫描件净化输出"

# cv2 在中文路径下读写会失败，统一走 imdecode / imencode
def _imread_unicode(path: str, flags=cv2.IMREAD_COLOR):
    buf = np.fromfile(path, dtype=np.uint8)
    if buf.size == 0:
        raise IOError(f"文件为空或无法读取: {path}")
    return cv2.imdecode(buf, flags)


# =========================== 参数 ===========================

@dataclass
class Params:
    bg_strength: int = 70        # 背景校正强度 0-100
    contrast: int = 55           # 对比增强 0-100
    method: str = "otsu"         # otsu | sauvola | fixed | gray（灰度，不二值化）
    bias: int = 0                # 阈值偏移 -40..40（正数=更白、字更细）
    noise: int = 35              # 去杂点 0-100
    weight: int = 0              # 笔画 -2..2（正=加粗）
    deskew: bool = True          # 自动纠偏
    autocrop: bool = False       # 自动裁边（默认关，保留原始页边）
    a4: bool = False             # 统一 A4 版心（默认关，不缩放不补边）
    margin_mm: float = 12.0      # 页边距（A4 模式生效）
    dpi: int = 300               # 输出分辨率
    out_mode: str = "src"        # src=原文件所在文件夹, custom=指定文件夹
    out_dir: str = ""            # 指定文件夹路径
    out_fmt: int = 0             # 输出格式下拉索引

    def copy(self) -> "Params":
        return Params(**asdict(self))

    @classmethod
    def load(cls) -> "Params":
        try:
            with open(PARAM_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            valid = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in data.items() if k in valid})
        except Exception:
            return cls()

    def save(self):
        try:
            with open(PARAM_FILE, "w", encoding="utf-8") as f:
                json.dump(asdict(self), f, ensure_ascii=False, indent=2)
        except Exception:
            pass


# =========================== 核心算法 ===========================

def _to_gray(img) -> np.ndarray:
    if img is None:
        raise ValueError("空图像")
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _estimate_background(gray: np.ndarray) -> np.ndarray:
    """用大面积形态学闭运算估计"纸张底色"，文字会被填平，只留照明不均。"""
    h, w = gray.shape
    scale = 900.0 / max(h, w)
    if scale < 1.0:
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        small = gray

    k = int(min(small.shape) * 0.06) | 1
    k = max(5, min(k, 101))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (0, 0), max(1.0, k / 4.0))
    if bg.shape != gray.shape:
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    return bg


def _flatten(gray: np.ndarray, p: Params) -> np.ndarray:
    """背景校正 + 对比拉伸"""
    g = gray.astype(np.float32)
    if p.bg_strength > 0:
        bg = _estimate_background(gray).astype(np.float32)
        bg = np.maximum(bg, 1.0)
        flat = np.clip(g / bg * 255.0, 0, 255)
        s = p.bg_strength / 100.0
        g = g * (1.0 - s) + flat * s

    g = np.clip(g, 0, 255)

    if p.contrast > 0:
        lo = float(np.percentile(g, 1.0))
        hi = float(np.percentile(g, 99.0))
        if hi - lo > 5:
            stretched = np.clip((g - lo) * 255.0 / (hi - lo), 0, 255)
            c = p.contrast / 100.0
            g = g * (1.0 - c) + stretched * c

    return np.clip(g, 0, 255).astype(np.uint8)


def _estimate_skew(gray: np.ndarray, max_angle: float = 5.0) -> float:
    """按行投影的锐度找倾斜角：文字行越水平，行投影的起伏越剧烈。"""
    h, w = gray.shape
    scale = 700.0 / max(h, w)
    if scale < 1.0:
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        small = gray

    _, binimg = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    text = binimg < 128
    rows = np.where(text.any(axis=1))[0]
    cols = np.where(text.any(axis=0))[0]
    if len(rows) < 20 or len(cols) < 20:
        return 0.0
    small = binimg[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    hh, ww = small.shape
    if hh < 20 or ww < 20:
        return 0.0
    center = (ww / 2.0, hh / 2.0)

    def score(angle: float) -> float:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot = cv2.warpAffine(small, M, (ww, hh),
                             flags=cv2.INTER_NEAREST, borderValue=255)
        proj = (rot < 128).sum(axis=1).astype(np.float32)
        if proj.size < 3:
            return 0.0
        return float(np.sum(np.diff(proj) ** 2))

    coarse = np.arange(-max_angle, max_angle + 1e-6, 0.5)
    best = max(coarse, key=score)
    fine = np.arange(best - 0.5, best + 0.5 + 1e-6, 0.1)
    best = max(fine, key=score)
    return float(best)


def _rotate(img: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.05:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def _sauvola(gray: np.ndarray, window: int, k: float = 0.2, r: float = 128.0) -> np.ndarray:
    window = max(3, window | 1)
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (window, window), normalize=True,
                         borderType=cv2.BORDER_REFLECT)
    sq = cv2.boxFilter(g * g, -1, (window, window), normalize=True,
                       borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(sq - mean * mean, 0.0))
    thr = mean * (1.0 + k * (std / r - 1.0))
    return np.where(g > thr, 255, 0).astype(np.uint8)


def _binarize(gray: np.ndarray, p: Params, work_dpi: float) -> np.ndarray:
    if p.method == "sauvola" or p.method == "gray":
        win = int(work_dpi / 300.0 * 31) | 1
        k = 0.20 - p.bias * 0.004          # bias 越大 → k 越小 → 越白
        return _sauvola(gray, win, k)
    if p.method == "fixed":
        thr = int(np.clip(128 + p.bias * 2, 1, 254))
        return np.where(gray > thr, 255, 0).astype(np.uint8)
    # Otsu（默认）
    thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = float(np.clip(thr + p.bias, 1, 254))
    return np.where(gray > thr, 255, 0).astype(np.uint8)


def _despeckle(binary: np.ndarray, min_area_px: float) -> np.ndarray:
    if min_area_px <= 1.0:
        return binary
    text = (binary < 128).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(text, 8, cv2.CV_32S)
    if n <= 1:
        return binary
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, dtype=bool)
    keep[1:] = areas[1:] >= min_area_px
    mask = keep[labels]
    return np.where(mask, 0, 255).astype(np.uint8)


def _isolated_mask(binary: np.ndarray, dpi: float,
                   max_area_mm2: float = 3.0, gap_mm: float = 5.0) -> np.ndarray:
    """标出"又小又孤零零"的墨迹像素（True = 该删）。二值、灰度两条路都用它。"""
    text = (binary < 128).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(text, 8, cv2.CV_32S)
    out = np.zeros(text.shape, dtype=bool)
    if n <= 2:
        return out

    limit = max_area_mm2 * (dpi / 25.4) ** 2
    areas = stats[:, cv2.CC_STAT_AREA]
    cand = np.where(areas < limit)[0]
    cand = cand[cand > 0]
    if cand.size == 0:
        return out

    gap = max(2, int(round(gap_mm / 25.4 * dpi)))
    H, W = text.shape

    # 用积分图加速：候选外扩 gap 的窗口里，墨迹像素总数 == 它自己的面积，
    # 就说明窗口内没有别的墨迹（候选自身完全落在窗口内）。
    integ = cv2.integral(text, sdepth=cv2.CV_32S)
    xs = stats[cand, cv2.CC_STAT_LEFT]
    ys = stats[cand, cv2.CC_STAT_TOP]
    ws = stats[cand, cv2.CC_STAT_WIDTH]
    hs = stats[cand, cv2.CC_STAT_HEIGHT]
    x0 = np.maximum(0, xs - gap)
    y0 = np.maximum(0, ys - gap)
    x1 = np.minimum(W, xs + ws + gap)
    y1 = np.minimum(H, ys + hs + gap)
    sums = (integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0])
    remove = cand[sums == areas[cand]]
    if remove.size:
        out = np.isin(labels, remove)
    return out


def _drop_isolated(binary: np.ndarray, dpi: float,
                   max_area_mm2: float = 3.0, gap_mm: float = 5.0) -> np.ndarray:
    """删掉"又小又孤零零"的斑点（灰尘、污渍、磕碰印）。

    判据：面积小于 max_area_mm2，且自身外扩 gap_mm 的范围内没有任何别的墨迹。
    正文里的小字、标点都紧挨着别的字，不会被误删。
    """
    mask = _isolated_mask(binary, dpi, max_area_mm2, gap_mm)
    if not mask.any():
        return binary
    res = binary.copy()
    res[mask] = 255
    return res


def _levels(g: np.ndarray) -> np.ndarray:
    """灰度模式的"色阶"：纸面推到纯白、笔画核心推到黑，中间的过渡灰保留。

    白点取 25% 分位（纸上绝大多数像素都在这儿，正文覆盖率通常不到 10%），
    黑点取 0.3% 分位。这样纸是真白（打印省墨、不发灰），
    笔画边缘的深浅过渡一个像素都不丢——这正是灰度模式要的东西。
    """
    bp = float(np.percentile(g, 0.3))
    wp = float(np.percentile(g, 25.0))
    if wp < 120.0:                       # 整页偏暗（拍照欠曝）时退一步，免得整幅过曝
        wp = float(np.percentile(g, 60.0))
    if wp - bp < 20.0:
        return g
    out = (g.astype(np.float32) - bp) * (255.0 / (wp - bp))
    return np.clip(out, 0, 255).astype(np.uint8)


def _row_bands(binimg: np.ndarray, min_frac: float = 0.008,
               merge_gap: int = 4) -> list:
    """找出"正文行"的纵向范围（y0, y1）。

    一行的墨迹量要达到页宽的 0.8% 才算正文，零星灰尘凑不够；
    行内的小空隙并成同一行，避免把同一行字切成好几段。
    """
    text = binimg < 128
    h, w = text.shape
    rows = text.sum(axis=1)
    need = max(4, int(w * min_frac))
    on = rows >= need
    bands = []
    y = 0
    while y < h:
        if not on[y]:
            y += 1
            continue
        y0 = y
        gap = 0
        while y < h:
            if on[y]:
                gap = 0
            else:
                gap += 1
                if gap > merge_gap:
                    break
            y += 1
        bands.append((y0, max(y0, y - gap)))
    return bands


def _offtext_specks(binimg: np.ndarray, dpi: float,
                    max_area_mm2: float = 2.0,
                    max_side_mm: float = 1.5) -> np.ndarray:
    """正文行以外的小污渍（灰尘、霉点、纸屑）：True = 该删。

    只动同时满足"不在任何文字行的纵向范围内 + 面积小 + 个头小"的连通域，
    所以正文、标点、表格线、页边页码都不会碰到；
    页边和段落空白处的零星杂点会被清掉。
    """
    text = (binimg < 128).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(text, 8, cv2.CV_32S)
    out = np.zeros(text.shape, dtype=bool)
    if n <= 1:
        return out

    bands = _row_bands(binimg)
    if not bands:
        return out

    areas = stats[:, cv2.CC_STAT_AREA]
    cy = stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT] / 2.0
    inside = np.zeros(n, dtype=bool)
    for y0, y1 in bands:
        inside |= (cy >= y0 - 2) & (cy <= y1 + 2)

    limit = max_area_mm2 * (dpi / 25.4) ** 2
    side = max_side_mm * (dpi / 25.4)
    long_side = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    kill = (~inside) & (areas < limit) & (long_side <= side)
    kill[0] = False
    if kill.any():
        out = np.isin(labels, np.where(kill)[0])
    return out


def _offtext_specks_apply(binimg: np.ndarray, dpi: float, noise: int) -> np.ndarray:
    """把"正文行之外的小污渍"抹白（去杂点为 0 时不做）。"""
    if noise <= 0:
        return binimg
    mask = _offtext_specks(binimg, dpi)
    if not mask.any():
        return binimg
    res = binimg.copy()
    res[mask] = 255
    return res


def _clean_gray(g: np.ndarray, p: Params, dpi: float) -> np.ndarray:
    """灰度模式去噪：只抹掉灰尘、噪点、孤立斑点，笔画灰阶（抗锯齿边缘）原样保留。"""
    if p.noise <= 0:
        return g
    det = _binarize(g, p, dpi)          # 只用来"找"杂点，不参与输出
    min_px = (p.noise / 100.0) ** 2 * 6.0 * (dpi / 25.4) ** 2

    rem = _isolated_mask(det, dpi)
    rem = rem | _offtext_specks(det, dpi)

    # 浅灰色的小污点（比墨迹淡，但印出来是脏斑）：正文行以外的一并抹掉
    faint = np.where(g < 235, 0, 255).astype(np.uint8)
    rem = rem | _offtext_specks(faint, dpi, max_area_mm2=1.5, max_side_mm=1.2)

    # 极小碎点哪怕贴着字也算噪点：面积不到去杂点门槛的一半就抹掉
    text = (det < 128).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(text, 8, cv2.CV_32S)
    if n > 1:
        areas = stats[:, cv2.CC_STAT_AREA]
        tiny = np.zeros(n, dtype=bool)
        tiny[1:] = areas[1:] < max(6.0, min_px * 0.5)
        rem = rem | tiny[labels]

    if not rem.any():
        return g
    # 杂点边缘还有一圈浅灰"晕"，只抹核心会留空心白圈；把外扩一圈的浅灰一起抹白。
    # 只吃 g>170 的浅色像素，所以不会啃到笔画。
    halo = cv2.dilate(rem.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1).astype(bool)
    rem = rem | (halo & (g > 170))
    out = g.copy()
    out[rem] = 255
    return out


def _stroke(binary: np.ndarray, weight: int) -> np.ndarray:
    if weight == 0:
        return binary
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if weight > 0:                      # 黑字加粗 = 腐蚀白底
        return cv2.erode(binary, k, iterations=min(weight, 2))
    return cv2.dilate(binary, k, iterations=min(-weight, 2))


def _crop_content(binary: np.ndarray) -> np.ndarray:
    text = binary < 128
    rows = np.where(text.any(axis=1))[0]
    cols = np.where(text.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return binary
    y0, y1 = rows[0], rows[-1] + 1
    x0, x1 = cols[0], cols[-1] + 1
    if (y1 - y0) < 10 or (x1 - x0) < 10:
        return binary
    return binary[y0:y1, x0:x1]


def _fit_a4(binary: np.ndarray, dpi: float, margin_mm: float,
            gray: bool = False) -> np.ndarray:
    W = int(round(210.0 / 25.4 * dpi))
    H = int(round(297.0 / 25.4 * dpi))
    m = int(round(max(0.0, margin_mm) / 25.4 * dpi))
    box_w = max(10, W - 2 * m)
    box_h = max(10, H - 2 * m)

    h, w = binary.shape
    s = min(box_w / float(w), box_h / float(h))
    nw = max(1, int(round(w * s)))
    nh = max(1, int(round(h * s)))
    res = cv2.resize(binary, (nw, nh), interpolation=cv2.INTER_AREA)
    if not gray:
        res = np.where(res > 127, 255, 0).astype(np.uint8)

    canvas = np.full((H, W), 255, dtype=np.uint8)
    x = (W - nw) // 2
    y = (H - nh) // 2
    canvas[y:y + nh, x:x + nw] = res
    return canvas


def is_gray_out(p: Params) -> bool:
    """当前是否灰度模式（不做二值化，输出 8 位灰阶）。"""
    return p.method == "gray"


def process_gray(gray: np.ndarray, p: Params, work_dpi: float | None = None,
                 fast: bool = False) -> np.ndarray:
    """单页处理主流程。二值模式返回 0/255，灰度模式返回 0-255 灰阶。"""
    dpi = float(work_dpi if work_dpi else p.dpi)
    gray_out = is_gray_out(p)

    norm = _flatten(gray, p)
    if gray_out:
        # 第二遍只做背景除法（不再拉对比），把大范围阴影、书脊暗带压平
        p2 = p.copy()
        p2.contrast = 0
        norm = _flatten(norm, p2)
        norm = _levels(norm)

    if p.deskew:
        angle = _estimate_skew(norm)
        if abs(angle) >= 0.1:
            norm = _rotate(norm, angle)

    if gray_out:
        # 预览也走一遍去噪，否则缩略图看着干净、实际输出有杂点
        out = _clean_gray(norm, p, dpi)
    else:
        out = _binarize(norm, p, dpi)
        if not fast:
            area_mm2 = (p.noise / 100.0) ** 2 * 6.0
            min_px = area_mm2 * (dpi / 25.4) ** 2
            out = _despeckle(out, min_px)
            out = _drop_isolated(out, dpi)
            out = _offtext_specks_apply(out, dpi, p.noise)
            out = _stroke(out, p.weight)

    if p.autocrop:
        out = _crop_content(out)

    if not fast and p.a4:
        out = _fit_a4(out, dpi, p.margin_mm, gray=gray_out)

    return out


def make_preview(path: str, p: Params, max_side: int = 1000):
    """生成预览用的一对图：原图（缩小）与处理后。只取第一页。"""
    pages = _load_pages(path, limit=1)
    gray = pages[0][0]
    h, w = gray.shape
    scale = max_side / float(max(h, w))
    if scale < 1.0:
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        small = gray
    work_dpi = p.dpi * (small.shape[1] / float(w))
    out = process_gray(small, p, work_dpi=work_dpi)
    return Image.fromarray(small, mode="L"), Image.fromarray(out, mode="L"), (w, h)


def make_preview_full(path: str, p: Params):
    """按输出分辨率原样处理一页，用于 1:1（100%）查看细节。

    走的是和批量输出完全相同的参数，所以看到的就是打印出来的像素。
    """
    pages = _load_pages(path, limit=1)
    gray = pages[0][0]
    h, w = gray.shape
    out = process_gray(gray, p)
    return Image.fromarray(gray, mode="L"), Image.fromarray(out, mode="L"), (w, h)


def ink_bbox(im: Image.Image):
    """内容块外框（用于两栏按内容对齐）。

    按行/列的墨迹密度取"文字主体"的范围：先按 1% 密度找，
    太稀疏的页面退到 0.2%，还找不到就用整幅。这样原图上的零星
    灰尘、边缘脏印不会把框撑成整页，两栏才对得上同一处文字。
    """
    arr = np.asarray(im.convert("L"))
    mask = arr < 128
    h, w = mask.shape
    rows = mask.sum(axis=1)
    cols = mask.sum(axis=0)

    for frac in (0.01, 0.002):
        rt = max(3, int(w * frac))
        ct = max(3, int(h * frac))
        rs = np.where(rows >= rt)[0]
        cs = np.where(cols >= ct)[0]
        if len(rs) and len(cs):
            return (int(cs[0]), int(rs[0]), int(cs[-1]) + 1, int(rs[-1]) + 1)

    return (0, 0, im.size[0], im.size[1])


# =========================== 输入 / 输出 ===========================

def iter_pages(path: str):
    """逐页流式产出 (灰度图, 页码说明, 序号, 总页数)。

    逐页渲染，避免把整份 PDF 一次性读进内存导致大文件卡死。
    """
    ext = os.path.splitext(path)[1].lower()

    if ext in PDF_EXTS:
        try:
            import pymupdf
        except ImportError:
            try:
                import fitz as pymupdf
            except ImportError:
                raise RuntimeError("缺少 pymupdf，无法读取 PDF。请运行：pip install pymupdf")
        doc = pymupdf.open(path)
        try:
            total = doc.page_count
            for i in range(total):
                pix = doc[i].get_pixmap(dpi=300, colorspace=pymupdf.csGRAY)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width)
                yield arr.copy(), f"第{i + 1}页", i + 1, total
        finally:
            doc.close()
        return

    if ext in {".tif", ".tiff"}:
        try:
            with Image.open(path) as im:
                n = getattr(im, "n_frames", 1)
                if n > 1:
                    for i in range(n):
                        im.seek(i)
                        yield np.array(im.convert("L")), f"第{i + 1}页", i + 1, n
                    return
        except Exception:
            pass

    img = _imread_unicode(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取图片: {path}")
    yield _to_gray(img), "", 1, 1


def _load_pages(path: str, limit: int | None = None):
    """返回 [(灰度图, 说明)]，支持图片、多页 TIFF、PDF。

    limit: 只取前 N 页（预览用，避免把整份 PDF 全渲染一遍）
    """
    out = []
    for gray, tag, i, _total in iter_pages(path):
        out.append((gray, tag))
        if limit is not None and len(out) >= limit:
            break
    return out


def _to_pil(binary: np.ndarray, gray: bool = False) -> Image.Image:
    im = Image.fromarray(binary, mode="L")
    if gray:
        return im
    return im.convert("1", dither=Image.Dither.NONE)


def _save_pdf(images, path: str, dpi: int):
    if not images:
        return
    first, rest = images[0], images[1:]
    if rest:
        first.save(path, "PDF", save_all=True, append_images=rest,
                   resolution=float(dpi), optimize=True)
    else:
        first.save(path, "PDF", resolution=float(dpi), optimize=True)


def _unique_path(path: str) -> str:
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    i = 2
    while os.path.exists(f"{base}_{i}{ext}"):
        i += 1
    return f"{base}_{i}{ext}"


def collect_files(paths):
    """把传入的文件夹展开成文件列表，保持自然排序（1,2,10 而不是 1,10,2）。"""
    out = []
    for p in paths:
        if os.path.isdir(p):
            for name in sorted(os.listdir(p), key=_natural_key):
                fp = os.path.join(p, name)
                if os.path.isfile(fp) and os.path.splitext(fp)[1].lower() in (IMG_EXTS | PDF_EXTS):
                    out.append(fp)
        elif os.path.isfile(p):
            out.append(p)
    return out


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def run_batch(files, out_dir, p: Params, fmt="pdf", merge=True,
              progress=None, log=None, cancel=None):
    """
    批量处理。fmt: pdf | tiff | png
    out_dir 传 None 表示输出到每个源文件自己的文件夹。
    返回 (输出文件列表, 失败列表)
    """
    produced, failed = [], []
    merged_images = []
    merged_dir = None
    total = len(files)
    _log(f"批次开始 {total} 个文件 | 输出={'各源文件目录' if not out_dir else out_dir}"
         f" | 格式={fmt} | 合并={merge} | dpi={p.dpi} | 方法={p.method}")

    for idx, path in enumerate(files):
        if cancel and cancel():
            if log:
                log("已取消")
            _log("已取消")
            break

        name = os.path.basename(path)
        # 默认输出到「原图所在文件夹\扫描件净化输出」，不跟原图混在一起
        cur_out = out_dir if out_dir else os.path.join(
            os.path.dirname(os.path.abspath(path)), OUT_SUBDIR)
        try:
            os.makedirs(cur_out, exist_ok=True)
        except Exception as e:
            failed.append((path, f"无法创建输出目录：{e}"))
            _log(f"  [{idx + 1}/{total}] 建目录失败 {cur_out}: {e}")
            continue
        if merged_dir is None:
            merged_dir = cur_out

        _log(f"  [{idx + 1}/{total}] {path} -> {cur_out}")
        if log:
            log(f"[{idx + 1}/{total}] {name}")
        gray_out = is_gray_out(p)
        try:
            t0 = time.time()
            npage = 1
            pi = 0
            for pi, (gray, tag, _i, npage) in enumerate(iter_pages(path), 1):
                if cancel and cancel():
                    break
                if npage > 1 and log:
                    log(f"    第 {pi}/{npage} 页")
                binary = process_gray(gray, p)
                if merge and fmt == "pdf":
                    merged_images.append(_to_pil(binary, gray_out))
                else:
                    stem = os.path.splitext(name)[0]
                    if tag:
                        stem = f"{stem}_{tag}"
                    ext = {"pdf": ".pdf", "tiff": ".tif", "png": ".png", "jpg": ".jpg"}[fmt]
                    out_path = _unique_path(os.path.join(cur_out, stem + "_净化" + ext))
                    im = _to_pil(binary, gray_out)
                    if fmt == "pdf":
                        im.save(out_path, "PDF", resolution=float(p.dpi))
                    elif fmt == "tiff":
                        if gray_out:
                            im.save(out_path, "TIFF", compression="tiff_lzw",
                                    dpi=(p.dpi, p.dpi))
                        else:
                            im.save(out_path, "TIFF", compression="group4",
                                    dpi=(p.dpi, p.dpi))
                    elif fmt == "jpg":
                        if gray_out:
                            im.save(out_path, "JPEG", quality=92,
                                    subsampling=0, dpi=(p.dpi, p.dpi))
                        else:
                            im.convert("L").save(out_path, "JPEG", quality=95,
                                                 subsampling=0, dpi=(p.dpi, p.dpi))
                    else:
                        im.save(out_path, "PNG", dpi=(p.dpi, p.dpi))
                    produced.append(out_path)
                    _log(f"      写入 {out_path}")
            if log:
                log(f"    完成 {time.time() - t0:.1f}s")
            _log(f"      页数 {pi}，用时 {time.time() - t0:.1f}s")
        except Exception as e:
            failed.append((path, str(e)))
            _log(f"      失败：{type(e).__name__}: {e}")
            if log:
                log(f"    失败：{e}")

        if progress:
            progress(int((idx + 1) * 100 / max(total, 1)))

    if merge and fmt == "pdf" and merged_images:
        target = merged_dir or out_dir or os.getcwd()
        out_path = _unique_path(os.path.join(target, "净化合并.pdf"))
        _save_pdf(merged_images, out_path, p.dpi)
        produced.append(out_path)
        _log(f"合并输出：{out_path}（共 {len(merged_images)} 页）")
        if log:
            log(f"合并输出：{out_path}（共 {len(merged_images)} 页）")

    _log(f"批次结束：成功 {len(produced)}，失败 {len(failed)}")
    return produced, failed


def _emit(msg):
    try:
        print(msg)
    except Exception:
        pass


class BatchRunner:
    """后台线程跑批量处理，界面线程用 pump() 收事件。

    单独成类的好处：可以直接脱离界面测试同一条代码路径。
    """

    def __init__(self):
        self.q = queue.Queue()
        self.cancelled = False
        self.running = False

    def start(self, files, out_dir, p, fmt, merge):
        self.cancelled = False
        self.running = True
        q = self.q

        def worker():
            try:
                produced, failed = run_batch(
                    files, out_dir, p, fmt=fmt, merge=merge,
                    progress=lambda v: q.put(("prog", v)),
                    log=lambda m: q.put(("log", m)),
                    cancel=lambda: self.cancelled)
                q.put(("done", (list(produced), list(failed))))
            except BaseException:
                _log("线程异常：\n" + traceback.format_exc())
                q.put(("err", traceback.format_exc()))

        t = threading.Thread(target=worker, daemon=True)
        t.start()

    def cancel(self):
        self.cancelled = True

    def pump(self):
        """取出当前所有待处理事件；遇到 done/err 就把 running 置 False。"""
        events = []
        while True:
            try:
                events.append(self.q.get_nowait())
            except Exception:
                break
        if any(k in ("done", "err") for k, _ in events):
            self.running = False
        return events


# =========================== 命令行 ===========================

def cli_main(argv):
    import argparse
    ap = argparse.ArgumentParser(description=f"{APP_NAME} v{VERSION}")
    ap.add_argument("--cli", action="store_true", help="命令行模式")
    ap.add_argument("-i", "--input", nargs="+", required=True, help="文件或文件夹")
    ap.add_argument("-o", "--output", default=None,
                    help="输出目录，省略则输出到每个源文件所在文件夹")
    ap.add_argument("-f", "--format", default="pdf",
                    choices=["pdf", "tiff", "png", "jpg"])
    ap.add_argument("--no-merge", action="store_true", help="不合并，每张单独输出")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--bias", type=int, default=0, help="阈值偏移，正数更白")
    ap.add_argument("--noise", type=int, default=35, help="去杂点 0-100")
    ap.add_argument("--weight", type=int, default=0, help="笔画 -2..2")
    ap.add_argument("--bg", type=int, default=70, help="背景校正强度 0-100")
    ap.add_argument("--contrast", type=int, default=55)
    ap.add_argument("--method", default="otsu",
                    choices=["otsu", "sauvola", "fixed", "gray"],
                    help="gray = 灰度模式，不二值化")
    ap.add_argument("--crop", action="store_true", help="开启自动裁边（默认关）")
    ap.add_argument("--a4", action="store_true", help="开启统一 A4（默认关）")
    ap.add_argument("--no-deskew", action="store_true", help="关闭自动纠偏")
    args = ap.parse_args(argv)

    p = Params(dpi=args.dpi, bias=args.bias, noise=args.noise, weight=args.weight,
               bg_strength=args.bg, contrast=args.contrast, method=args.method,
               deskew=not args.no_deskew, autocrop=args.crop, a4=args.a4)

    files = collect_files(args.input)
    if not files:
        _emit("没有找到可处理的文件")
        return 1
    _emit(f"共 {len(files)} 个文件，输出到 "
          f"{args.output or '各源文件所在文件夹'}")
    produced, failed = run_batch(files, args.output, p, fmt=args.format,
                                 merge=not args.no_merge, log=_emit)
    _emit(f"\n完成：{len(produced)} 个输出，{len(failed)} 个失败")
    for path, err in failed:
        _emit(f"  × {os.path.basename(path)}: {err}")
    return 0


# =========================== 图形界面 ===========================

def gui_main(initial_files=None):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import ImageTk

    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    root = tk.Tk()
    root.title(f"{APP_NAME} v{VERSION}")
    root.geometry("1240x820")
    root.minsize(1040, 700)

    style = ttk.Style()
    try:
        style.theme_use("vista")
    except Exception:
        pass
    base_font = ("Microsoft YaHei UI", 10)
    style.configure(".", font=base_font)
    style.configure("Hint.TLabel", foreground="#666666", font=("Microsoft YaHei UI", 9))
    style.configure("Go.TButton", font=("Microsoft YaHei UI", 11, "bold"), padding=(18, 8))

    state = {
        "files": [],
        "current": None,          # 当前预览的文件
        "preview_src": None,      # PIL 原图（缩放后）
        "preview_out": None,      # PIL 处理后
        "tk_src": None,
        "tk_out": None,
        "busy": False,
        "cancel": False,
        "tick": 0.0,
        "runner": None,
        # 预览缩放/拖动
        "zoom": "fit",            # fit | 1 | 2
        "pan": [0.0, 0.0],        # 图像像素坐标里的左上角
        "drag": None,
        "full_src": None,         # 1:1 预览用的原图
        "full_out": None,         # 1:1 预览用的处理后
        "full_bbox": None,        # 两张图各自的墨迹外框，用于对位
        "full_key": None,
        "full_pending": None,
        "full_err": "",
    }
    ui_ready = {"ok": False}
    _log(f"启动 v{VERSION} | frozen={getattr(sys, 'frozen', False)} | "
         f"python={sys.version.split()[0]} | 目录={_app_dir()}")

    def _noop(*_a, **_k):
        return

    # 控件初始化时会触发一次回调，此时真正的处理函数还没定义，先挂占位
    on_scale_cb = _noop
    params = Params.load()

    # ---------- 布局 ----------
    root.columnconfigure(0, weight=1)
    root.rowconfigure(1, weight=1)

    top = ttk.Frame(root, padding=(10, 8, 10, 4))
    top.grid(row=0, column=0, sticky="ew")

    body = ttk.Frame(root, padding=(10, 0, 10, 6))
    body.grid(row=1, column=0, sticky="nsew")
    body.columnconfigure(1, weight=1)
    body.rowconfigure(0, weight=1)

    bottom = ttk.Frame(root, padding=(10, 4, 10, 10))
    bottom.grid(row=2, column=0, sticky="ew")
    bottom.columnconfigure(1, weight=1)

    # ---------- 左：文件列表 ----------
    left = ttk.LabelFrame(body, text=" 待处理文件 ", padding=6)
    left.grid(row=0, column=0, sticky="nsw", padx=(0, 8))
    left.rowconfigure(1, weight=1)

    btn_row = ttk.Frame(left)
    btn_row.grid(row=0, column=0, sticky="ew", pady=(0, 6))
    ttk.Button(btn_row, text="添加图片", width=10,
               command=lambda: add_files()).pack(side="left")
    ttk.Button(btn_row, text="添加文件夹", width=11,
               command=lambda: add_folder()).pack(side="left", padx=4)
    ttk.Button(btn_row, text="清空", width=6,
               command=lambda: clear_files()).pack(side="left")

    tree_wrap = ttk.Frame(left)
    tree_wrap.grid(row=1, column=0, sticky="nsew")
    tree_wrap.rowconfigure(0, weight=1)
    tree_wrap.columnconfigure(0, weight=1)

    tree = ttk.Treeview(tree_wrap, columns=("name",), show="headings",
                        height=18, selectmode="extended")
    tree.heading("name", text="文件名")
    tree.column("name", width=300, anchor="w")
    tree.grid(row=0, column=0, sticky="nsew")
    sb = ttk.Scrollbar(tree_wrap, orient="vertical", command=tree.yview)
    sb.grid(row=0, column=1, sticky="ns")
    tree.configure(yscrollcommand=sb.set)

    hint = ttk.Label(left, text="双击可预览 · Delete 移除选中", style="Hint.TLabel")
    hint.grid(row=2, column=0, sticky="w", pady=(4, 0))

    # ---------- 右上：预览 ----------
    right = ttk.Frame(body)
    right.grid(row=0, column=1, sticky="nsew")
    right.columnconfigure(0, weight=1)
    right.rowconfigure(0, weight=1)

    pv = ttk.LabelFrame(right, text=" 预览（左：原图　右：处理后） ", padding=4)
    pv.grid(row=0, column=0, sticky="nsew")
    pv.rowconfigure(1, weight=1)
    pv.columnconfigure(0, weight=1)

    zoom_bar = ttk.Frame(pv)
    zoom_bar.grid(row=0, column=0, sticky="ew", pady=(0, 4))
    ttk.Label(zoom_bar, text="缩放").pack(side="left")
    zoom_box = ttk.Combobox(zoom_bar, state="readonly", width=9,
                            values=["适应窗口", "100%（1:1）", "200%"])
    zoom_box.current(0)
    zoom_box.pack(side="left", padx=(4, 8))
    ttk.Label(zoom_bar, text="放大后按住左键拖动，或滚轮缩放",
              style="Hint.TLabel").pack(side="left")

    canvas = tk.Canvas(pv, bg="#3c3c3c", highlightthickness=0,
                       width=760, height=430)
    canvas.grid(row=1, column=0, sticky="nsew")
    canvas.bind("<Configure>", lambda e: draw_preview())

    # ---------- 右下：参数 ----------
    pf = ttk.LabelFrame(right, text=" 参数（改完立刻在上面预览） ", padding=8)
    pf.grid(row=1, column=0, sticky="ew", pady=(8, 0))
    for c in range(6):
        pf.columnconfigure(c, weight=0)
    pf.columnconfigure(1, weight=1)
    pf.columnconfigure(3, weight=1)
    pf.columnconfigure(5, weight=1)

    scales = {}

    def add_scale(parent, row, label, key, lo, hi, res=1, hint_text=""):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
        var = tk.IntVar(value=getattr(params, key))
        sc = ttk.Scale(parent, from_=lo, to=hi, orient="horizontal", length=150,
                       command=lambda v, k=key: on_scale_cb(k, v))
        sc.set(getattr(params, key))
        sc.grid(row=row, column=1, sticky="ew", padx=(6, 6))
        val = ttk.Label(parent, text=str(getattr(params, key)), width=4)
        val.grid(row=row, column=2, sticky="w")
        scales[key] = (sc, val, var)
        if hint_text:
            ttk.Label(parent, text=hint_text, style="Hint.TLabel").grid(
                row=row, column=3, sticky="w", padx=(4, 0))
        return sc

    # 左列
    add_scale(pf, 0, "背景校正", "bg_strength", 0, 100)
    add_scale(pf, 1, "对比增强", "contrast", 0, 100)
    add_scale(pf, 2, "阈值偏移", "bias", -40, 40)
    add_scale(pf, 3, "去杂点", "noise", 0, 100)

    # 右列
    add_scale(pf, 0, "笔画粗细", "weight", -2, 2)
    ttk.Label(pf, text="二值算法").grid(row=1, column=3, sticky="w", pady=2)

    method_box = ttk.Combobox(pf, state="readonly", width=16,
                              values=["全局 Otsu（推荐）",
                                      "局部 Sauvola（照片/不均匀）",
                                      "固定阈值",
                                      "灰度（保留笔画细节）"])
    method_box.current({"otsu": 0, "sauvola": 1, "fixed": 2, "gray": 3}.get(params.method, 0))
    method_box.grid(row=1, column=4, columnspan=2, sticky="w", padx=(6, 0))
    method_box.bind("<<ComboboxSelected>>", lambda e: on_method())

    cb_wrap = ttk.Frame(pf)
    cb_wrap.grid(row=2, column=3, columnspan=3, sticky="w", pady=(6, 0))
    v_deskew = tk.BooleanVar(value=params.deskew)
    v_crop = tk.BooleanVar(value=params.autocrop)
    v_a4 = tk.BooleanVar(value=params.a4)
    ttk.Checkbutton(cb_wrap, text="自动纠偏", variable=v_deskew,
                    command=lambda: on_toggle("deskew", v_deskew.get())).pack(side="left")
    ttk.Checkbutton(cb_wrap, text="自动裁边", variable=v_crop,
                    command=lambda: on_toggle("autocrop", v_crop.get())).pack(side="left", padx=(10, 0))
    ttk.Checkbutton(cb_wrap, text="统一A4", variable=v_a4,
                    command=lambda: on_toggle("a4", v_a4.get())).pack(side="left", padx=(10, 0))

    dpi_wrap = ttk.Frame(pf)
    dpi_wrap.grid(row=3, column=3, columnspan=3, sticky="w", pady=(6, 0))
    ttk.Label(dpi_wrap, text="输出分辨率").pack(side="left")
    dpi_box = ttk.Combobox(dpi_wrap, state="readonly", width=7,
                           values=["200", "300", "400", "600"])
    dpi_box.set(str(params.dpi))
    dpi_box.pack(side="left", padx=(6, 0))
    dpi_box.bind("<<ComboboxSelected>>", lambda e: on_dpi())
    ttk.Label(dpi_wrap, text="DPI", style="Hint.TLabel").pack(side="left", padx=(4, 0))

    # ---------- 底部 ----------
    out_mode = tk.StringVar(value=params.out_mode)
    ttk.Label(bottom, text="输出位置").grid(row=0, column=0, sticky="w")
    rb_src = ttk.Radiobutton(bottom, text="原图文件夹\\扫描件净化输出", value="src",
                             variable=out_mode, command=lambda: on_out_mode())
    rb_src.grid(row=0, column=1, sticky="w", padx=(6, 10))
    rb_cus = ttk.Radiobutton(bottom, text="指定文件夹", value="custom",
                             variable=out_mode, command=lambda: on_out_mode())
    rb_cus.grid(row=0, column=2, sticky="w")

    out_var = tk.StringVar(value=params.out_dir or os.path.join(
        os.path.expanduser("~"), "Documents", "扫描件净化输出"))
    out_entry = ttk.Entry(bottom, textvariable=out_var)
    out_entry.grid(row=0, column=3, sticky="ew", padx=6)
    pick_btn = ttk.Button(bottom, text="选择…", width=8, command=lambda: pick_out())
    pick_btn.grid(row=0, column=4)

    fmt_wrap = ttk.Frame(bottom)
    fmt_wrap.grid(row=0, column=5, padx=(10, 0))
    fmt_box = ttk.Combobox(fmt_wrap, state="readonly", width=16,
                           values=["合并为一个 PDF", "每张单独 PDF",
                                   "TIFF（无损）", "PNG（无损）", "JPG（每张一张）"])
    fmt_box.current(max(0, min(int(params.out_fmt), 4)))
    fmt_box.pack(side="left")

    prog = ttk.Progressbar(bottom, mode="determinate", length=200)
    prog.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(8, 0))

    status = ttk.Label(bottom, text="就绪", style="Hint.TLabel")
    status.grid(row=1, column=3, columnspan=2, sticky="w", padx=(8, 0), pady=(8, 0))

    go_btn = ttk.Button(bottom, text="开始处理", style="Go.TButton",
                        command=lambda: start_batch())
    go_btn.grid(row=0, column=6, rowspan=2, sticky="e", padx=(10, 0))

    bottom.columnconfigure(3, weight=1)

    # ---------- 逻辑 ----------
    preview_job = {"id": None}

    def log(msg):
        status.configure(text=msg[:120])
        root.update_idletasks()

    def refresh_tree():
        tree.delete(*tree.get_children())
        for f in state["files"]:
            tree.insert("", "end", values=(os.path.basename(f),))
        if state["files"] and state["current"] is None:
            select_index(0)

    def select_index(i):
        if not state["files"]:
            return
        i = max(0, min(i, len(state["files"]) - 1))
        item = tree.get_children()[i]
        tree.selection_set(item)
        tree.focus(item)
        tree.see(item)
        state["current"] = state["files"][i]
        schedule_preview()

    def add_files():
        paths = filedialog.askopenfilenames(
            title="选择扫描件",
            filetypes=[("图片 / PDF", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.pdf *.webp"),
                       ("所有文件", "*.*")])
        if paths:
            for p_ in paths:
                if p_ not in state["files"]:
                    state["files"].append(p_)
            refresh_tree()
            status.configure(text=f"已添加 {len(paths)} 个文件")

    def add_folder():
        d = filedialog.askdirectory(title="选择包含扫描件的文件夹")
        if not d:
            return
        found = collect_files([d])
        added = 0
        for f in found:
            if f not in state["files"]:
                state["files"].append(f)
                added += 1
        refresh_tree()
        status.configure(text=f"从文件夹添加了 {added} 个文件")

    def clear_files():
        state["files"].clear()
        state["current"] = None
        state["preview_src"] = None
        state["preview_out"] = None
        refresh_tree()
        draw_preview()

    def remove_selected():
        sel = tree.selection()
        idxs = sorted([tree.index(i) for i in sel], reverse=True)
        for i in idxs:
            if 0 <= i < len(state["files"]):
                state["files"].pop(i)
        state["current"] = None
        refresh_tree()
        draw_preview()

    def on_tree_select(event=None):
        sel = tree.selection()
        if not sel:
            return
        i = tree.index(sel[0])
        if 0 <= i < len(state["files"]):
            state["current"] = state["files"][i]
            schedule_preview()

    tree.bind("<<TreeviewSelect>>", on_tree_select)
    tree.bind("<Double-1>", lambda e: schedule_preview())
    tree.bind("<Delete>", lambda e: remove_selected())

    def sync_params_from_ui():
        for key, (sc, val, _) in scales.items():
            setattr(params, key, int(round(sc.get())))
            val.configure(text=str(getattr(params, key)))
        params.method = {"全局 Otsu（推荐）": "otsu",
                         "局部 Sauvola（照片/不均匀）": "sauvola",
                         "固定阈值": "fixed",
                         "灰度（保留笔画细节）": "gray"}.get(method_box.get(), "otsu")
        params.deskew = v_deskew.get()
        params.autocrop = v_crop.get()
        params.a4 = v_a4.get()
        params.dpi = int(dpi_box.get())

    def on_scale(key, value):
        if not ui_ready["ok"] or key not in scales:
            return
        v = int(round(float(value)))
        setattr(params, key, v)
        sc, val, _ = scales[key]
        val.configure(text=str(v))
        schedule_preview()

    on_scale_cb = on_scale

    def on_method():
        if not ui_ready["ok"]:
            return
        sync_params_from_ui()
        schedule_preview()

    def on_toggle(name, value):
        setattr(params, name, bool(value))
        if ui_ready["ok"]:
            schedule_preview()

    def on_dpi():
        if not ui_ready["ok"]:
            return
        sync_params_from_ui()
        schedule_preview()

    def schedule_preview():
        if not ui_ready["ok"]:
            return
        if preview_job["id"]:
            root.after_cancel(preview_job["id"])
        preview_job["id"] = root.after(220, render_preview)

    def render_preview():
        preview_job["id"] = None
        if not state["current"]:
            state["preview_src"] = None
            state["preview_out"] = None
            draw_preview()
            return
        try:
            sync_params_from_ui()
            # 换了文件就把上一张的 1:1 缓存丢掉，免得看到旧图
            if state["full_key"] and state["full_key"][0] != state["current"]:
                state["full_src"] = state["full_out"] = None
                state["full_bbox"] = None
                state["full_key"] = None
            t0 = time.time()
            src_img, out_img, (w, h) = make_preview(state["current"], params)

            state["preview_src"] = src_img
            state["preview_out"] = out_img
            draw_preview()
            if state["zoom"] != "fit":
                ensure_full()
            status.configure(text=f"预览 {time.time() - t0:.2f}s"
                                  f"　|　{os.path.basename(state['current'])}"
                                  f"　{w}×{h}")
        except Exception as e:
            status.configure(text=f"预览失败：{e}")
            state["preview_src"] = None
            state["preview_out"] = None
            draw_preview()

    def draw_preview():
        canvas.delete("all")
        cw = max(canvas.winfo_width(), 100)
        ch = max(canvas.winfo_height(), 100)
        half = cw // 2
        zoom = state["zoom"]

        def badge(x0, label):
            canvas.create_rectangle(x0 + 6, 6, x0 + 66, 26,
                                    fill="#000000", outline="")
            canvas.create_text(x0 + 36, 16,
                               text="原图" if label == "src" else "处理后",
                               fill="#ffffff", font=("Microsoft YaHei UI", 9))

        if zoom == "fit":
            def place(im, x0, x1, label):
                canvas.create_rectangle(x0 + 2, 2, x1 - 2, ch - 2,
                                        outline="#555555", fill="#2b2b2b")
                if im is None:
                    canvas.create_text((x0 + x1) / 2, ch / 2, text="（无预览）",
                                       fill="#888888")
                else:
                    iw, ih = im.size
                    s = min((x1 - x0 - 16) / iw, (ch - 30) / ih)
                    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
                    thumb = im.resize((nw, nh), Image.LANCZOS)
                    tkimg = ImageTk.PhotoImage(thumb)
                    canvas.create_image((x0 + x1) / 2, (ch + 6) / 2,
                                        image=tkimg, anchor="center")
                    if label == "src":
                        state["tk_src"] = tkimg
                    else:
                        state["tk_out"] = tkimg
                badge(x0, label)

            place(state["preview_src"], 0, half, "src")
            place(state["preview_out"], half, cw, "out")
            canvas.create_line(half, 4, half, ch - 4, fill="#666666", dash=(4, 4))
            canvas.configure(cursor="")
            return

        # ---- 100% / 200%：裁切 + 拖动 ----
        canvas.configure(cursor="fleur")
        s = 1 if zoom == 1 else 2
        src_im, out_im = state["full_src"], state["full_out"]

        def place_zoom(im, x0, x1, label):
            vx0, vy0, vx1, vy1 = x0 + 3, 3, x1 - 3, ch - 3
            vw, vh = max(10, vx1 - vx0), max(10, vy1 - vy0)
            canvas.create_rectangle(x0 + 2, 2, x1 - 2, ch - 2,
                                    outline="#555555", fill="#2b2b2b")
            if im is None:
                canvas.create_text((x0 + x1) / 2, ch / 2,
                                   text="正在生成 1:1 预览…" if state["full_pending"]
                                   else "（无预览）", fill="#888888")
                badge(x0, label)
                return

            iw, ih = im.size
            rw, rh = vw / s, vh / s               # 视口能装下的图像尺寸
            # 两栏各自按"内容外框"对齐：pan=(0,0) 时两边都停在内容正中，
            # 往右拖则都移到内容 50%+pan 的位置，看的是同一处文字
            bx0, by0, bx1, by1 = (state["full_bbox"] or {}).get(label, (0, 0, im.size[0], im.size[1]))
            bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)
            px = bx0 + (0.5 + state["pan"][0]) * bw - rw / 2.0
            py = by0 + (0.5 + state["pan"][1]) * bh - rh / 2.0
            px = (iw - rw) / 2.0 if rw >= iw else min(max(0.0, px), iw - rw)
            py = (ih - rh) / 2.0 if rh >= ih else min(max(0.0, py), ih - rh)

            box = (int(px), int(py), int(px + rw), int(py + rh))
            crop = im.crop(box)
            view = crop.resize((int(vw), int(vh)), Image.NEAREST)
            tkimg = ImageTk.PhotoImage(view)
            canvas.create_image(vx0, vy0, image=tkimg, anchor="nw")
            if label == "src":
                state["tk_src"] = tkimg
            else:
                state["tk_out"] = tkimg
            badge(x0, label)

        place_zoom(src_im, 0, half, "src")
        place_zoom(out_im, half, cw, "out")
        canvas.create_line(half, 4, half, ch - 4, fill="#666666", dash=(4, 4))
        if state["full_err"]:
            canvas.create_text(8, ch - 14, anchor="w", fill="#ff9966",
                               text=f"1:1 预览失败：{state['full_err']}")
        else:
            canvas.create_text(cw - 8, ch - 14, anchor="e", fill="#bbbbbb",
                               text="100%" if s == 1 else "200%")

    def set_zoom(mode):
        state["zoom"] = mode
        state["pan"] = [0.0, 0.0]
        idx = {"fit": 0, 1: 1, 2: 2}.get(mode, 0)
        zoom_box.current(idx)
        if mode != "fit":
            ensure_full()
        draw_preview()

    def on_zoom_box():
        mode = ["fit", 1, 2][max(0, zoom_box.current())]
        set_zoom(mode)

    def params_sig():
        d = asdict(params)
        return (state["current"], str(sorted(d.items())))

    def ensure_full():
        """后台生成 1:1 预览，避免界面卡住。"""
        cur = state["current"]
        if not cur:
            return
        key = params_sig()
        if state["full_key"] == key and state["full_src"] is not None:
            return
        if state["full_pending"] == key:
            return
        state["full_pending"] = key
        state["full_err"] = ""
        work = params.copy()

        def run():
            try:
                src, out, _sz = make_preview_full(cur, work)
                state["full_src"], state["full_out"] = src, out
                state["full_bbox"] = {"src": ink_bbox(src), "out": ink_bbox(out)}
                state["full_key"] = key
                # 由主线程的 tick 负责重绘（Tk 不能从子线程直接调用）
                state["full_ready_n"] = state.get("full_ready_n", 0) + 1
            except Exception as e:
                state["full_err"] = str(e)
            finally:
                state["full_pending"] = None

        threading.Thread(target=run, daemon=True).start()

    def tick_preview():
        try:
            n = state.get("full_ready_n", 0)
            if n != state.get("full_drawn_n", 0):
                state["full_drawn_n"] = n
                draw_preview()
            root.after(200, tick_preview)
        except Exception:
            pass

    def on_pan_start(e):
        if state["zoom"] == "fit":
            return
        state["drag"] = (e.x, e.y, list(state["pan"]))

    def on_pan_move(e):
        d = state["drag"]
        if state["zoom"] == "fit" or d is None or not state["full_bbox"]:
            return
        s = 1 if state["zoom"] == 1 else 2
        sx, sy, (ox, oy) = d
        bx0, by0, bx1, by1 = state["full_bbox"]["out"]
        bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)
        state["pan"] = [max(-1.0, min(1.0, ox - (e.x - sx) / (s * bw))),
                        max(-1.0, min(1.0, oy - (e.y - sy) / (s * bh)))]
        draw_preview()

    def on_pan_end(e=None):
        state["drag"] = None

    def on_wheel(e):
        order = ["fit", 1, 2]
        cur = state["zoom"]
        i = order.index(cur) if cur in order else 0
        i = i + 1 if e.delta > 0 else i - 1
        i = max(0, min(len(order) - 1, i))
        if order[i] != cur:
            set_zoom(order[i])
        return "break"

    zoom_box.bind("<<ComboboxSelected>>", lambda e: on_zoom_box())
    canvas.bind("<ButtonPress-1>", on_pan_start)
    canvas.bind("<B1-Motion>", on_pan_move)
    canvas.bind("<ButtonRelease-1>", on_pan_end)
    canvas.bind("<MouseWheel>", on_wheel)

    def pick_out():
        d = filedialog.askdirectory(title="选择输出文件夹")
        if d:
            out_var.set(d)
            out_mode.set("custom")
            on_out_mode()

    def on_out_mode():
        is_custom = out_mode.get() == "custom"
        out_entry.configure(state="normal" if is_custom else "disabled")
        pick_btn.configure(state="normal" if is_custom else "disabled")
        if ui_ready["ok"]:
            params.out_mode = out_mode.get()

    def cancel_batch():
        state["cancel"] = True
        if state.get("runner") is not None:
            state["runner"].cancel()
        go_btn.configure(state="disabled", text="正在停止…")
        status.configure(text="正在停止，当前页处理完就停…")

    def start_batch():
        if state["busy"]:
            return
        if not state["files"]:
            messagebox.showinfo(APP_NAME, "请先添加要处理的文件。")
            return

        sync_params_from_ui()
        params.out_mode = out_mode.get()
        params.out_dir = out_var.get().strip()
        params.out_fmt = fmt_box.current()
        params.save()

        out_dir = None if params.out_mode == "src" else params.out_dir
        if out_dir is not None and not out_dir:
            messagebox.showinfo(APP_NAME, "请选择输出文件夹，或改成「原文件所在文件夹」。")
            return

        fmt_idx = fmt_box.current()
        fmt = {0: "pdf", 1: "pdf", 2: "tiff", 3: "png", 4: "jpg"}[fmt_idx]
        merge = fmt_idx == 0

        _log("=" * 60)
        _log(f"开始处理：{len(state['files'])} 个文件，格式={fmt}，合并={merge}，"
             f"输出={'源目录' if out_dir is None else out_dir}")

        state["busy"] = True
        state["cancel"] = False
        state["tick"] = time.time()
        go_btn.configure(state="normal", text="停止", command=lambda: cancel_batch())
        prog.configure(value=0)
        status.configure(text="准备中…")

        state["runner"] = BatchRunner()
        state["runner"].start(list(state["files"]), out_dir, params.copy(),
                              fmt, merge)

        def reset_btn():
            state["busy"] = False
            go_btn.configure(state="normal", text="开始处理",
                             command=lambda: start_batch())

        def poll():
            runner = state.get("runner")
            keep = True
            try:
                if runner is not None:
                    for kind, payload in runner.pump():
                        state["tick"] = time.time()
                        if kind == "prog":
                            prog.configure(value=payload)
                        elif kind == "log":
                            status.configure(text=str(payload)[:120])
                        elif kind == "err":
                            reset_btn()
                            messagebox.showerror(APP_NAME, payload)
                            keep = False
                            break
                        elif kind == "done":
                            reset_btn()
                            produced, failed = payload
                            prog.configure(value=100)
                            status.configure(text=f"完成：{len(produced)} 个输出"
                                                  f"，{len(failed)} 个失败")
                            if out_dir:
                                where = out_dir
                            elif produced:
                                where = os.path.dirname(produced[0])
                            else:
                                where = "各源文件所在文件夹"
                            msg = (f"处理完成。\n\n输出文件：{len(produced)} 个\n"
                                   f"失败：{len(failed)} 个\n\n保存位置：\n{where}")
                            if not produced:
                                msg += ("\n\n一个文件都没生成，请把程序目录下的"
                                        "「运行日志.txt」发给我，我按日志定位问题。")
                            if failed:
                                msg += "\n\n失败明细：\n" + "\n".join(
                                    f"· {os.path.basename(f)}: {e}"
                                    for f, e in failed[:8])
                            if produced and messagebox.askyesno(
                                    APP_NAME, msg + "\n\n现在打开输出文件夹？"):
                                try:
                                    os.startfile(os.path.dirname(produced[0]))
                                except Exception:
                                    pass
                            elif not produced:
                                messagebox.showinfo(APP_NAME, msg)
                            keep = False
                            break
                if keep and state["busy"]:
                    # 心跳：长时间没进展也要让人看见程序还活着
                    gap = time.time() - state.get("tick", time.time())
                    if gap > 8:
                        status.configure(text=f"处理中…（已 {int(gap)} 秒无新进展，"
                                              f"可点「停止」中止）")
            except Exception:
                _log("轮询异常：\n" + traceback.format_exc())
            finally:
                if keep and state["busy"]:
                    root.after(150, poll)

        root.after(150, poll)

    root.bind("<Control-o>", lambda e: add_files())

    ui_ready["ok"] = True
    on_out_mode()
    tick_preview()
    if initial_files:
        state["files"] = list(initial_files)
        _log(f"命令行带入 {len(state['files'])} 个文件")
        refresh_tree()
    draw_preview()
    if not state["files"]:
        status.configure(text="点左上角「添加图片」或「添加文件夹」开始")

    # 自动化自检用：带着文件启动时自动开跑（只在环境变量置位时生效）
    if os.environ.get("SC_AUTOSTART") == "1" and state["files"]:
        root.after(800, start_batch)

    root.mainloop()


def _argv_files(argv):
    """从命令行参数里挑出真实存在的文件/文件夹（支持把文件拖到 exe 图标上）。"""
    out = []
    for a in argv:
        if a in ("", "--gui", "--cli") or a.startswith("--"):
            continue
        if os.path.exists(a):
            out.append(a)
    return out


if __name__ == "__main__":
    _args = sys.argv[1:]
    if "--cli" in _args:
        sys.exit(cli_main(_args))
    _files = collect_files(_argv_files(_args))
    try:
        gui_main(initial_files=_files)
    except Exception:
        _log("界面异常：\n" + traceback.format_exc())
        try:
            traceback.print_exc()
            if sys.stdin and sys.stdin.isatty():
                input("程序出错，按回车退出…")
        except Exception:
            pass