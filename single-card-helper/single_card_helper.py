# -*- coding: utf-8 -*-
"""
炉石传说 单卡牌识别助手（识别引擎与费林助手同款）

用途：鼠标指向卡名横幅 → 按 F7（或鼠标右键）→ 识别卡名 → 模糊匹配卡库 → 复制到剪贴板 + 弹出卡图。
识别引擎：RapidOCR（ONNX Runtime，模型随包内置，完全离线，不再依赖 PaddleOCR）。
识别流程：多预处理（灰度 1x / 放大 2x / 放大 2x 增强）→ 按文本框坐标排序拼接 → 模糊匹配（标点归一
         + 包含 + difflib + 编辑距离双闸门）；首遍失败则分级兜底（二级 OpenCV 灰度放大 3 倍仍走小模型，
         三级加载 rec_medium 识别模型逐档重跑），命中即止。
匹配不到卡名：提示「识别失败」，不再把 OCR 原文复制到剪贴板。

热键：
  F7  - 识别鼠标附近卡名横幅 → 模糊匹配 → 复制到剪贴板 + 弹出卡图
  鼠标右键 - 与 F7 完全相同（识别当前鼠标附近的卡名横幅）
  F8  - 保存当前识别区域截图（调试用）
  F9  - 测试卡图弹窗
  ESC - 退出

识别区调节（红色框即识别区；调节后自动写回 single_card_config.json）：
  Ctrl+Alt+↑↓←→        平移识别区（每步 10px）
  Ctrl+Alt+Shift+←/→   调识别区宽度
  Ctrl+Alt+Shift+↑/↓   调识别区高度
  Ctrl+Alt+R           恢复默认值
  Ctrl+Alt+S           立即保存到配置文件

配置：识别区参数（是否跟随鼠标、宽高比例、相对鼠标的偏移）与检测输入尺度，都写在 exe/脚本同级的
      single_card_config.json 里；文件不存在时按内置默认自动生成。
"""
import os
import sys
import json
import time
import queue
import threading
import difflib
import urllib.request
import numpy as np
import cv2
import pyautogui
import keyboard
import pyperclip

# 全局鼠标监听：用于"鼠标右键触发识别"（pynput 缺失时自动降级为仅 F7，不影响其它功能）
try:
    from pynput import mouse as _pynput_mouse
except Exception:
    _pynput_mouse = None
from PIL import Image, ImageTk
import tkinter as tk

# ==================== 配置参数（可直接修改；也可写进 single_card_config.json 覆盖） ====================
# 识别区域（卡名横幅）参数 —— 下面是「内置默认值」。首次启动会据此生成 single_card_config.json，
# 之后优先读该文件；运行中还能用热键实时调节并自动写回该文件（见启动时打印的"识别区调节"说明）。
USE_MOUSE_POSITION = True          # 是否跟随鼠标（False=固定用「屏幕中心+偏移」）
MOUSE_REGION_W = 0.20              # 识别区宽度（屏幕宽度比例）
MOUSE_REGION_H = 0.12              # 识别区高度（屏幕高度比例）
MOUSE_OFFSET_X = 20                # 识别区相对鼠标水平偏移（负=左，正=右）
MOUSE_OFFSET_Y = -240              # 识别区相对鼠标垂直偏移（负=上，正=下）

# 识别区热键调节步长（运行时 Ctrl+Alt+方向键 平移 / Ctrl+Alt+Shift+方向键 改宽高）
ADJUST_MOVE_STEP = 10              # 方向键每按一次的位移像素
ADJUST_SIZE_STEP = 0.005           # 尺寸键每按一次的宽/高比例变化量
REGION_RATIO_MIN = 0.02            # 宽/高比例下限，防止调到 0
REGION_RATIO_MAX = 0.95            # 宽/高比例上限，防止超过屏幕

# 卡图弹窗参数
SHOW_PREVIEW = True                # 是否显示实时预览红蓝框
CARD_POPUP_SIZE = (280, 400)       # 卡图弹窗尺寸（宽，高）
POPUP_DURATION = 2500              # 弹窗显示时长（毫秒）
POPUP_OFFSET_X = 240               # 弹窗相对鼠标水平偏移
POPUP_OFFSET_Y = -420              # 弹窗相对鼠标垂直偏移（往上显示不挡操作）
TOAST_SIZE = (300, 96)             # 「识别失败」文字提示浮窗尺寸（宽，高）

# OCR / 匹配参数
FUZZY_THRESHOLD = 0.45             # 卡名模糊匹配阈值（与费林助手一致；再配合编辑距离双闸门）
HIDE_WINDOW_DELAY_MS = 120         # 隐藏预览后等待多少毫秒再截图（给系统重绘时间）

# ---- 检测输入尺度（根治扁条卡名区"整行漏检"并提速）----
# 卡名识别区是一条扁条。RapidOCR 的检测前处理会把短边不足 limit_side_len 的输入放大到该值：
# 默认 736 会把扁条放大七八倍，字号远超检测模型见过的量级，导致整行文字被漏检（表现为"同一张卡，
# 识别区高矮差几像素，一个能认一个报空"），同时也拖慢速度。降到 128 后扁条只放大 1~2 倍，稳定命中
# 且单张耗时大幅下降。可在 single_card_config.json 里写 det_limit_side_len 覆盖（建议 96~192）。
DET_LIMIT_SIDE_LEN_DEFAULT = 128
DET_LIMIT_SIDE_LEN_MIN = 96
DET_LIMIT_SIDE_LEN_MAX = 192

# ---- 分级兜底 ----
# 正常题仍用内置 small 模型（快）；仅当 small 三套预处理仍无法匹配卡库时，才对失败侧分级兜底（命中即止）：
#   二级：OpenCV 灰度 + 放大 3 倍仍走 small，成本低，可兜住个别仍压在检测临界线的样本；
#   三级：加载 rec_medium 识别模型重跑。它特征更宽，能认对"笔画密集生僻字认错"（如"旗标骷髅"被 small
#         读成"旗标骨古骨楼"）。rec_medium 放在 exe/脚本同级的 models/ 目录；缺失或加载失败时静默跳过该级。
REC_MEDIUM_FILENAME = 'PP-OCRv6_rec_medium.onnx'
RESCUE_CV_SCALE = 3                # 二级兜底：OpenCV 灰度放大倍数
MEDIUM_RESCUE_SCALES = (1, 2, 3)   # 三级兜底：rec_medium 引擎逐档尝试的放大倍数（命中即止）
MEDIUM_PRELOAD = False             # 是否后台预加载 rec_medium（默认不常驻，失败触发三级时才加载）
# ==============================================================

# -------------------- 全局变量 --------------------
# 打包（PyInstaller frozen）后 __file__ 指向内部目录，需改用 exe 所在目录，
# 这样 cards.json / single_card_config.json / 缓存 才会落在 exe 旁边并保持可写。
if getattr(sys, 'frozen', False):
    SCRIPT_DIR = os.path.dirname(sys.executable)
else:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(SCRIPT_DIR, 'single_card_config.json')
IMAGE_DIR = os.path.join(SCRIPT_DIR, 'card_images')
os.makedirs(IMAGE_DIR, exist_ok=True)

# OCR 引擎相关
ocr_engine = None
ocr_backend = None                     # 'rapidocr'
ocr_engine_rec_medium = None           # 三级兜底：rec_medium 识别引擎（延迟加载）
_rec_medium_engine_tried = False       # 是否已尝试加载过（避免反复重试）
det_limit_side_len = DET_LIMIT_SIDE_LEN_DEFAULT   # 检测输入短边归一到该值（可由配置文件覆盖）

# 识别区几何参数（运行时可调；初值取内置默认，随后由 single_card_config.json 覆盖）
use_mouse_position = USE_MOUSE_POSITION
region_w_ratio = MOUSE_REGION_W
region_h_ratio = MOUSE_REGION_H
region_offset_x = MOUSE_OFFSET_X
region_offset_y = MOUSE_OFFSET_Y
_config_save_timer = None              # 调节后延迟自动保存配置的定时器 id
engine_loaded = False
engine_error = ""
ocr_busy = False                       # 防止重复触发识别
mouse_listener = None                  # 全局鼠标监听器（鼠标右键触发识别）

# 卡牌数据库
card_db = {}                           # 卡名 -> 原始卡牌记录（用于取 id/dbfId 下载卡图）
card_db_norm = {}                      # 归一化标点后的卡名 -> 原始卡名（解决 ·/• 、中文/英文逗号 等写法差异）

# Tkinter UI 对象（只能在主线程操作）
popup_root = None
popup_label = None
popup_hide_timer = None
preview_root = None
preview_canvas = None
red_rect = None
blue_rect = None

# 屏幕尺寸
screen_w, screen_h = pyautogui.size()

# 线程间消息队列：后台线程 -> 主线程
msg_queue = queue.Queue()


# ==================== 配置读取 / 保存 ====================
def _config_dict():
    """收集当前所有可配置项（用于写入 single_card_config.json）。"""
    return {
        'det_limit_side_len': det_limit_side_len,
        'region_follow_mouse': use_mouse_position,
        'region_width_ratio': round(region_w_ratio, 4),
        'region_height_ratio': round(region_h_ratio, 4),
        'region_offset_x': region_offset_x,
        'region_offset_y': region_offset_y,
    }


def _save_config():
    """把当前参数（含运行时调节后的识别区几何）写入 single_card_config.json。"""
    global _config_save_timer
    _config_save_timer = None
    try:
        with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
            json.dump(_config_dict(), f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        print(f"[!] 配置保存失败: {e}")
        return False


def _schedule_config_save():
    """识别区调节后延迟写盘（防抖：连续按方向键只在停手后写一次）。"""
    global _config_save_timer
    if popup_root is None:
        _save_config()
        return
    try:
        if _config_save_timer is not None:
            popup_root.after_cancel(_config_save_timer)
    except Exception:
        pass
    _config_save_timer = popup_root.after(700, _save_config)


def _load_config():
    """读取 single_card_config.json，覆盖检测输入尺度与识别区几何参数。
    文件不存在时按内置默认生成一份，方便用户直接查看 / 编辑。"""
    global det_limit_side_len, use_mouse_position
    global region_w_ratio, region_h_ratio, region_offset_x, region_offset_y
    if not os.path.exists(CONFIG_PATH):
        _save_config()
        print(f"[*] 未发现 single_card_config.json，已按内置默认生成：{CONFIG_PATH}")
        print("[*] 识别区参数可在该文件中修改，或运行中用 Ctrl+Alt+方向键 实时调节（自动保存）")
        return
    try:
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
            cfg = json.load(f)
        det_limit_side_len = int(cfg.get('det_limit_side_len', DET_LIMIT_SIDE_LEN_DEFAULT))
        det_limit_side_len = max(DET_LIMIT_SIDE_LEN_MIN, min(DET_LIMIT_SIDE_LEN_MAX, det_limit_side_len))
        use_mouse_position = bool(cfg.get('region_follow_mouse', USE_MOUSE_POSITION))
        region_w_ratio = float(cfg.get('region_width_ratio', MOUSE_REGION_W))
        region_h_ratio = float(cfg.get('region_height_ratio', MOUSE_REGION_H))
        region_offset_x = int(cfg.get('region_offset_x', MOUSE_OFFSET_X))
        region_offset_y = int(cfg.get('region_offset_y', MOUSE_OFFSET_Y))
        region_w_ratio = max(REGION_RATIO_MIN, min(REGION_RATIO_MAX, region_w_ratio))
        region_h_ratio = max(REGION_RATIO_MIN, min(REGION_RATIO_MAX, region_h_ratio))
        print(f"[+] 已加载配置：检测输入短边归一={det_limit_side_len}")
        print(f"[+] 识别区：{_region_summary()} 跟随鼠标={'是' if use_mouse_position else '否'}")
    except Exception as e:
        print(f"[!] 配置文件读取失败，使用默认值: {e}")


def _region_summary():
    """当前识别区参数的可读描述（打印用）。"""
    return (f"宽={region_w_ratio*100:.1f}%屏宽 高={region_h_ratio*100:.1f}%屏高 "
            f"偏移=({region_offset_x},{region_offset_y})px")


def _apply_adjust(act, arg):
    """主线程：应用一次识别区调节（热键投递给消息队列后执行），并防抖保存。
    act: 'move'（平移，arg=(dx,dy)）/ 'size'（改宽高，arg=(dw,dh)）/ 'reset' / 'save'。"""
    global region_w_ratio, region_h_ratio, region_offset_x, region_offset_y
    if act == 'move':
        dx, dy = arg
        region_offset_x = int(region_offset_x + dx)
        region_offset_y = int(region_offset_y + dy)
        print(f"[识别区] 已平移：{_region_summary()}")
    elif act == 'size':
        dw, dh = arg
        region_w_ratio = max(REGION_RATIO_MIN, min(REGION_RATIO_MAX, round(region_w_ratio + dw, 4)))
        region_h_ratio = max(REGION_RATIO_MIN, min(REGION_RATIO_MAX, round(region_h_ratio + dh, 4)))
        print(f"[识别区] 已改尺寸：{_region_summary()}")
    elif act == 'reset':
        region_w_ratio = MOUSE_REGION_W
        region_h_ratio = MOUSE_REGION_H
        region_offset_x = MOUSE_OFFSET_X
        region_offset_y = MOUSE_OFFSET_Y
        print(f"[识别区] 已重置为默认：{_region_summary()}")
    elif act == 'save':
        if _save_config():
            print(f"[识别区] 参数已保存到 {os.path.basename(CONFIG_PATH)}：{_region_summary()}")
            show_notice("识别区参数已保存", kind='info')
        return
    # 立即重画红框，并延迟写盘
    if preview_canvas is not None and red_rect is not None:
        try:
            x1, y1, w, h = get_mouse_region()
            preview_canvas.coords(red_rect, x1, y1, x1 + w, y1 + h)
        except Exception:
            pass
    _schedule_config_save()


# ==================== 工具函数（不依赖UI，可在任意线程调用） ====================

def _norm_punct(s):
    """统一卡名标点：中点类→·，英文逗号→中文逗号，去空格。
    用于消除 OCR 与卡库之间仅因标点写法不同导致的匹配失败（如 • 与 · 、, 与 ，）。"""
    if not s:
        return s
    out = []
    for ch in s:
        if ch in '·•‧・･∙⋅':
            out.append('·')
        elif ch in ',，﹐':
            out.append('，')
        elif ch in ' \u3000\t':
            continue
        else:
            out.append(ch)
    return ''.join(out)


def _levenshtein(a, b):
    """编辑距离（带长度剪枝）。"""
    la, lb = len(a), len(b)
    if abs(la - lb) > max(2, la // 3):
        return 999
    dp = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
            prev = cur
    return dp[lb]


def fuzzy_match(text):
    """卡名模糊匹配：标点归一精确匹配 → 包含匹配 → difflib → 编辑距离双闸门。失败返回 None。"""
    if not text or not card_db:
        return None
    # 先做标点归一化精确匹配：解决 •/·、英文逗号/中文逗号 等写法差异
    norm = _norm_punct(text)
    if norm in card_db_norm:
        return card_db_norm[norm]
    if norm in card_db:
        return norm
    if text in card_db:
        return text
    text = norm
    # 包含匹配：长度接近时直接采纳（应对卡名被识别出前后缀噪声）
    for name in card_db:
        if name in text or text in name:
            if abs(len(name) - len(text)) <= 2:
                return name
    # difflib 相似度取最佳
    best = None
    best_score = 0
    for name in card_db:
        sc = difflib.SequenceMatcher(None, text, name).ratio()
        if sc > best_score:
            best_score = sc
            best = name
    # 双闸门：相似度达标 且 编辑距离不超过 max(2, 长度/3)
    if best and best_score >= FUZZY_THRESHOLD:
        max_ed = max(2, len(text) // 3)
        ed = _levenshtein(text, best)
        if ed <= max_ed:
            return best
    return None


def load_card_db():
    """加载卡牌数据库 cards.json，构建 card_db（卡名->记录）与 card_db_norm（归一化名->卡名）。"""
    global card_db, card_db_norm
    db_path = os.path.join(SCRIPT_DIR, 'cards.json')
    if not os.path.exists(db_path):
        print(f"[!] 未找到 cards.json（路径：{db_path}），卡图功能不可用")
        return
    with open(db_path, 'r', encoding='utf-8') as f:
        cards = json.load(f)
    skipped_hero_skins = 0
    for card in cards:
        name = (card.get('name') or '').strip()
        if not name:
            continue
        # 关键修复：英雄皮肤（set == HERO_SKINS）常与同名卡牌撞名。
        # 例如「哈维利亚·墨鸦」既是随从卡 ETC_399，又有一个英雄皮肤 HERO_10z；
        # 原逻辑按顺序后写覆盖，英雄皮肤排在后面会顶掉真正的卡牌，
        # 于是出现「查随从牌却下载到英雄图」。这里直接跳过英雄皮肤，只保留真正的卡牌。
        if card.get('set') == 'HERO_SKINS':
            skipped_hero_skins += 1
            continue
        card_db[name] = card
    card_db_norm = {_norm_punct(name): name for name in card_db}
    print(f"[+] 卡牌数据库已加载，共 {len(card_db)} 张卡（已跳过 {skipped_hero_skins} 条英雄皮肤）")


# ==================== OCR 引擎（RapidOCR） ====================

def init_ocr_engine():
    """后台线程加载 RapidOCR 引擎：ONNX 推理，模型随包内置，完全离线。
    关键：检测输入短边归一到 det_limit_side_len（默认 128），根治扁条卡名区的"整行漏检"并提速。"""
    global ocr_engine, ocr_backend, engine_loaded, engine_error
    try:
        from rapidocr import RapidOCR
        ocr_engine = RapidOCR(params={'Det.limit_side_len': det_limit_side_len})
        warm = np.full((80, 300, 3), 255, dtype=np.uint8)  # 预热，消除首帧冷启动
        ocr_engine(warm)
        ocr_backend = 'rapidocr'
        engine_loaded = True
        print(f"[+] OCR 引擎加载完成（RapidOCR / ONNXRuntime，可离线；检测短边归一={det_limit_side_len}）")
        if MEDIUM_PRELOAD:
            threading.Thread(target=_get_rec_medium_engine, daemon=True).start()
    except Exception as e:
        engine_error = str(e)
        engine_loaded = False
        print(f"[-] RapidOCR 引擎加载失败: {e}")
        print("    请确认已安装 rapidocr 与 onnxruntime（见 requirements.txt）")


def ocr_image(np_img):
    """OCR 识别，返回 [(text, score), ...]。RapidOCR 后端。"""
    results = []
    if ocr_engine is None:
        return results
    try:
        out = ocr_engine(np_img)
        txts = getattr(out, 'txts', None) or ()
        scores = getattr(out, 'scores', None) or ()
        if isinstance(txts, str):
            txts = (txts,)
        if len(scores) == 0:
            scores = [1.0] * len(txts)
        for t, sc in zip(txts, scores):
            t = str(t).strip()
            if t:
                results.append((t, float(sc)))
    except Exception as e:
        print(f"[!] OCR 异常: {e}")
    return results


def ocr_image_ex(np_img, engine=None):
    """OCR 识别，返回 [(text, score, cx, cy), ...]，cx/cy 为文本框中心坐标。
    用于按版面位置排序拼接（卡名被切成多段时靠它还原左右顺序）。
    engine：可选，指定专用引擎（三级兜底的 rec_medium 模型）；不传则用全局主引擎。"""
    out_res = []
    eng = engine if engine is not None else ocr_engine
    if eng is None:
        return out_res
    try:
        out = eng(np_img)
        txts = getattr(out, 'txts', None) or ()
        scores = getattr(out, 'scores', None) or ()
        boxes = getattr(out, 'boxes', None)
        if isinstance(txts, str):
            txts = (txts,)
        if len(scores) == 0:
            scores = [1.0] * len(txts)
        centers = []
        if boxes is not None:
            try:
                for b in boxes:
                    bp = np.array(b, dtype=float).reshape(-1, 2)
                    centers.append((float(bp[:, 0].mean()), float(bp[:, 1].mean())))
            except Exception:
                centers = []
        for i, (t, sc) in enumerate(zip(txts, scores)):
            t = str(t).strip()
            if not t:
                continue
            if i < len(centers):
                cx, cy = centers[i]
            else:
                cx, cy = float(i), 0.0
            out_res.append((t, float(sc), cx, cy))
    except Exception as e:
        print(f"[!] OCR 异常: {e}")
    return out_res


def _join_main_line(res, h):
    """把一次 OCR 返回的 (text,score,cx,cy) 按主行（y 中位附近）筛选并从左到右拼接成卡名。
    卡名横幅为单行；弧形造成的 y 轻微起伏用容差吸收。无任何文本时返回 ''。"""
    items = [(cy, cx, t, sc) for (t, sc, cx, cy) in res if t.strip()]
    if not items:
        return ''
    cys = sorted(it[0] for it in items)
    med = cys[len(cys) // 2]
    tol = max(20.0, h * 0.3)
    main = [it for it in items if abs(it[0] - med) <= tol] or items
    main.sort(key=lambda x: x[1])
    return _norm_punct(''.join(it[2].strip() for it in main))


def _ocr_name_region(pil_img, engine=None):
    """识别卡名区域：多预处理策略 + 按文本框坐标排序拼接。
    返回 (候选文本列表, 最佳平均置信度, 明细列表)；候选按长度从大到小排序，供上层依次尝试匹配。
    engine：可选，指定专用识别引擎（三级兜底的 rec_medium 模型）；不传则用全局主引擎。"""
    gray = np.array(pil_img.convert('L'))
    variants = []
    variants.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))                  # 原始灰度
    big = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)  # 放大2倍
    variants.append(cv2.cvtColor(big, cv2.COLOR_GRAY2BGR))
    variants.append(cv2.cvtColor(cv2.convertScaleAbs(big, alpha=1.5, beta=0), cv2.COLOR_GRAY2BGR))  # 放大+增强
    cands, detail = [], []
    best_conf = 0.0
    for v in variants:
        try:
            res = ocr_image_ex(v, engine)
        except Exception:
            continue
        if not res:
            continue
        h = max(1, v.shape[0])
        items = [(cy, cx, t, sc) for (t, sc, cx, cy) in res if t.strip()]
        if not items:
            continue
        # 只保留靠近主行的文本框（排除上下干扰），再按 x 从左到右排序后拼接，
        # 确保顺序与卡面一致（卡名横幅为单行；弧形造成的 y 轻微起伏不影响）。
        cys = sorted(it[0] for it in items)
        med = cys[len(cys) // 2]
        tol = max(20.0, h * 0.3)
        main = [it for it in items if abs(it[0] - med) <= tol] or items
        main.sort(key=lambda x: x[1])
        joined = _norm_punct(''.join(it[2].strip() for it in main))
        if joined:
            avg = sum(it[3] for it in items) / len(items)
            cands.append(joined)
            detail.append((joined, round(avg, 4)))
            best_conf = max(best_conf, avg)
    # 去重保序；长文本优先（完整卡名比残片更可能命中）
    seen, uniq = set(), []
    for c in cands:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    uniq.sort(key=lambda s: -len(s))
    return uniq, best_conf, detail


def _ocr_one_variant(pil_img, engine=None, scale=1.0, use_cv_gray=False):
    """对卡名区跑"单一预处理变体"并返回拼接后的卡名字符串（无文本返回 ''）。
    use_cv_gray=True 时用 OpenCV 的 RGB2GRAY 而非 PIL 的 convert('L')：两者亮度公式相同、像素仅差
    1 个灰度级，但卡名压在检测临界线时这 1 级就能决定整行是否被检出，故兜底固定使用 OpenCV 灰度。
    scale>1 时按该倍数放大后再识别。"""
    if use_cv_gray:
        gray = cv2.cvtColor(np.array(pil_img.convert('RGB')), cv2.COLOR_RGB2GRAY)
    else:
        gray = np.array(pil_img.convert('L'))
    if scale and scale != 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    res = ocr_image_ex(bgr, engine)
    if not res:
        return ''
    return _join_main_line(res, bgr.shape[0])


def _pick_name(cands):
    """从候选文本中选出第一个能匹配到卡库的；都失败则返回最长候选与 None。"""
    for c in cands:
        m = fuzzy_match(c)
        if m:
            return c, m
    return (cands[0] if cands else ''), None


def _find_model_file(filename):
    """在 exe/脚本同级 models/ 目录、脚本根目录查找指定模型文件，找不到返回 None。"""
    for p in (os.path.join(SCRIPT_DIR, 'models', filename),
              os.path.join(SCRIPT_DIR, filename)):
        if os.path.exists(p):
            return p
    return None


def _get_rec_medium_engine():
    """三级兜底：按需加载 rec_medium 识别模型（仅在 small 失败且二级兜底仍失败时使用）。
    只替换识别模型，检测仍用与主引擎相同的输入尺度（det_limit_side_len），因此对"笔画密集生僻字认错"
    有效（如"旗标骷髅"被 small 读成"旗标骨古骨楼"）。模型文件放在 models/ 目录（或根目录）；缺失或
    加载失败均返回 None，自动退化为仅 small，不抛异常、不阻塞主流程。"""
    global ocr_engine_rec_medium, _rec_medium_engine_tried
    if ocr_engine_rec_medium is not None:
        return ocr_engine_rec_medium
    if _rec_medium_engine_tried:
        return None
    _rec_medium_engine_tried = True
    if ocr_backend != 'rapidocr':
        return None
    rpath = _find_model_file(REC_MEDIUM_FILENAME)
    if not rpath:
        print(f"[!] 缺少 rec_medium 模型（{REC_MEDIUM_FILENAME}），三级兜底不可用（二级 cv 灰度放大仍生效）")
        return None
    try:
        from rapidocr import RapidOCR
        t0 = time.time()
        eng = RapidOCR(params={'Det.limit_side_len': det_limit_side_len, 'Rec.model_path': rpath})
        warm = np.full((60, 240, 3), 255, dtype=np.uint8)[:, :, ::-1]  # 预热，消除首帧冷启动
        eng(warm)
        ocr_engine_rec_medium = eng
        print(f"[+] rec_medium 引擎已加载（{time.time()-t0:.1f}s）")
        return ocr_engine_rec_medium
    except Exception as e:
        print(f"[!] rec_medium 引擎加载失败：{e}")
        return None


def _rescue_single(img, cands):
    """对失败的单块区域做分级兜底，返回 (命中卡名 或 None, 命中级别描述 或 None)。
    二级：cv 灰度放大 3 倍 + small；三级：rec_medium 逐档（命中即止）。"""
    # 二级：cv 灰度 3 倍 + small
    j = _ocr_one_variant(img, engine=ocr_engine, scale=RESCUE_CV_SCALE, use_cv_gray=True)
    if j:
        m = fuzzy_match(j)
        if m:
            return m, f'cv灰度{RESCUE_CV_SCALE}倍'
    # 三级：rec_medium 识别引擎逐档（命中即止）
    meng = _get_rec_medium_engine()
    if meng is None:
        return None, None
    for sc in MEDIUM_RESCUE_SCALES:
        j = _ocr_one_variant(img, engine=meng, scale=sc, use_cv_gray=True)
        if not j:
            continue
        m = fuzzy_match(j)
        if m:
            return m, f'rec-medium {sc}倍'
    return None, None


# ==================== 区域几何 ====================

def get_mouse_region():
    """计算 OCR 识别区域 (x, y, w, h)。
    跟随鼠标模式：以鼠标位置 + 偏移为中心；固定模式：以屏幕中心 + 偏移为中心。
    参数取自可变的 region_* 全局（可由配置文件覆盖，也可运行时用热键调节）。"""
    if use_mouse_position:
        mx, my = pyautogui.position()
    else:
        mx, my = screen_w // 2, screen_h // 2
    w = int(screen_w * region_w_ratio)
    h = int(screen_h * region_h_ratio)
    cx = mx + region_offset_x
    cy = my + region_offset_y
    x1 = int(cx - w / 2)
    y1 = int(cy - h / 2)
    x1 = max(0, min(x1, screen_w - w))
    y1 = max(0, min(y1, screen_h - h))
    return (x1, y1, w, h)


def get_popup_pos():
    """计算卡图弹窗左上角位置 (px, py)"""
    mx, my = pyautogui.position()
    px = mx + POPUP_OFFSET_X
    py = my + POPUP_OFFSET_Y
    px = max(0, min(px, screen_w - CARD_POPUP_SIZE[0]))
    py = max(0, min(py, screen_h - CARD_POPUP_SIZE[1]))
    return (px, py)


# ==================== 卡图下载 ====================

def _safe_filename(name):
    """生成合法的 Windows 文件名（保留中文）"""
    invalid = '<>:"/\\|?*'
    return "".join(c for c in name if c not in invalid)


# 浏览器 UA，避免被服务器以默认 Python-urllib UA 判为爬虫返回 403
_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Referer": "https://hearthstonejson.com/",
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
}

# 连接复用：一局里会连续查很多张卡，若每次都新建连接，光 TLS 握手就要 0.3~1.5s。
# 用带 keep-alive 的 requests.Session 复用同一连接后，后续几张只花传图时间，明显更快。
# requests 缺失时自动回退 urllib，功能不受影响。
_http_session = None
_http_session_tried = False


def _get_http_session():
    """创建/返回带 keep-alive 的 requests.Session；不可用时返回 None（回退 urllib）。"""
    global _http_session, _http_session_tried
    if _http_session is not None:
        return _http_session
    if _http_session_tried:
        return None
    _http_session_tried = True
    try:
        import requests
        s = requests.Session()
        s.headers.update(_HTTP_HEADERS)
        _http_session = s
        print("[+] 卡图下载已启用连接复用（requests.Session，连续查卡更快）")
    except Exception:
        _http_session = None
    return _http_session


# 卡图缓存文件后缀约定：不同来源分开存，避免相互覆盖
_FULL_CARD_EXT = '.png'        # 完整卡面（render，带卡名/描述/数值）
_ART_EXT = '.art.jpg'          # 原画 512x（无文字）
_ART256_EXT = '.art256.jpg'    # 原画 256x
_TILE_EXT = '.tile.png'        # 长条缩略图（兜底）
_LEGACY_EXT = '.jpg'           # 旧版缓存（原画），仅作离线兜底


def _is_valid_image(path, min_bytes=512):
    """校验文件是否为有效图片（按文件头魔数判断，避免把 HTML 错误页当成卡图）。"""
    try:
        if os.path.getsize(path) < min_bytes:
            return False
        with open(path, 'rb') as f:
            head = f.read(12)
    except OSError:
        return False
    if head[:8] == b'\x89PNG\r\n\x1a\n':          # PNG
        return True
    if head[:3] == b'\xff\xd8\xff':               # JPEG
        return True
    if head[:4] == b'RIFF' and head[8:12] == b'WEBP':   # WebP
        return True
    if head[:2] in (b'BM',):                      # BMP
        return True
    if head[:6] in (b'GIF87a', b'GIF89a'):        # GIF
        return True
    return False


def _is_full_card(path):
    """判断缓存文件是否为「完整卡面」：render 输出宽高比约 0.66（如 512x776），
    据此排除方形原画（1.0）与长条缩略图（4.3），避免把旧的非完整卡面当成完整卡面直接返回。"""
    if not _is_valid_image(path):
        return False
    try:
        with Image.open(path) as im:
            w, h = im.size
    except Exception:
        return False
    if h < 300:
        return False
    return 0.58 <= (w / float(h)) <= 0.76


def _download_url(url, local_path, timeout=8):
    """下载文件到本地，失败抛异常。
    优先用带 keep-alive 的 Session（复用连接与 TLS，连续查卡更快），否则回退 urllib。"""
    sess = _get_http_session()
    if sess is not None:
        resp = sess.get(url, timeout=timeout)
        resp.raise_for_status()
        with open(local_path, 'wb') as f:
            f.write(resp.content)
        return
    req = urllib.request.Request(url, headers=_HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(local_path, 'wb') as f:
        f.write(resp.read())


def download_card_image(card_name):
    """下载/获取本地缓存的卡牌图片，返回本地路径或 None。
    按优先级依次尝试，任一成功即返回：
      1) 本地缓存的「完整卡面」（带卡名/描述/数值）
      2) hearthstonejson render 512x zhCN（完整卡面，首选）
      3) render 512x enUS / 256x zhCN（完整卡面，备选）
      4) 原画 512x / 256x（无文字）
      5) tiles 长条缩略图（兜底）
    关键修正：render 接口要用「卡牌 id」（如 ETC_399），此前误用 dbfId，
    导致完整卡面请求全部 404、最终降级成无文字的原画。
    所有请求带浏览器 UA + Referer，避免 403。"""
    safe_name = _safe_filename(card_name)

    card = card_db.get(card_name, {})
    card_id = card.get('id', '')        # 如 "ETC_399"（render 用这个，不是 dbfId）
    dbf_id = card.get('dbfId', '')

    full_path = os.path.join(IMAGE_DIR, safe_name + _FULL_CARD_EXT)
    legacy_path = os.path.join(IMAGE_DIR, safe_name + _LEGACY_EXT)

    # ---- 1) 本地已缓存「完整卡面」→ 直接返回 ----
    if _is_full_card(full_path):
        return full_path

    # ---- 2) 构造候选 URL 列表（完整卡面优先；render 用卡牌 id，不是 dbfId）----
    candidates = []
    if card_id:
        candidates.append((f"https://art.hearthstonejson.com/v1/render/latest/zhCN/512x/{card_id}.png", _FULL_CARD_EXT))
        candidates.append((f"https://art.hearthstonejson.com/v1/render/latest/enUS/512x/{card_id}.png", _FULL_CARD_EXT))
        candidates.append((f"https://art.hearthstonejson.com/v1/render/latest/zhCN/256x/{card_id}.png", _FULL_CARD_EXT))
        candidates.append((f"https://art.hearthstonejson.com/v1/512x/{card_id}.jpg", _ART_EXT))
        candidates.append((f"https://art.hearthstonejson.com/v1/512x/{card_id}.webp", _ART_EXT))
        candidates.append((f"https://art.hearthstonejson.com/v1/256x/{card_id}.jpg", _ART256_EXT))
        candidates.append((f"https://art.hearthstonejson.com/v1/tiles/{card_id}.png", _TILE_EXT))

    if not candidates:
        if _is_valid_image(legacy_path):      # 无 id/dbfId 时退回旧缓存
            return legacy_path
        print(f"[!] 卡牌「{card_name}」缺少 id 和 dbfId，无法下载卡图")
        return None

    last_err = None
    for url, ext in candidates:
        target = os.path.join(IMAGE_DIR, safe_name + ext)
        try:
            _download_url(url, target)
            if not _is_valid_image(target):    # 非图片（如 HTML 错误页）视为失败
                try:
                    os.remove(target)
                except OSError:
                    pass
                last_err = f"{url} -> 非有效图片"
                continue
            return target
        except Exception as e:
            last_err = f"{url} -> {e}"
            try:
                if os.path.exists(target):
                    os.remove(target)
            except OSError:
                pass

    # ---- 3) 网络全部失败 → 退回旧缓存（离线兜底）----
    for p in (full_path, os.path.join(IMAGE_DIR, safe_name + _ART_EXT),
              os.path.join(IMAGE_DIR, safe_name + _ART256_EXT),
              os.path.join(IMAGE_DIR, safe_name + _TILE_EXT),
              legacy_path):
        if _is_valid_image(p):
            return p

    print(f"[!] 下载卡图失败（已尝试 {len(candidates)} 个源）：{last_err}")
    return None


# ==================== 后台工作线程（执行耗时操作，绝不碰 UI） ====================

def _worker_f7():
    """后台线程：截图 + 多预处理识别 + 匹配 + 分级兜底 + 下载卡图（预览层已由主线程隐藏）。
    在「识别中」「加载图片中」两个等待阶段投递过程提示，避免用户以为卡住。"""
    global ocr_busy
    try:
        region = get_mouse_region()
        # 1. 截图（此时预览层已隐藏）。提示窗必须在截图完成之后才显示，否则会被拍进识别区。
        img = pyautogui.screenshot(region=region)
        msg_queue.put(('tip', '正在识别…', 'info'))
        # 2. 保存实际截图方便调试
        try:
            cap_path = os.path.join(SCRIPT_DIR, 'last_capture.png')
            cv2.imwrite(cap_path, cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        except Exception:
            pass
        # 3. 多预处理识别（灰度1x / 放大2x / 放大2x增强 → 按坐标拼接）
        t0 = time.time()
        cands, best_conf, detail = _ocr_name_region(img)
        raw, matched = _pick_name(cands)
        stage = '首遍' if matched else None
        # 4. 首遍未命中 → 分级兜底（二级 cv 灰度放大3倍；三级 rec_medium）
        if not matched:
            matched, stage = _rescue_single(img, cands)
        ms = int((time.time() - t0) * 1000)
        # 5. 仍匹配不到 → 提示识别失败（不再复制原文）
        if not matched:
            print(f"[!] 识别失败：未匹配到卡名（OCR原文=\"{raw or '空'}\"，耗时{ms}ms）")
            msg_queue.put(('f7_fail', f'识别失败（原文:{raw or "空"}）'))
            return
        # 6. 复制到剪贴板（pyperclip 线程安全）
        card_name = matched
        pyperclip.copy(card_name)
        # 7. 下载/读取卡图（首次需联网，先给「加载图片中」提示）
        msg_queue.put(('tip', '正在加载图片…', 'info'))
        img_path = download_card_image(card_name)
        print(f"[+] 识别成功: {card_name}（{stage}，耗时{ms}ms，已复制到剪贴板）")
        msg_queue.put(('f7_done', card_name, img_path, None))
    except Exception as e:
        import traceback
        traceback.print_exc()
        msg_queue.put(('f7_fail', str(e)))
    finally:
        ocr_busy = False


def _worker_f8():
    """后台线程：保存调试截图"""
    try:
        region = get_mouse_region()
        img = pyautogui.screenshot(region=region)
        debug_path = os.path.join(SCRIPT_DIR, 'capture_debug.png')
        img.save(debug_path)
        msg_queue.put(('f8_done', debug_path, None))
    except Exception as e:
        msg_queue.put(('f8_done', None, str(e)))


# ==================== 主线程 UI 操作 ====================

def _hide_preview_now():
    """主线程：立即隐藏预览层"""
    if SHOW_PREVIEW and preview_root is not None:
        try:
            preview_root.withdraw()
        except Exception:
            pass


def _show_preview_now():
    """主线程：恢复预览层显示"""
    if SHOW_PREVIEW and preview_root is not None:
        try:
            preview_root.deiconify()
        except Exception:
            pass


def show_card_popup(img_path):
    """主线程：显示卡图浮窗"""
    global popup_hide_timer
    if not img_path or not os.path.exists(img_path):
        return
    try:
        try:
            img = Image.open(img_path).resize(CARD_POPUP_SIZE, Image.Resampling.LANCZOS)
        except AttributeError:
            img = Image.open(img_path).resize(CARD_POPUP_SIZE, Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(img)
        popup_label.config(text='', image=tk_img)
        popup_label.image = tk_img  # 防止被 GC
        px, py = get_popup_pos()
        popup_root.geometry(f"{CARD_POPUP_SIZE[0]}x{CARD_POPUP_SIZE[1]}+{px}+{py}")
        popup_root.deiconify()
        if popup_hide_timer is not None:
            try:
                popup_root.after_cancel(popup_hide_timer)
            except Exception:
                pass
        popup_hide_timer = popup_root.after(POPUP_DURATION, lambda: popup_root.withdraw())
    except Exception as e:
        print(f"[!] 弹窗显示错误: {e}")


def show_notice(text, kind='info', auto_hide_ms=None):
    """主线程：在鼠标附近显示文字提示浮窗（复用卡图弹窗实例）。
    kind='info'：深色底（用于「正在识别…」「正在加载图片…」等过程提示）；
    kind='error'：红底（用于「识别失败」）。
    auto_hide_ms=None：不自动隐藏，等后续事件（卡图出现 / 失败）替换；否则到时收起。"""
    global popup_hide_timer
    try:
        if kind == 'error':
            bg, fg = '#B00020', 'white'
        else:
            bg, fg = '#1E1E1E', '#FFFFFF'
        popup_label.config(image='', text=text, bg=bg, fg=fg,
                           font=('Microsoft YaHei', 15, 'bold'))
        popup_label.image = None
        px, py = get_popup_pos()
        popup_root.geometry(f"{TOAST_SIZE[0]}x{TOAST_SIZE[1]}+{px}+{py}")
        popup_root.deiconify()
        if popup_hide_timer is not None:
            try:
                popup_root.after_cancel(popup_hide_timer)
            except Exception:
                pass
        if auto_hide_ms is None:
            popup_hide_timer = None
        else:
            popup_hide_timer = popup_root.after(auto_hide_ms, lambda: popup_root.withdraw())
    except Exception as e:
        print(f"[!] 提示显示错误: {e}")


def show_toast(text):
    """兼容旧调用：显示红底「识别失败」类提示。"""
    show_notice(text, kind='error', auto_hide_ms=POPUP_DURATION)


def update_preview():
    """主线程定时刷新红蓝框位置（50ms 一次）"""
    if preview_canvas is not None and red_rect is not None and blue_rect is not None:
        try:
            x1, y1, w, h = get_mouse_region()
            preview_canvas.coords(red_rect, x1, y1, x1 + w, y1 + h)
            px, py = get_popup_pos()
            pw, ph = CARD_POPUP_SIZE
            preview_canvas.coords(blue_rect, px, py, px + pw, py + ph)
        except Exception:
            pass
    if popup_root is not None and popup_root.winfo_exists():
        popup_root.after(50, update_preview)


def _on_mouse_click(x, y, button, pressed):
    """全局鼠标回调（运行在 pynput 监听线程）：按下鼠标右键 → 触发与 F7 完全相同的识别流程。
    只向消息队列投递，绝不在此直接操作 UI 或执行耗时任务。"""
    if _pynput_mouse is not None and pressed and button == _pynput_mouse.Button.right:
        msg_queue.put(('f7',))


def process_queue():
    """主线程：处理来自后台线程/热键回调的消息"""
    global ocr_busy
    try:
        while not msg_queue.empty():
            msg = msg_queue.get()
            cmd = msg[0]

            # -------- 过程提示：正在识别 / 正在加载图片 --------
            if cmd == 'tip':
                _, text, kind = msg
                show_notice(text, kind=kind)

            # -------- 识别区热键调节（平移 / 改尺寸 / 重置 / 保存） --------
            elif cmd == 'adj':
                _, act, arg = msg
                _apply_adjust(act, arg)

            # -------- F7：识别卡名 --------
            elif cmd == 'f7':
                if not engine_loaded:
                    err = engine_error if engine_error else "引擎正在加载，请稍候..."
                    print(f"[!] OCR 引擎未就绪: {err}")
                    continue
                if ocr_busy:
                    print("[*] 正在识别中，请稍候...")
                    continue
                ocr_busy = True
                # 第一步：主线程隐藏预览层
                _hide_preview_now()
                # 第二步：等待窗口真正重绘消失后，在后台线程截图+OCR
                def _start_f7_worker():
                    threading.Thread(target=_worker_f7, daemon=True).start()
                popup_root.after(HIDE_WINDOW_DELAY_MS, _start_f7_worker)

            elif cmd == 'f7_done':
                # 识别完成，恢复预览层
                _show_preview_now()
                _, card_name, img_path, err = msg
                if err:
                    print(f"[!] 识别失败: {err}")
                    show_toast("识别失败")
                elif img_path:
                    show_card_popup(img_path)
                else:
                    # 识别成功但卡图下载/读取失败：给出提示（卡名已复制）
                    print(f"[!] 卡图获取失败: {card_name}（卡名已复制到剪贴板）")
                    show_notice("卡图下载失败\n卡名已复制", kind='error', auto_hide_ms=POPUP_DURATION)

            elif cmd == 'f7_fail':
                # 匹配不到卡名：恢复预览层 + 明确提示识别失败（不复制原文）
                _show_preview_now()
                _, reason = msg
                print(f"[!] 识别失败: {reason}")
                show_toast("识别失败")

            # -------- F8：保存调试截图 --------
            elif cmd == 'f8':
                _hide_preview_now()
                def _start_f8_worker():
                    threading.Thread(target=_worker_f8, daemon=True).start()
                popup_root.after(HIDE_WINDOW_DELAY_MS, _start_f8_worker)

            elif cmd == 'f8_done':
                _show_preview_now()
                _, path, err = msg
                if err:
                    print(f"[!] 保存调试截图失败: {err}")
                else:
                    print(f"[+] 调试截图已保存: {path}")

            # -------- F9：测试弹窗 --------
            elif cmd == 'f9':
                img_path = None
                # 优先找"窃贼"
                for name, card in card_db.items():
                    if "窃贼" in name:
                        img_path = download_card_image(name)
                        break
                # 没有就用已缓存的任意一张
                if img_path is None and os.path.isdir(IMAGE_DIR):
                    for fname in os.listdir(IMAGE_DIR):
                        if fname.endswith('.png'):
                            img_path = os.path.join(IMAGE_DIR, fname)
                            break
                if img_path:
                    show_card_popup(img_path)
                    print(f"[+] 测试弹窗: {os.path.basename(img_path)}")
                else:
                    print("[!] 没有可用的测试卡图，请先按 F7 识别一张卡")

            # -------- ESC：退出 --------
            elif cmd == 'exit':
                _cleanup_and_exit()
                return
    except Exception as e:
        print(f"[!] 消息处理异常: {e}")

    if popup_root is not None and popup_root.winfo_exists():
        popup_root.after(80, process_queue)


def _cleanup_and_exit():
    """清理资源并退出"""
    try:
        keyboard.unhook_all()
    except Exception:
        pass
    try:
        if mouse_listener is not None:
            mouse_listener.stop()
    except Exception:
        pass
    try:
        if preview_root is not None:
            preview_root.destroy()
    except Exception:
        pass
    try:
        if popup_root is not None:
            popup_root.quit()
            popup_root.destroy()
    except Exception:
        pass
    print("[*] 工具已退出")
    os._exit(0)


# ==================== UI 初始化 ====================

def init_ui():
    """主线程：创建所有 Tkinter 窗口和控件"""
    global popup_root, popup_label
    global preview_root, preview_canvas, red_rect, blue_rect

    # 卡图弹窗（主 Tk 实例）
    popup_root = tk.Tk()
    popup_root.withdraw()
    popup_root.overrideredirect(True)       # 无边框
    popup_root.attributes('-topmost', True) # 置顶
    popup_root.attributes('-alpha', 0.95)
    popup_label = tk.Label(popup_root, bg='black')
    popup_label.pack(fill=tk.BOTH, expand=True)

    # 实时预览层（红蓝框）—— Toplevel 依附于 popup_root
    if SHOW_PREVIEW:
        preview_root = tk.Toplevel(popup_root)
        preview_root.overrideredirect(True)
        preview_root.attributes('-topmost', True)
        preview_root.attributes('-transparentcolor', 'black')  # 黑色区域透明、点击穿透
        preview_root.attributes('-alpha', 0.8)
        preview_root.geometry(f"{screen_w}x{screen_h}+0+0")
        preview_canvas = tk.Canvas(
            preview_root,
            width=screen_w, height=screen_h,
            bg='black', highlightthickness=0
        )
        preview_canvas.pack()
        # 红框：OCR 识别区
        red_rect = preview_canvas.create_rectangle(0, 0, 0, 0, outline='red', width=2)
        # 蓝框：卡图弹窗区
        blue_rect = preview_canvas.create_rectangle(0, 0, 0, 0, outline='blue', width=2)


# ==================== 入口 ====================

def _check_assets():
    """启动自检：检查 cards.json 与三级兜底模型是否就位。缺失只提示、不抛异常、不阻塞启动。"""
    # 卡库
    db_path = os.path.join(SCRIPT_DIR, 'cards.json')
    if os.path.exists(db_path):
        print(f"[+] 卡牌数据库就位：cards.json（当前已加载 {len(card_db)} 张）")
    else:
        print(f"[!] 未找到 cards.json（路径：{db_path}），匹配与卡图功能不可用")
    # 三级兜底模型（缺失时二级 cv 灰度放大仍生效，程序不崩）
    if _find_model_file(REC_MEDIUM_FILENAME):
        print(f"[+] 三级兜底模型就位：{REC_MEDIUM_FILENAME}")
    else:
        print(f"[!] 未找到 {REC_MEDIUM_FILENAME}，三级兜底不可用（二级 cv 灰度放大仍生效）")


def main():
    global mouse_listener
    print("=" * 60)
    print("  炉石传说 卡牌名识别复制工具（RapidOCR + 卡图浮窗）")
    print("=" * 60)

    # 初始化顺序：全局变量 → 加载配置/卡库 → 创建窗口 → 启动刷新 → 绑热键 → 后台加载OCR → mainloop

    # 1. 加载配置、卡牌数据库，并自检兜底模型
    _load_config()
    load_card_db()
    _check_assets()
    print("-" * 60)
    print("  F7  - 识别鼠标附近卡名 → 复制并显示卡图")
    print("  鼠标右键 - 识别鼠标附近卡名（与 F7 完全相同）")
    print("  F8  - 保存识别区域截图（调试用）")
    print("  F9  - 测试卡图弹窗")
    print("  ESC - 退出工具")
    print("-" * 60)
    print("  识别区调节（红色框即识别区；改完自动写入 single_card_config.json）：")
    print("    Ctrl+Alt+↑↓←→        平移识别区（每步 10px）")
    print("    Ctrl+Alt+Shift+←/→   调识别区宽度")
    print("    Ctrl+Alt+Shift+↑/↓   调识别区高度")
    print("    Ctrl+Alt+R  恢复默认    Ctrl+Alt+S  立即保存")
    print("-" * 60)

    # 2. 创建 UI 窗口
    print("[*] 初始化界面...")
    init_ui()

    # 3. 启动预览红蓝框实时刷新
    if SHOW_PREVIEW:
        update_preview()

    # 4. 绑定热键（回调只往队列发消息，绝不直接操作 UI 或执行耗时任务）
    keyboard.add_hotkey('f7', lambda: msg_queue.put(('f7',)))
    keyboard.add_hotkey('f8', lambda: msg_queue.put(('f8',)))
    keyboard.add_hotkey('f9', lambda: msg_queue.put(('f9',)))
    keyboard.add_hotkey('esc', lambda: msg_queue.put(('exit',)))

    # 4.2 识别区调节热键（Ctrl+Alt 组合，避开游戏常用键；回调只投递队列，UI 在主线程改）
    keyboard.add_hotkey('ctrl+alt+left',  lambda: msg_queue.put(('adj', 'move', (-ADJUST_MOVE_STEP, 0))))
    keyboard.add_hotkey('ctrl+alt+right', lambda: msg_queue.put(('adj', 'move', ( ADJUST_MOVE_STEP, 0))))
    keyboard.add_hotkey('ctrl+alt+up',    lambda: msg_queue.put(('adj', 'move', (0, -ADJUST_MOVE_STEP))))
    keyboard.add_hotkey('ctrl+alt+down',  lambda: msg_queue.put(('adj', 'move', (0,  ADJUST_MOVE_STEP))))
    keyboard.add_hotkey('ctrl+alt+shift+left',  lambda: msg_queue.put(('adj', 'size', (-ADJUST_SIZE_STEP, 0))))
    keyboard.add_hotkey('ctrl+alt+shift+right', lambda: msg_queue.put(('adj', 'size', ( ADJUST_SIZE_STEP, 0))))
    keyboard.add_hotkey('ctrl+alt+shift+up',    lambda: msg_queue.put(('adj', 'size', (0,  ADJUST_SIZE_STEP))))
    keyboard.add_hotkey('ctrl+alt+shift+down',  lambda: msg_queue.put(('adj', 'size', (0, -ADJUST_SIZE_STEP))))
    keyboard.add_hotkey('ctrl+alt+r', lambda: msg_queue.put(('adj', 'reset', None)))
    keyboard.add_hotkey('ctrl+alt+s', lambda: msg_queue.put(('adj', 'save', None)))

    # 4.1 启动全局鼠标监听：鼠标右键 = 触发识别（与 F7 等效；回调只投递队列）
    if _pynput_mouse is not None:
        try:
            mouse_listener = _pynput_mouse.Listener(on_click=_on_mouse_click)
            mouse_listener.daemon = True
            mouse_listener.start()
            print("[+] 鼠标右键触发已启用")
        except Exception as e:
            mouse_listener = None
            print(f"[!] 鼠标右键监听启动失败: {e}（仍可用 F7）")
    else:
        print("[!] 未检测到 pynput，鼠标右键触发不可用（仍可用 F7）")

    # 5. 启动主线程消息队列轮询
    popup_root.after(100, process_queue)

    # 6. 后台线程加载 OCR 引擎（不阻塞 UI 显示）
    print("[*] 后台加载 OCR 引擎中...（模型随包内置，无需联网）")
    threading.Thread(target=init_ocr_engine, daemon=True).start()

    # 6.1 后台预热卡图下载连接（复用连接与 TLS，连续查卡更省时）
    threading.Thread(target=_get_http_session, daemon=True).start()

    # 7. 进入 Tkinter 主循环（主线程唯一阻塞点）
    try:
        popup_root.mainloop()
    except KeyboardInterrupt:
        _cleanup_and_exit()


if __name__ == "__main__":
    main()
