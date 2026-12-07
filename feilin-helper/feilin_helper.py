# -*- coding: utf-8 -*-
"""
炉石传说 - 费林「或此或彼」谜题双卡辅助工具
- 双识别区固定居中（左右独立，可拖动）
- Ctrl+滚轮=宽  Shift+滚轮=高  Alt+滚轮=垂直  Ctrl+Shift+滚轮=间距
- 键盘: Ctrl+↑↓宽  Shift+↑↓高  Alt+↑↓垂直  Alt+←→间距  Alt+0重置
- 按住Ctrl进入拖拽模式：8个等大小半透明矩形把手，拖完松开Ctrl更新位置
- 拖动金色卡名把手=移动卡名框（三维跟随）；拖动彩色把手=微调三维位置
- M键 = 一键将左侧布局镜像到右侧
- F5识别判定（选老版本；同版本OCR三维数值找假卡）
- F8保存调试图  R清除提示  F6计数器归零  ESC退出
"""
import os, sys, json, time, datetime, queue, threading, ctypes, difflib
import numpy as np
import cv2
import pyautogui
import keyboard
import pyperclip
from PIL import Image, ImageDraw, ImageFont, ImageTk
import tkinter as tk

# ==================== 配置参数 ====================
# 以下内置默认值已按用户实际调试好的配置固化（feilin_config.json 中除 count 外的全部参数）
REGION_W_DEFAULT = 0.19
REGION_H_DEFAULT = 0.08
REGION_CY_DEFAULT = -16
REGION_GAP_DEFAULT = 0.12
STAT_BOX_PX = 70
HIDE_WINDOW_DELAY_MS = 120
OCR_LANG = 'ch'
FUZZY_THRESHOLD = 0.45
# 提示不再自动消失：用户在卡名识别区一定范围内点击，视为已做出选择，提示随即消失
NAME_CLICK_MARGIN_PX = 60   # 点击判定范围（在卡名矩形基础上向四周扩展的像素）
# 三维识别区相对卡名中心的默认偏移（单位：卡名框宽/高倍数）
STAT_COST_DX_W_DEFAULT, STAT_COST_DY_H_DEFAULT = -0.29120879120879123, -1.9186046511627908
STAT_ATK_DX_W_DEFAULT,  STAT_ATK_DY_H_DEFAULT  = -0.28846153846153844, +1.7790697674418605
STAT_HP_DX_W_DEFAULT,   STAT_HP_DY_H_DEFAULT   = +0.2774725274725275, +1.7325581395348837
# 左右卡名水平偏移默认值（同样来自用户调试好的配置）
LEFT_DX_DEFAULT = -67
RIGHT_DX_DEFAULT = 64
# 滚轮/键盘调参步进
STEP_W = 0.005
STEP_H = 0.004
STEP_V = 15
STEP_GAP = 0.005
MOVE_THROTTLE_MS = 30
# =================================================

# 打包（PyInstaller frozen）后 __file__ 指向内部目录，需改用 exe 所在目录，
# 这样 cards.json / feilin_config.json / logs / 日志 才会落在 exe 旁边并保持可写。
if getattr(sys, 'frozen', False):
    SCRIPT_DIR = os.path.dirname(sys.executable)
else:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(SCRIPT_DIR, 'feilin_config.json')
VERSIONS_PATH = os.path.join(SCRIPT_DIR, 'versions.json')  # 真实发布日期表（阶段二：判定改为按日期比较）
LOG_DIR = os.path.join(SCRIPT_DIR, 'logs')
LOG_PATH = os.path.join(SCRIPT_DIR, 'feilin_log.txt')
# ---- 检测输入尺度（根治"整行漏检"的关键参数）----
# 卡名识别区是一条扁条（高约 70~90px）。RapidOCR 的检测前处理会把短边不足 limit_side_len 的
# 输入放大到该值：默认 736 会把扁条放大七八倍，字号远超检测模型见过的量级，导致整行文字被漏检
# （表现为"同一张卡，识别区高矮差几像素，一个能认一个报空"），同时也拖慢速度。
# 实测把上限降到 128 后，扁条只放大 1~2 倍，14 档条高全部稳定命中，单张耗时从约 2s 降到 0.2s。
# 可在此微调（建议 96~192）：条更小/更大时按需调整；改 feilin_config.json 的 det_limit_side_len 即可，不必改代码。
DET_LIMIT_SIDE_LEN_DEFAULT = 128
DET_LIMIT_SIDE_LEN_MIN = 96
DET_LIMIT_SIDE_LEN_MAX = 192

# ---- A方案：卡名识别失败时的分级兜底 ----
# 正常题仍用内置 small 模型（快）；仅当 small 三套预处理 + 重试仍无法匹配卡库时，
# 才对失败的那一侧卡名区分级兜底（命中即止，正常题完全不触发）：
#   二级：用 OpenCV 灰度 + 放大 3 倍仍走 small，成本低，可兜住个别仍压在检测临界线的样本；
#   三级：加载 rec_medium 识别模型重跑。它特征更宽，能认对"旗标骷髅"这类笔画密集生僻字
#         （这类失败是识别模型本身认不出，检测尺度无法解决）。
# rec_medium 放在 exe 同级的 models/ 目录；缺失或加载失败时静默跳过该级，退化为仅 small，不影响主流程。
REC_MEDIUM_FILENAME = 'PP-OCRv6_rec_medium.onnx'
# 二级兜底：OpenCV 灰度放大倍数（卡名压临界线时，3 倍能稳定把整行文字送过检测）
RESCUE_CV_SCALE = 3
# 三级兜底：rec_medium 引擎逐档尝试的放大倍数（命中即止，1 倍通常已足够）
MEDIUM_RESCUE_SCALES = (1, 2, 3)
# 是否在后台预加载 rec_medium：默认 False（不常驻；识别失败触发三级时才加载，约 1s）。
MEDIUM_PRELOAD = False

# ---------- 全局变量 ----------
ocr_engine = None
ocr_backend = None   # 'rapidocr' 或 'paddleocr'
ocr_engine_rec_medium = None   # A方案：rec_medium 识别引擎（延迟加载，仅在三级兜底时用）
_rec_medium_engine_tried = False  # A方案：是否已尝试加载过（避免反复重试）
det_limit_side_len = DET_LIMIT_SIDE_LEN_DEFAULT  # 检测输入短边归一到该值（可由 feilin_config.json 覆盖）
engine_loaded = False
ocr_busy = False
card_db = {}
card_text = {}  # 卡牌描述文本（清洗后的效果文本）
card_type = {}  # 卡牌类型 MINION/SPELL/WEAPON/...
card_db_norm = {}  # 归一化标点后的卡名 → 原始卡名（解决 OCR 把 · 识成 • 、中文逗号识成英文逗号 等匹配失败）
card_is_reprint = {}  # 该卡当前记录是否来自"重印/汇集类"系列
card_versions = {}  # 卡名 -> [(ord, 版本名, cost, atk, hp), ...] 该卡在 cards.json 中的全部可收集版本（供多版本卡安全判定）
card_version_choices = {}  # 卡名 -> [{ord,set_id,set_name,date,icon}, ...] 剔噪后的多版本候选（第3步：多版本确认面板取图标与日期）
# 重印/汇集类系列：收录的是历史旧卡的重印/重制版（核心系列每年轮换、时光之穴为狂野重制、传承/阿尔萨斯之路/活动为汇集）。
# 这些系列的"序号"不代表卡牌原始年代，判定版本时应让位于原始系列。
REPRINT_SETS = {'CORE','CORE_HIDDEN','WONDERS','LEGACY','PATH_OF_ARTHAS','EVENT'}
# 多版本候选剔除名单（第2步·建库剔噪）：核心系列/核心隐藏卡/英雄皮肤没有与卡牌原始扩展一一对应的独立年代，
# 若参与"多版本卡年代区间"计算，会把一张老卡的上界抬到 2021-03-30 附近，造成"区间重叠"的假弹窗。
# 故这几类不进入多版本候选，只保留原扩展 + 正式重印（如时光之穴 WONDERS）。
MULTI_EXCLUDE_SETS = {'CORE', 'CORE_HIDDEN', 'HERO_SKINS'}
set_index = {}
# 版本表（versions.json 加载结果）：set 代号 -> {name, ord, reprint, mini, mini_name, mini_ord, icon}
# ord 由真实发布日期换算成整数序号（儒略日天数），迷你卡走 mini_ord；判定逻辑仍是比大小，不改动原有比较分支。
ver_table = {}

# —— 迷你/职业系列图标（第4步·运行时三层叠加）——
# 不做离线合成成品图：运行时按 z 序把 深色底图 + 卡包外框 + 最上层素材 叠成一张小图（见 _mini_icon_photo）。
# 最上层素材默认取所属主版本水印，个别迷你包由 mini.top_layer 指定独立图案；
# 其位置可由该迷你包的 mini.top_layer_params 个别覆盖（如星际英雄传徽记需单独下调），不影响其它迷你包。
mini_scheme = {}          # versions.json 的 mini_icon_scheme（enabled / placement_params）
card_mini = {}            # 卡名 -> {'main_set','mini_name','mini_date','kind'}（仅迷你/职业系列卡）
mini_icon_cache = {}      # (main_set, top_layer, size, 位置覆盖) -> ImageTk.PhotoImage 缓存
# 三层叠加默认参数（与 versions.json 的 mini_icon_scheme.placement_params 对应；缺省时回退到这里）
MINI_BG_RGB = (18, 19, 24)          # 深色底图（与面板其它图标配色一致）
MINI_RADIUS_RATIO = 0.22            # 圆角半径 / 边长
MINI_FRAME_LEFT_RATIO = 0.02        # 外框贴左
MINI_FRAME_H_RATIO = 0.95           # 外框高约占 95%
MINI_FRAME_TOPSHIFT_RATIO = -0.02   # 外框垂直居中略偏上
MINI_WM_LEFT_RATIO = 0.27           # 水印横向起点
MINI_WM_TOP_RATIO = 0.06            # 水印距顶
MINI_WM_W_RATIO = 0.72              # 水印宽约占 72%，右缘略微出框
screen_w, screen_h = pyautogui.size()
screen_cx = screen_w // 2
screen_cy = screen_h // 2

# 当前识别区参数（可由滚轮/键盘/拖动修改，保存到config）
cur_w = REGION_W_DEFAULT
cur_h = REGION_H_DEFAULT
cur_cy = REGION_CY_DEFAULT
cur_gap = REGION_GAP_DEFAULT
cur_count = 0
# 同版本三维OCR开关：True=开启自动判假（OCR三维数值比对），False=关闭（显示图鉴数值+描述，人工核对）
# 默认值按用户调试好的配置固化（其配置中该开关为关闭）
cur_stat_ocr = False
# 左右卡名独立水平偏移（拖动后偏离对称位置，0表示在对称位置）
cur_left_dx = LEFT_DX_DEFAULT
cur_right_dx = RIGHT_DX_DEFAULT
# 左右独立三维偏移（相对卡名中心，宽高倍数）
l_cost_dxw, l_cost_dyh = STAT_COST_DX_W_DEFAULT, STAT_COST_DY_H_DEFAULT
l_atk_dxw,  l_atk_dyh  = STAT_ATK_DX_W_DEFAULT,  STAT_ATK_DY_H_DEFAULT
l_hp_dxw,   l_hp_dyh   = STAT_HP_DX_W_DEFAULT,   STAT_HP_DY_H_DEFAULT
r_cost_dxw, r_cost_dyh = STAT_COST_DX_W_DEFAULT, STAT_COST_DY_H_DEFAULT
r_atk_dxw,  r_atk_dyh  = STAT_ATK_DX_W_DEFAULT,  STAT_ATK_DY_H_DEFAULT
r_hp_dxw,   r_hp_dyh   = STAT_HP_DX_W_DEFAULT,   STAT_HP_DY_H_DEFAULT

# Tkinter对象
overlay_root = None
overlay_canvas = None
left_rect = right_rect = None
# 三维预览小框（正常状态显示）
l_cost_box = l_atk_box = l_hp_box = None
r_cost_box = r_atk_box = r_hp_box = None
l_cost_txt = l_atk_txt = l_hp_txt = None
r_cost_txt = r_atk_txt = r_hp_txt = None
# 计数器
counter_root = None
counter_label = None
counter_val = 0

# 拖拽状态
drag_mode = False
drag_handles = []   # 拖拽模式下8个把手 [(id, side, key, x1,y1,x2,y2)]
drag_active = False
drag_target = None  # (side, key)
drag_start_mx = drag_start_my = 0
drag_orig_rect = None  # (x1,y1,x2,y2) 拖动开始时把手矩形位置
drag_offsets = None    # 所有把手在拖动开始时的矩形快照 [(id, ox1,oy1,ox2,oy2)]
last_move_time = 0

# 提示对象
result_items = []
result_hide_timer = None   # 兼容保留（已不再使用自动消失定时器）
result_state = None        # 当前提示类型：None / different_version / same_version_fake / same_version_manual
last_advice = None         # 最近一次识别给出的建议方向：'left'/'right'/'manual'/'failed'
last_advice_detail = ''    # 建议详情（用于日志对比）

# —— 多版本确认面板（第3步）——
mv_state = None      # 当前多版本题状态 dict（两侧候选/已选版本/底层数据）；None=无面板
mv_hits = []         # 面板候选命中区 [(side, idx, (x1,y1,x2,y2), cand)]
mv_row_cache = {}    # 候选行图片缓存 (icon_file,row_w,row_h,selected) -> PhotoImage

# 日志
_log_fp = None              # 当前日志文件句柄
_log_session_start = None   # 本轮（启动/归档后）开始时间
_log_recognitions = 0       # 本轮识别次数
_log_has_content = False    # 本轮日志是否有实质内容（非仅头部），空日志归档时跳过
_log_ocr_start_time = None  # 本次OCR开始时间（用于计时）

# 滚轮监听
_HAS_PYNPUT = False
mouse_listener = None
ctrl_held = False
shift_held = False
alt_held = False
last_wheel_time = 0

# 主线程消息队列
msg_queue = queue.Queue()

# ==================== 配置持久化 ====================
def _load_config():
    global cur_w, cur_h, cur_cy, cur_gap, cur_count, cur_stat_ocr
    global cur_left_dx, cur_right_dx
    global l_cost_dxw,l_cost_dyh,l_atk_dxw,l_atk_dyh,l_hp_dxw,l_hp_dyh
    global r_cost_dxw,r_cost_dyh,r_atk_dxw,r_atk_dyh,r_hp_dxw,r_hp_dyh
    global det_limit_side_len
    if not os.path.exists(CONFIG_PATH):
        print("[*] 使用默认参数")
        return
    try:
        with open(CONFIG_PATH,'r',encoding='utf-8') as f:
            cfg = json.load(f)
        cur_w = float(cfg.get('region_w', REGION_W_DEFAULT))
        cur_h = float(cfg.get('region_h', REGION_H_DEFAULT))
        cur_cy = int(cfg.get('region_cy', REGION_CY_DEFAULT))
        cur_gap = float(cfg.get('region_gap', REGION_GAP_DEFAULT))
        # 第5条优化：启动时计数强制归零（中途退出保留的计数对新对局无意义）
        cur_count = 0
        cur_stat_ocr = bool(cfg.get('stat_ocr', True))
        # 检测输入尺度（根治扁条"整行漏检"）：可调，超范围自动夹取到 96~192
        det_limit_side_len = int(cfg.get('det_limit_side_len', DET_LIMIT_SIDE_LEN_DEFAULT))
        det_limit_side_len = max(DET_LIMIT_SIDE_LEN_MIN, min(DET_LIMIT_SIDE_LEN_MAX, det_limit_side_len))
        cur_left_dx = int(cfg.get('left_dx', LEFT_DX_DEFAULT))
        cur_right_dx = int(cfg.get('right_dx', RIGHT_DX_DEFAULT))
        l_cost_dxw = float(cfg.get('l_cost_dxw', STAT_COST_DX_W_DEFAULT))
        l_cost_dyh = float(cfg.get('l_cost_dyh', STAT_COST_DY_H_DEFAULT))
        l_atk_dxw  = float(cfg.get('l_atk_dxw',  STAT_ATK_DX_W_DEFAULT))
        l_atk_dyh  = float(cfg.get('l_atk_dyh',  STAT_ATK_DY_H_DEFAULT))
        l_hp_dxw   = float(cfg.get('l_hp_dxw',   STAT_HP_DX_W_DEFAULT))
        l_hp_dyh   = float(cfg.get('l_hp_dyh',   STAT_HP_DY_H_DEFAULT))
        r_cost_dxw = float(cfg.get('r_cost_dxw', STAT_COST_DX_W_DEFAULT))
        r_cost_dyh = float(cfg.get('r_cost_dyh', STAT_COST_DY_H_DEFAULT))
        r_atk_dxw  = float(cfg.get('r_atk_dxw',  STAT_ATK_DX_W_DEFAULT))
        r_atk_dyh  = float(cfg.get('r_atk_dyh',  STAT_ATK_DY_H_DEFAULT))
        r_hp_dxw   = float(cfg.get('r_hp_dxw',   STAT_HP_DX_W_DEFAULT))
        r_hp_dyh   = float(cfg.get('r_hp_dyh',   STAT_HP_DY_H_DEFAULT))
        mode_str = '开启' if cur_stat_ocr else '关闭'
        print(f"[+] 已加载配置：宽={cur_w:.3f} 高={cur_h:.3f} 垂直={cur_cy}px 间距={cur_gap:.3f} 三维OCR={mode_str}")
    except Exception as e:
        print(f"[!] 配置文件读取失败，使用默认值: {e}")

def _save_config():
    try:
        cfg = {
            'region_w': cur_w, 'region_h': cur_h, 'region_cy': cur_cy,
            'region_gap': cur_gap, 'count': cur_count,
            'stat_ocr': cur_stat_ocr,
            'det_limit_side_len': det_limit_side_len,
            'left_dx': cur_left_dx, 'right_dx': cur_right_dx,
            'l_cost_dxw':l_cost_dxw,'l_cost_dyh':l_cost_dyh,
            'l_atk_dxw':l_atk_dxw,  'l_atk_dyh':l_atk_dyh,
            'l_hp_dxw':l_hp_dxw,    'l_hp_dyh':l_hp_dyh,
            'r_cost_dxw':r_cost_dxw,'r_cost_dyh':r_cost_dyh,
            'r_atk_dxw':r_atk_dxw,  'r_atk_dyh':r_atk_dyh,
            'r_hp_dxw':r_hp_dxw,    'r_hp_dyh':r_hp_dyh,
        }
        tmp = CONFIG_PATH + '.tmp'
        with open(tmp,'w',encoding='utf-8') as f:
            json.dump(cfg,f,indent=2,ensure_ascii=False)
        os.replace(tmp, CONFIG_PATH)
    except Exception as e:
        print(f"[!] 保存配置失败: {e}")

# ==================== 日志系统 ====================
def _log(msg: str):
    """写一行日志到当前日志文件（自动加时间戳）"""
    global _log_fp, _log_has_content
    try:
        if _log_fp is None or _log_fp.closed:
            return
        ts = time.strftime('%H:%M:%S')
        _log_fp.write(f'[{ts}] {msg}\n')
        _log_fp.flush()
        _log_has_content = True
    except Exception as e:
        print(f'[!] 日志写入失败: {e}')

def _log_header():
    """写日志头部（启动或归档后）"""
    global _log_session_start, _log_recognitions
    _log_session_start = time.time()
    _log_recognitions = 0
    mode_str = '开启（自动OCR三维数值判假）' if cur_stat_ocr else '关闭（显示图鉴数值+描述，人工核对）'
    _log('='*56)
    _log(f'日志开始，累计计数={cur_count}，三维OCR={mode_str}')
    _log(f'[配置] w={cur_w:.3f} h={cur_h:.3f} cy={cur_cy}px gap={cur_gap:.3f} 左dx={cur_left_dx} 右dx={cur_right_dx}')

def _log_init():
    """初始化日志：创建logs目录，打开日志文件，写头部"""
    global _log_fp, _log_has_content
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        _log_fp = open(LOG_PATH, 'a', encoding='utf-8')
        _log_has_content = False
        _log_header()
        print(f"[+] 日志文件：{LOG_PATH}")
    except Exception as e:
        print(f"[!] 日志初始化失败: {e}")
        _log_fp = None

def _archive_log(reason='归零归档', reopen=True):
    """归档当前日志：将feilin_log.txt保存为带时间戳副本，然后清空重新开始。
    空日志（只有头部没有实质记录）跳过归档。
    reopen=False 时只归档、不重开新日志（供 ESC 退出路径专用）。
    """
    global _log_fp, _log_has_content, _log_session_start, _log_recognitions
    try:
        if _log_fp and not _log_fp.closed:
            _log('-'*56)
            _log(f'日志结束（{reason}），本轮共识别 {_log_recognitions} 次')
            _log_fp.flush()
            _log_fp.close()
            _log_fp = None
        if not _log_has_content:
            # 空日志：不归档，直接删除原文件重新开始
            try:
                if os.path.exists(LOG_PATH):
                    os.remove(LOG_PATH)
            except Exception:
                pass
        else:
            # 归档：移动到 logs/feilin_log_YYYYMMDD_HHMMSS.txt
            ts = time.strftime('%Y%m%d_%H%M%S')
            arc_name = f'feilin_log_{ts}.txt'
            arc_path = os.path.join(LOG_DIR, arc_name)
            try:
                os.replace(LOG_PATH, arc_path)
                print(f"[+] 日志已归档：{arc_path}")
            except Exception as e:
                print(f"[!] 日志归档失败（保留原文件）: {e}")
        if reopen:
            # 重新打开新日志，写头部
            _log_fp = open(LOG_PATH, 'a', encoding='utf-8')
            _log_has_content = False
            _log_header()
    except Exception as e:
        print(f'[!] 日志归档处理失败: {e}')
        # 兜底：尝试重新打开
        try:
            _log_fp = open(LOG_PATH, 'a', encoding='utf-8')
            _log_has_content = False
        except Exception:
            _log_fp = None

def _log_close(reason='程序退出'):
    """程序退出时关闭日志"""
    global _log_fp
    if _log_fp and not _log_fp.closed:
        _log('-'*56)
        _log(f'日志结束（{reason}），本轮共识别 {_log_recognitions} 次，累计计数={cur_count}')
        try:
            _log_fp.flush()
            _log_fp.close()
        except Exception:
            pass
        _log_fp = None

def _log_recognitions_safe():
    """识别成功一次，安全累加本轮识别计数（在主线程调用）"""
    global _log_recognitions
    try:
        _log_recognitions += 1
    except Exception:
        _log_recognitions = 1

# ==================== 卡牌数据库 ====================
def _date_to_ord(dstr):
    """'YYYY-MM-DD' → 用于比较的整数序号（儒略日天数）。解析失败返回 None。"""
    if not dstr:
        return None
    try:
        return datetime.date.fromisoformat(str(dstr)).toordinal()
    except Exception:
        return None

def _fmt_ord(o):
    """版本序号 → 供日志/界面显示的文本。日期制下序号即天数，转成 'YYYY-MM-DD'；否则原样输出数字。"""
    if isinstance(o, int) and 700000 < o < 800000:
        try:
            return datetime.date.fromordinal(o).isoformat()
        except Exception:
            pass
    try:
        return f'{o:g}'
    except Exception:
        return str(o)

def load_versions():
    """加载真实发布日期表 versions.json。
    成功则填充 ver_table（判定改用日期制），返回 True；失败返回 False，由 build_set_index 回退内置旧表。"""
    global ver_table, mini_scheme
    ver_table = {}
    mini_scheme = {}
    if not os.path.exists(VERSIONS_PATH):
        print(f"[!] 未找到版本表 versions.json：{VERSIONS_PATH}（将回退内置序号表）")
        return False
    try:
        with open(VERSIONS_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"[!] 版本表解析失败：{e}（将回退内置序号表）")
        return False
    sets = data.get('sets') or {}
    mini_scheme = data.get('mini_icon_scheme') or {}
    fallback_days = int(data.get('fallback_offset_days') or 1)
    # 第一遍：解析各条目日期序号，并找出最大序号（供无固定日期的活动卡统一排在最后）
    max_ord = None
    for sid, info in sets.items():
        o = _date_to_ord(info.get('date'))
        if o is not None and (max_ord is None or o > max_ord):
            max_ord = o
        mini = info.get('mini')
        if mini:
            mo = _date_to_ord(mini.get('date'))
            if mo is None and o is not None:
                mo = o + fallback_days   # 迷你/职业系列未登记精确日期时的兜底：主版本日期 + 1 天
            if mo is not None and (max_ord is None or mo > max_ord):
                max_ord = mo
    tail_ord = (max_ord + 1) if max_ord is not None else None  # 无日期条目（如活动）统一排在最后
    # 第二遍：写入 ver_table
    for sid, info in sets.items():
        o = _date_to_ord(info.get('date'))
        mini = info.get('mini') or None
        mo = None
        if mini:
            mo = _date_to_ord(mini.get('date'))
            if mo is None and o is not None:
                mo = o + fallback_days
        ver_table[sid] = {
            'name': info.get('name') or sid,
            'ord': o if o is not None else tail_ord,
            'reprint': bool(info.get('reprint')),
            'mini': mini,
            'mini_name': (mini.get('name') if mini else None),
            'mini_ord': mo,
            'icon': info.get('icon'),
        }
    n_mini = sum(1 for r in ver_table.values() if r['mini_ord'] is not None)
    print(f"[+] 版本表已加载：{len(ver_table)} 个系列（按真实发布日期判定），其中迷你/职业系列 {n_mini} 个")
    _mi_on = bool(mini_scheme.get('enabled'))
    print(f"[+] 迷你/职业系列图标：{'运行时三层叠加（已启用）' if _mi_on else '未启用（versions.json 中 mini_icon_scheme.enabled=false）'}")
    return True

def build_set_index():
    """返回 {set代号: (版本名, 发布序号)}。
    优先使用 versions.json 的真实发布日期（序号=日期天数），缺失时回退下方内置旧序号表。"""
    if ver_table:
        idx = {}
        for sid, rec in ver_table.items():
            o = rec['ord']
            idx[sid] = (rec['name'], o if o is not None else -1)
        # 以下两个系列不参与判定，但登记名称以免触发"未收录"告警（与 versions.json 的 excluded 一致）
        idx.setdefault('HERO_SKINS', ('英雄皮肤', -1))
        idx.setdefault('CORE_HIDDEN', ('核心(隐藏)', -1))
        return idx
    # ---- 回退：内置旧序号表（仅在 versions.json 不可用时使用）----
    return {
        'EXPERT1':('经典基础包',1.0),'VANILLA':('经典基础包',1.0),
        'NAXX':('纳克萨玛斯的诅咒',3.0),'GVG':('地精大战侏儒',4.0),
        'BRM':('黑石山的火焰',5.0),'TGT':('冠军的试炼',6.0),'LOE':('探险者协会',7.0),
        'OG':('上古之神的低语',8.0),'KARA':('卡拉赞之夜',9.0),'GANGS':('龙争虎斗加基森',10.0),
        'UNGORO':('勇闯安戈洛',11.0),'ICECROWN':('冰封王座的骑士',12.0),
        'LOOTAPALOOZA':('狗头人与地下世界',13.0),'GILNEAS':('女巫森林',14.0),
        'BOOMSDAY':('砰砰计划',15.0),'TROLL':('拉斯塔哈的大乱斗',16.0),
        'DALARAN':('暗影崛起',17.0),'ULDUM':('奥丹姆奇兵',18.0),
        'DRAGONS':('巨龙降临',19.0),
    # 迦拉克隆的觉醒(巨龙年末章冒险)的35张奖励牌在游戏收藏里无独立水印，统一显示为巨龙降临标志，
    # 故与 DRAGONS 同取 19.0（二者同题时按"同版本看数值"处理，已由乘风而起vs火球滚滚截图证实）。
        'YEAR_OF_THE_DRAGON':('巨龙降临',19.0),
        'DEMON_HUNTER_INITIATE':('恶魔猎手新兵',19.3),
        'BLACK_TEMPLE':('外域的灰烬',20.0),'SCHOLOMANCE':('通灵学园',21.0),
        'DARKMOON_FAIRE':('疯狂的暗月马戏团',22.0),
        'THE_BARRENS':('贫瘠之地的锤炼',23.0),
        'STORMWIND':('暴风城下的集结',25.0),
        'ALTERAC_VALLEY':('奥特兰克的决裂',26.0),
        'THE_SUNKEN_CITY':('探寻沉没之城',27.0),
        'REVENDRETH':('纳斯利亚堡的悬案',28.0),
        'BATTLE_OF_THE_BANDS':('传奇音乐节',30.0),
        'TITANS':('泰坦诸神',31.0),
        'WILD_WEST':('决战荒芜之地',32.0),
        'WHIZBANGS_WORKSHOP':('威兹班的工坊',33.0),
        'ISLAND_VACATION':('胜地历险记',34.0),
        'SPACE':('深暗领域',35.0),
        'EMERALD_DREAM':('翡翠梦境',36.0),
        'THE_LOST_CITY':('安戈洛龟途',37.0),
        'CATACLYSM':('大地的裂变',39.0),
        'PRISONER_OF_DALARAN':('逃离紫罗兰监狱',40.0),
        'CORE':('核心系列',0.5),'VSC':('怀旧经典',1.0),'HERO_SKINS':('英雄皮肤',-1),
        'BATTLEGROUNDS':('酒馆战棋',-1),'MERCADENARIES':('佣兵战纪',-1),
        'TAVERNS_OF_TIME':('时光酒馆',12.5),
        # ---- 2022 年起炉石改用了一批新的 set 代号，以下为 cards.json 实际使用、旧表缺失的代号 ----
        'RETURN_OF_THE_LICH_KING':('巫妖王的进军',29.0),   # 2022-12-07
        'PATH_OF_ARTHAS':('阿尔萨斯之路',29.5),            # 巫妖王的进军冒险（2023-02）
        'WONDERS':('时光之穴',31.5),                       # 2023-09 狂野重制合集
        'TIME_TRAVEL':('穿越时间流',38.0),                 # 2025-11-05
        'ESCAPEFROM_VIOLET_HOLD':('逃离紫罗兰监狱',40.0),  # 2026-07-01（即旧表中的 PRISONER_OF_DALARAN）
        'BE':('黑暗帝国的统治',41.0),                      # 2026-10-21
        'EVENT':('活动',41.5),                             # 各版本促销活动卡
        'LEGACY':('传承',1.0),                             # 传承（经典系）
        'CORE_HIDDEN':('核心系列',0.5),                    # 核心系列隐藏卡
    }

import re
def _clean_card_text(raw):
    """清洗炉石卡牌文本里的富文本标记，返回纯文本"""
    if not raw:
        return ''
    s = raw
    # 去掉 <b></b><i></i> 等标签
    s = re.sub(r'<[^>]+>', '', s)
    # 去掉 $ 加数字的高亮标记（如 $6）
    s = re.sub(r'\$(\d+)', r'\1', s)
    # 去掉 [x] 类引用标记
    s = s.replace('[x]','').replace('[X]','')
    # 换行和多余空白规范化
    s = s.replace('\r\n','\n').replace('\r','\n')
    # 连续多空行压缩为单空行，单行首尾去空白
    lines = [ln.strip() for ln in s.split('\n')]
    lines = [ln for ln in lines if ln]
    return '\n'.join(lines)

def load_card_db():
    global card_db, card_text, card_type, card_db_norm, card_version_choices, card_mini
    db_path = os.path.join(SCRIPT_DIR,'cards.json')
    if not os.path.exists(db_path):
        print(f"[!] 未找到 cards.json: {db_path}")
        return
    with open(db_path,'r',encoding='utf-8') as f:
        cards = json.load(f)
    n = 0
    unknown_sets = set()
    for c in cards:
        if not c.get('collectible', False):
            continue
        name = (c.get('name') or '').strip()
        if not name:
            continue
        sid = c.get('set','UNKNOWN')
        if sid not in set_index:
            unknown_sets.add(sid)
        sname, sord = set_index.get(sid, (sid, -1))
        if c.get('isMiniSet', False):
            rec = ver_table.get(sid)
            if rec and rec.get('mini_ord') is not None:
                # 迷你/职业系列：改用官方独立上线日作为版本序号（不再与主版本同段）
                sord = rec['mini_ord']
                # 记录该卡属于哪个迷你/职业系列，供第4步在结果里叠三层图标 + 系列名 + 日期
                card_mini[name] = {
                    'main_set': sid,
                    'mini_name': rec.get('mini_name') or '',
                    'mini_date': _fmt_ord(rec['mini_ord']),
                    'kind': ((rec.get('mini') or {}).get('kind') or 'mini'),
                    # 最上层素材：由 versions.json 的 mini.top_layer 指定（个别迷你包为独立图案）；
                    # 为空则运行时回退到所属主版本水印 icons_by_set/<SET>.png
                    'top_layer': ((rec.get('mini') or {}).get('top_layer') or None),
                    # 该迷你包的三层位置个别覆盖（mini.top_layer_params，键名同 placement_params）；
                    # 为空则用全局参数。如星际英雄传徽记需单独下调垂直位置。
                    'top_layer_params': ((rec.get('mini') or {}).get('top_layer_params') or None),
                }
                sname = (rec.get('mini_name') or sname) + '(迷你包)'
            elif sord == -1:
                # 未收录 / 不参与判定的系列（如核心隐藏卡）：保持原样，不当作迷你卡处理
                pass
            else:
                # 已登记主版本但未登记 mini 的系列兜底：日期制下 +1 天；回退旧表时沿用 +0.3
                sord = (sord + 1) if ver_table else (sord + 0.3)
                sname = sname + '(迷你包)'
        cost = c.get('cost')
        atk  = c.get('attack')
        hp   = c.get('health')
        is_rep = sid in REPRINT_SETS
        # 记录该卡名的全部版本：同一张卡可能同时存在原版与重印版（核心系列/时光之穴等），
        # 供"多版本卡安全判定"使用（判定时若各版本年代区间重叠，则提示人工核对卡面水印）。
        cv = card_versions.setdefault(name, [])
        if not any(abs(v[0]-sord) < 1e-9 and v[1] == sname for v in cv):
            # 附带记录原始 set 代号（第6元素），供下面剔除核心/皮肤噪声；末尾统一裁剪回 5 元组。
            cv.append((sord, sname, cost, atk, hp, sid))
        prev = card_db.get(name)
        if prev is None:
            card_db[name] = (sord, sname, cost, atk, hp)
            card_is_reprint[name] = is_rep
            card_text[name] = _clean_card_text(c.get('text') or '')
            card_type[name] = (c.get('type') or '').strip()
            n += 1
        else:
            prev_rep = card_is_reprint.get(name, False)
            # 非重印记录优先于重印记录；同为重印/同为非重印时取序号更大者
            if (prev_rep and not is_rep) or (prev_rep == is_rep and sord > prev[0]):
                card_db[name] = (sord, sname, cost, atk, hp)
                card_is_reprint[name] = is_rep
                card_text[name] = _clean_card_text(c.get('text') or '')
                card_type[name] = (c.get('type') or '').strip()
    # 建库剔噪（第2步）：从多版本候选中剔除核心系列/核心隐藏卡/英雄皮肤，
    # 避免它们把某张卡的"年代区间"上界抬到核心年版本的日期、与对手区间重叠而误弹窗。
    # 若某张卡只在被剔除的系列里出现，则原样保留，保证它仍能参与判定（不会整卡消失）。
    card_version_choices.clear()
    for _nm, _lst in card_versions.items():
        if any(len(v) > 5 for v in _lst):
            _kept = [v for v in _lst if len(v) > 5 and v[5] not in MULTI_EXCLUDE_SETS]
            if not _kept:
                # 全部版本都落在被剔除的系列里（核心独有卡 / 英雄皮肤）：只保留一个版本，
                # 既保证该卡仍能被识别（不整卡消失），又避免多个同名皮肤版本触发"多版本弹窗"。
                _kept = [min((v for v in _lst if len(v) > 5),
                             key=lambda x: (x[0], str(x[1])))]
            card_versions[_nm] = [tuple(v[:5]) for v in _kept]
            # 多版本确认面板（第3步）：保留 set 代号，供面板显示 图标 + 版本名 + 发布日期
            _choices = []
            for v in sorted(_kept, key=lambda x: (x[0], str(x[1]))):
                _rec = ver_table.get(v[5]) or {}
                _choices.append({'ord': v[0], 'set_id': v[5], 'set_name': v[1],
                                 'date': _fmt_ord(v[0]), 'icon': _rec.get('icon')})
            card_version_choices[_nm] = _choices
    card_db_norm = { _norm_punct(name): name for name in card_db }
    print(f"[+] 卡牌数据库已加载，共 {n} 张可收集卡")
    if unknown_sets:
        print(f"[!] 警告：以下系列代号未收录，涉及卡牌的版本判定会退回人工核对：{sorted(unknown_sets)}")
        print("    （如需自动判定，请在 build_set_index() 中补入这些代号及其发布序号）")

# ==================== OCR相关 ====================
def ocr_image(np_img):
    """OCR识别，返回 [(text, score), ...]。
    默认引擎 RapidOCR（ONNX，模型随包内置，可完全离线）；不可用时回退 PaddleOCR。"""
    results = []
    if ocr_engine is None:
        return results
    try:
        if ocr_backend == 'rapidocr':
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
        else:
            # PaddleOCR 3.x predict 接口
            pred = ocr_engine.predict(np_img)
            for res in pred:
                texts, scores = None, None
                if hasattr(res, 'rec_texts'):
                    texts = res.rec_texts
                if hasattr(res, 'rec_scores'):
                    scores = res.rec_scores
                if texts is None and isinstance(res, dict):
                    texts = res.get('rec_texts')
                    scores = res.get('rec_scores')
                if not texts:
                    continue
                if not scores:
                    scores = [1.0] * len(texts)
                for t, sc in zip(texts, scores):
                    t = str(t).strip()
                    if t:
                        results.append((t, float(sc)))
    except Exception as e:
        print(f"[!] OCR 异常: {e}")
    return results

def ocr_image_ex(np_img, engine=None):
    """OCR识别，返回 [(text, score, cx, cy), ...]，cx/cy 为文本框中心坐标。
    仅用于按版面位置排序拼接（卡名被切成多段时靠它还原左右顺序）；回退引擎无坐标时用序号占位。
    engine：可选，指定专用引擎（A方案的 medium 识别模型）；不传则用全局主引擎。"""
    out_res = []
    eng = engine if engine is not None else ocr_engine
    if eng is None:
        return out_res
    try:
        if ocr_backend == 'rapidocr':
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
        else:
            for i, (t, sc) in enumerate(ocr_image(np_img)):
                out_res.append((t, sc, float(i), 0.0))
    except Exception as e:
        print(f"[!] OCR 异常: {e}")
    return out_res

def _parse_digit(text):
    if not text: return None
    s = text.strip()
    if not s: return None
    if s.isdigit() and len(s) <= 2:
        return int(s)
    if len(s) >= 1 and s[0].isdigit():
        try: return int(s[0])
        except: pass
    for i,ch in enumerate(s):
        if ch.isdigit():
            try: return int(ch)
            except: continue
    repl = {'O':'0','o':'0','Q':'0','D':'0',
            'l':'1','I':'1','i':'1','|':'1','/':'1','一':'1','了':'1',
            'Z':'2','z':'2','二':'2',
            'B':'8','S':'5','s':'5','G':'6','b':'6','T':'7'}
    for k,v in repl.items():
        if k in s:
            try: return int(v)
            except: pass
    return None

def _ocr_stat(rect):
    x1,y1,x2,y2 = rect
    w,h = x2-x1, y2-y1
    if w<=10 or h<=10: return None
    pad = 8
    sx1,sy1,sx2,sy2 = max(0,x1-pad),max(0,y1-pad),min(screen_w,x2+pad),min(screen_h,y2+pad)
    img = pyautogui.screenshot(region=(sx1,sy1,sx2-sx1,sy2-sy1))
    results = ocr_image(np.array(img))
    if not results: return None
    best = max(results, key=lambda r:r[1])
    return _parse_digit(best[0])

def _norm_punct(s):
    """统一卡名标点：中点类→·，英文逗号→中文逗号，去空格。
    用于消除 OCR 与卡库之间仅因标点写法不同导致的匹配失败（如 • 与 · 、, 与 ，）。"""
    if not s: return s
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

def fuzzy_match(text):
    if not text or not card_db: return None
    # 先做标点归一化精确匹配：解决 •/·、英文逗号/中文逗号 等写法差异
    norm = _norm_punct(text)
    if norm in card_db_norm: return card_db_norm[norm]
    if norm in card_db: return norm
    if text in card_db: return text
    text = norm
    best = None; best_score = 0
    for name in card_db:
        if name in text or text in name:
            if abs(len(name)-len(text)) <= 2:
                return name
    for name in card_db:
        sc = difflib.SequenceMatcher(None,text,name).ratio()
        if sc > best_score:
            best_score = sc; best = name
    if best and best_score >= FUZZY_THRESHOLD:
        max_ed = max(2, len(text)//3)
        ed = _levenshtein(text, best)
        if ed <= max_ed:
            return best
    return None

def _levenshtein(a,b):
    la,lb = len(a),len(b)
    if abs(la-lb)>max(2,la//3): return 999
    dp = list(range(lb+1))
    for i,ca in enumerate(a,1):
        prev = dp[0]; dp[0] = i
        for j,cb in enumerate(b,1):
            cur = dp[j]
            dp[j] = min(dp[j]+1,dp[j-1]+1, prev+(ca!=cb))
            prev = cur
    return dp[lb]

# ==================== 区域几何计算 ====================
def _name_rect(cx, cy, rw, rh):
    return (int(cx-rw/2), int(cy-rh/2), int(cx+rw/2), int(cy+rh/2))

def _stat_rect(cx, cy, dx_w, dy_h, rw, rh):
    sx = cx + dx_w*rw
    sy = cy + dy_h*rh
    hs = STAT_BOX_PX//2
    return (int(sx-hs), int(sy-hs), int(sx+hs), int(sy+hs))

def get_two_regions():
    rw = int(screen_w*cur_w); rh = int(screen_h*cur_h)
    cy = screen_cy + cur_cy
    # 卡名中心
    lcx = screen_cx - (screen_w*cur_gap)/2 + cur_left_dx
    rcx = screen_cx + (screen_w*cur_gap)/2 + cur_right_dx
    lname = _name_rect(lcx, cy, rw, rh)
    rname = _name_rect(rcx, cy, rw, rh)
    lcost = _stat_rect(lcx,cy,l_cost_dxw,l_cost_dyh,rw,rh)
    latk  = _stat_rect(lcx,cy,l_atk_dxw, l_atk_dyh, rw,rh)
    lhp   = _stat_rect(lcx,cy,l_hp_dxw,  l_hp_dyh,  rw,rh)
    rcost = _stat_rect(rcx,cy,r_cost_dxw,r_cost_dyh,rw,rh)
    ratk  = _stat_rect(rcx,cy,r_atk_dxw, r_atk_dyh, rw,rh)
    rhp   = _stat_rect(rcx,cy,r_hp_dxw,  r_hp_dyh,  rw,rh)
    return (lname,rname), (lcost,latk,lhp), (rcost,ratk,rhp), (rw,rh), (lcx,rcx,cy)

# ==================== 预览/把手绘制 ====================
def _clear_result():
    global result_items, result_hide_timer, result_state, mv_hits
    if result_hide_timer:
        try: overlay_root.after_cancel(result_hide_timer)
        except: pass
        result_hide_timer = None
    for it in result_items:
        try: overlay_canvas.delete(it)
        except: pass
    result_items = []
    result_state = None
    mv_hits = []

def _click_in_name_range(mx, my):
    """判断点击点是否落在任一侧卡名识别区（向外扩展 NAME_CLICK_MARGIN_PX）内。
    返回值：'left' / 'right' / None（未命中）
    """
    try:
        (lname,rname),(_,_,_),(_,_,_),(_,_),_ = get_two_regions()
    except Exception:
        return None
    # 先检查左侧
    x1,y1,x2,y2 = lname
    if (x1 - NAME_CLICK_MARGIN_PX) <= mx <= (x2 + NAME_CLICK_MARGIN_PX) and \
       (y1 - NAME_CLICK_MARGIN_PX) <= my <= (y2 + NAME_CLICK_MARGIN_PX):
        return 'left'
    x1,y1,x2,y2 = rname
    if (x1 - NAME_CLICK_MARGIN_PX) <= mx <= (x2 + NAME_CLICK_MARGIN_PX) and \
       (y1 - NAME_CLICK_MARGIN_PX) <= my <= (y2 + NAME_CLICK_MARGIN_PX):
        return 'right'
    return None

def _dist_point_rect(mx, my, rect):
    """点到矩形中心的距离"""
    x1,y1,x2,y2 = rect
    cx, cy = (x1+x2)/2, (y1+y2)/2
    return ((mx-cx)**2 + (my-cy)**2)**0.5

def _hide_preview():
    try: overlay_root.withdraw()
    except: pass

def _show_preview():
    try: overlay_root.deiconify()
    except: pass

def redraw_preview():
    """正常状态：显示金框+彩色小数字框"""
    if not overlay_canvas: return
    (lname,rname),(lcost,latk,lhp),(rcost,ratk,rhp),(_,_),_ = get_two_regions()
    overlay_canvas.coords(left_rect,  *lname)
    overlay_canvas.coords(right_rect, *rname)
    for hid,r in zip([l_cost_box,l_atk_box,l_hp_box,r_cost_box,r_atk_box,r_hp_box],
                     [lcost,latk,lhp,rcost,ratk,rhp]):
        overlay_canvas.coords(hid, *r)

def _enter_drag_mode():
    """进入拖拽模式：隐藏预览，显示8个等大小把手"""
    global drag_mode, drag_handles
    drag_mode = True
    # 删除所有预览元素的视觉（保留对象，不删ID）
    try:
        overlay_canvas.itemconfig(left_rect, state='hidden')
        overlay_canvas.itemconfig(right_rect, state='hidden')
        for h in [l_cost_box,l_atk_box,l_hp_box,r_cost_box,r_atk_box,r_hp_box]:
            overlay_canvas.itemconfig(h, state='hidden')
        for t in [l_cost_txt,l_atk_txt,l_hp_txt,r_cost_txt,r_atk_txt,r_hp_txt]:
            overlay_canvas.itemconfig(t, state='hidden')
    except: pass
    _clear_result()
    (lname,rname),(lcost,latk,lhp),(rcost,ratk,rhp),(_,_),_ = get_two_regions()
    drag_handles = []
    # 卡名把手：与识别区等大小，金色半透明填充+金边
    for side,name_rect in [('left',lname),('right',rname)]:
        x1,y1,x2,y2 = name_rect
        h = overlay_canvas.create_rectangle(x1,y1,x2,y2, fill='gold', outline='gold',
                                            width=2, stipple='gray50')
        drag_handles.append((h, side, 'card', x1,y1,x2,y2))
        # 中心文字标签
        cx,cy = (x1+x2)//2,(y1+y2)//2
        overlay_canvas.create_text(cx,cy,text='卡',fill='black',font=('微软雅黑',16,'bold'),tags='_drag')
    # 三维把手：STAT_BOX_PX大小，对应颜色半透明填充
    stat_defs = [
        ('left','cost', lcost, '#4A90E2','费'),
        ('left','atk',  latk,  '#F5A623','攻'),
        ('left','hp',   lhp,   '#E74C3C','血'),
        ('right','cost',rcost, '#4A90E2','费'),
        ('right','atk', ratk,  '#F5A623','攻'),
        ('right','hp',  rhp,   '#E74C3C','血'),
    ]
    for side,key,rect,color,txt in stat_defs:
        x1,y1,x2,y2 = rect
        h = overlay_canvas.create_rectangle(x1,y1,x2,y2, fill=color, outline=color,
                                            width=2, stipple='gray50')
        drag_handles.append((h, side, key, x1,y1,x2,y2))
        cx,cy = (x1+x2)//2,(y1+y2)//2
        overlay_canvas.create_text(cx,cy,text=txt,fill='white',font=('微软雅黑',16,'bold'),tags='_drag')

def _exit_drag_mode_and_apply():
    """退出拖拽模式：根据8个把手最终位置计算参数，保存，恢复预览"""
    global drag_mode, drag_active, drag_target, drag_handles
    global cur_left_dx, cur_right_dx, cur_cy, cur_gap
    global l_cost_dxw,l_cost_dyh,l_atk_dxw,l_atk_dyh,l_hp_dxw,l_hp_dyh
    global r_cost_dxw,r_cost_dyh,r_atk_dxw,r_atk_dyh,r_hp_dxw,r_hp_dyh
    if not drag_mode:
        return
    # 从canvas上读取当前把手矩形坐标
    positions = {}
    for h,side,key,x1,y1,x2,y2 in drag_handles:
        try:
            c = overlay_canvas.coords(h)
            positions[(side,key)] = (c[0],c[1],c[2],c[3])
        except:
            positions[(side,key)] = (x1,y1,x2,y2)
    # 计算卡名中心和宽高
    rw = int(screen_w*cur_w); rh = int(screen_h*cur_h)
    cy = screen_cy + cur_cy
    # 左右卡名新中心
    lx1,ly1,lx2,ly2 = positions[('left','card')]
    rx1,ry1,rx2,ry2 = positions[('right','card')]
    new_lcx = (lx1+lx2)/2; new_lcy = (ly1+ly2)/2
    new_rcx = (rx1+rx2)/2; new_rcy = (ry1+ry2)/2
    # 卡名垂直位置以两侧平均为准（垂直方向应该同步）
    new_cy = int((new_lcy + new_rcy)/2)
    cur_cy = new_cy - screen_cy
    # 卡名水平偏移（相对于对称位置）
    sym_lcx = screen_cx - (screen_w*cur_gap)/2
    sym_rcx = screen_cx + (screen_w*cur_gap)/2
    cur_left_dx = int(new_lcx - sym_lcx)
    cur_right_dx = int(new_rcx - sym_rcx)
    # 三维相对卡名中心的偏移（单位：卡名框宽/高倍数）
    def _calc_stat_dxdy(side,key):
        sx1,sy1,sx2,sy2 = positions[(side,key)]
        scx = (sx1+sx2)/2; scy = (sy1+sy2)/2
        ncx = new_lcx if side=='left' else new_rcx
        ncy = new_lcy if side=='left' else new_rcy
        return (scx-ncx)/rw, (scy-ncy)/rh
    l_cost_dxw,l_cost_dyh = _calc_stat_dxdy('left','cost')
    l_atk_dxw, l_atk_dyh  = _calc_stat_dxdy('left','atk')
    l_hp_dxw,  l_hp_dyh   = _calc_stat_dxdy('left','hp')
    r_cost_dxw,r_cost_dyh = _calc_stat_dxdy('right','cost')
    r_atk_dxw, r_atk_dyh  = _calc_stat_dxdy('right','atk')
    r_hp_dxw,  r_hp_dyh   = _calc_stat_dxdy('right','hp')
    # 删除所有拖拽元素（把手和文字）
    for h,side,key,x1,y1,x2,y2 in drag_handles:
        try: overlay_canvas.delete(h)
        except: pass
    overlay_canvas.delete('_drag')
    drag_handles = []
    drag_mode = False
    drag_active = False
    drag_target = None
    # 恢复预览元素可见
    try:
        overlay_canvas.itemconfig(left_rect, state='normal')
        overlay_canvas.itemconfig(right_rect, state='normal')
        for h in [l_cost_box,l_atk_box,l_hp_box,r_cost_box,r_atk_box,r_hp_box]:
            overlay_canvas.itemconfig(h, state='normal')
        for t in [l_cost_txt,l_atk_txt,l_hp_txt,r_cost_txt,r_atk_txt,r_hp_txt]:
            overlay_canvas.itemconfig(t, state='normal')
    except: pass
    redraw_preview()
    _save_config()
    print(f"[+] 拖动完成，位置已保存")

def _move_drag_handle(hid, new_x1, new_y1, new_x2, new_y2):
    try:
        overlay_canvas.coords(hid, new_x1,new_y1,new_x2,new_y2)
    except: pass
    # 移动关联的文字标签（找把手中心的text）
    cx,cy = (new_x1+new_x2)//2,(new_y1+new_y2)//2
    # text是在创建后紧跟着创建的tags='_drag'项，我们通过find_closest找
    try:
        items = overlay_canvas.find_overlapping(new_x1,new_y1,new_x2,new_y2)
        for it in items:
            if overlay_canvas.type(it) == 'text':
                overlay_canvas.coords(it, cx, cy)
    except: pass

# ==================== 提示面板 ====================
def _draw_result(left, right, pick, reason, l_stats_ok=None, r_stats_ok=None,
                 l_stat_err=None, r_stat_err=None, stat_details=None):
    """单版本判定：清屏后绘制完整结果面板（绿色大面板 + 箭头 + 顶部大字 + 假卡标记）。"""
    _clear_result()
    _paint_result_panel(left, right, pick, reason, l_stats_ok, r_stats_ok,
                        l_stat_err, r_stat_err, stat_details)

def _paint_result_panel(left, right, pick, reason, l_stats_ok=None, r_stats_ok=None,
                        l_stat_err=None, r_stat_err=None, stat_details=None,
                        top_override=None, show_fake=True):
    """绘制结果面板本体（不清屏，供多版本确认叠加复用，保留候选面板以便重选）。
    top_override: 覆盖顶部大字文案；show_fake: 是否画「✗ 假卡」标记（多版本确认时对手是真卡，不画）。"""
    (lname,rname),(_,_,_),(_,_,_),(_,_),(_) = get_two_regions()
    # 迷你/职业系列图标（第4步）：仅当该侧卡牌属于迷你/职业系列时，在卡名区下方叠三层图标
    _draw_mini_badge('left', lname, left[0])
    _draw_mini_badge('right', rname, right[0])
    colors_pick = '#1E783C'; color_other = '#555555'
    # 被选中侧大面板
    ps = pick
    pr = rname if ps=='right' else lname
    px1,py1,px2,py2 = pr
    pw,ph = px2-px1, py2-py1
    panel_w = max(300, pw+80); panel_h = 160
    panel_x = (px1+px2)//2 - panel_w//2
    panel_y = py1 - panel_h - 20
    panel = overlay_canvas.create_rectangle(
        panel_x,panel_y,panel_x+panel_w,panel_y+panel_h,
        fill=colors_pick, outline='white', width=2)
    result_items.append(panel)
    side_name = left[0] if ps=='left' else right[0]
    set_name = left[1] if ps=='left' else right[1]
    other_name = right[0] if ps=='left' else left[0]
    other_set  = right[1] if ps=='left' else left[1]
    side_label = '左边' if ps=='left' else '右边'
    lines = [
        (f'▼ 点这张！（{side_label}）▼', 26, 'white'),
        (side_name, 20, 'white'),
        (f'【{reason}】{set_name}', 14, 'white'),
        (f'另一侧「{other_name}」是新版本', 13, '#d0d0d0'),
        (f'（{other_set}）', 12, '#b0b0b0'),
    ]
    if stat_details:
        lines.insert(2, (stat_details, 13, '#ffd700'))
    cy_text = panel_y + 22
    for txt,sz,col in lines:
        t = overlay_canvas.create_text(panel_x+panel_w//2, cy_text, text=txt,
                                       fill=col, font=('微软雅黑',sz,'bold'))
        result_items.append(t)
        cy_text += sz + 8
    # 箭头
    arrow_y = py1 - 10
    if ps=='left':
        ax = (px1+px2)//2
        tri = overlay_canvas.create_polygon(ax-25,arrow_y-30,ax+25,arrow_y-30,ax,arrow_y,
                                            fill='#00FF66', outline='white', width=2)
    else:
        ax = (px1+px2)//2
        tri = overlay_canvas.create_polygon(ax-25,arrow_y-30,ax+25,arrow_y-30,ax,arrow_y,
                                            fill='#00FF66', outline='white', width=2)
    result_items.append(tri)
    # 另一侧灰色小字
    os_ = rname if ps=='left' else lname
    ox1,oy1,ox2,oy2 = os_
    ot = overlay_canvas.create_text((ox1+ox2)//2, oy1-15,
                                    text=f'{other_name}（新版本，不点）',
                                    fill='#888888', font=('微软雅黑',11))
    result_items.append(ot)
    # 假卡标记（多版本确认时对手是真卡，不画）
    if show_fake:
        fake = 'right' if ps=='left' else 'left'
        fr = rname if fake=='right' else lname
        fx1,fy1,fx2,fy2 = fr
        fk = overlay_canvas.create_text((fx1+fx2)//2,(fy1+fy2)//2,text='✗ 假卡',
                                        fill='#FF3333',font=('微软雅黑',28,'bold'))
        result_items.append(fk)
    # 顶部大字
    top_text = f'◆ {side_label}是真卡，点{side_label} ◆'
    if top_override:
        top_text = top_override
    elif l_stats_ok == False or r_stats_ok == False:
        top_text = '◆ 同版本！已检测到假卡（数值被改），点绿色箭头那张'
    elif l_stats_ok is None or r_stats_ok is None:
        top_text = '⚠ 同版本！数值识别不全，请人工核对费用/攻击/生命'
    elif l_stats_ok and r_stats_ok:
        top_text = '⚠ 同版本！三维数值一致，请人工核对描述文字'
    tt = overlay_canvas.create_text(screen_cx, 60, text=top_text,
                                    fill='#FFD700' if ('一致' in top_text or '不全' in top_text) else '#00FF88',
                                    font=('微软雅黑',22,'bold'))
    result_items.append(tt)

def _wrap_text_to_width(text, max_width_px, font_obj):
    """按像素宽度手动换行：超过max_width_px就换行，保留原换行"""
    if not text:
        return ['']
    out_lines = []
    for raw_line in text.split('\n'):
        if not raw_line:
            out_lines.append('')
            continue
        cur = ''
        for ch in raw_line:
            test = cur + ch
            # 用Tk的font measure测量
            w = font_obj.measure(test)
            if w > max_width_px and cur:
                out_lines.append(cur)
                cur = ch
            else:
                cur = test
        if cur:
            out_lines.append(cur)
    return out_lines

# ==================== 迷你/职业系列图标（第4步·运行时三层叠加）====================
def _mini_layer_params(overrides=None):
    """取三层叠加位置参数：优先 versions.json 的 mini_icon_scheme.placement_params，缺省回退内置默认。
    overrides 为某个迷你包的个别覆盖（versions.json 中该 mini 的 top_layer_params，键名同 placement_params），
    有值的项覆盖全局值；仅影响这一张迷你水印，不影响其它迷你包。"""
    pp = {}
    try:
        pp = (mini_scheme.get('placement_params') or {}) if mini_scheme else {}
    except Exception:
        pp = {}
    ov = overrides if isinstance(overrides, dict) else {}

    def _g(k, d):
        v = ov.get(k)
        if v is None:
            v = pp.get(k)
        try:
            return float(v) if v is not None else d
        except Exception:
            return d

    return {
        'bg': MINI_BG_RGB,
        'radius': _g('backdrop_radius_ratio', MINI_RADIUS_RATIO),
        'f_left': _g('frame_left_ratio', MINI_FRAME_LEFT_RATIO),
        'f_h': _g('frame_height_ratio', MINI_FRAME_H_RATIO),
        'f_shift': _g('frame_top_shift_ratio', MINI_FRAME_TOPSHIFT_RATIO),
        'w_left': _g('watermark_left_ratio', MINI_WM_LEFT_RATIO),
        'w_top': _g('watermark_top_ratio', MINI_WM_TOP_RATIO),
        'w_w': _g('watermark_width_ratio', MINI_WM_W_RATIO),
    }

def _mini_icon_photo(main_set, size=48, top_layer=None, top_layer_params=None):
    """运行时按 z 序叠加三层（深色底图 → 卡包外框 → 最上层素材）得到迷你/职业系列图标。
    最上层素材优先用 top_layer（versions.json 中该 mini 的 top_layer，相对脚本目录），
    为空时回退到所属主版本的官方水印 icons_by_set/<SET>.png。
    top_layer_params 为该迷你包的三层位置个别覆盖（如星际英雄传徽记需单独下调垂直位置）。
    结果按 (main_set, top_layer, size, 位置覆盖) 缓存；素材缺失时对应层跳过，不抛异常、不影响识别。"""
    tl = (top_layer or '').strip()
    ov = top_layer_params if isinstance(top_layer_params, dict) else None
    okey = tuple(sorted((str(k), str(v)) for k, v in (ov or {}).items()))
    key = (main_set or '', tl, int(size), okey)
    if key in mini_icon_cache:
        return mini_icon_cache[key]
    S = max(16, int(size))
    p = _mini_layer_params(ov)
    im = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    # 第 1 层：深色圆角底图（程序生成，无需手绘素材）
    d = ImageDraw.Draw(im)
    rad = max(1, int(round(S * p['radius'])))
    try:
        d.rounded_rectangle([0, 0, S - 1, S - 1], radius=rad, fill=tuple(p['bg']) + (255,))
    except Exception:
        d.rectangle([0, 0, S - 1, S - 1], fill=tuple(p['bg']) + (255,))
    # 第 2 层：卡包外框线框（贴左，高约占 95%，垂直居中略偏上）
    fp = os.path.join(SCRIPT_DIR, 'mini_icon', 'frame_layer.png')
    if os.path.exists(fp):
        try:
            fr = Image.open(fp).convert('RGBA')
            fw, fh = fr.size
            nh = max(1, int(round(S * p['f_h'])))
            nw = max(1, int(round(fw * nh / fh)))
            fr = fr.resize((nw, nh), Image.LANCZOS)
            fx = int(round(S * p['f_left']))
            fy = int(round((S - nh) / 2.0 + S * p['f_shift']))
            im.alpha_composite(fr, (max(0, fx), max(0, fy)))
        except Exception:
            pass
    # 第 3 层：最上层素材（默认=所属主版本水印；个别迷你包由 top_layer 指定独立图案）
    #         宽约 72%，偏右上，右缘略微出框，盖在线框之上；过高时按高约束缩放，避免裁切
    wpath = None
    if tl:
        wpath = tl if os.path.isabs(tl) else os.path.join(SCRIPT_DIR, tl)
    elif main_set:
        wpath = os.path.join(SCRIPT_DIR, 'icons_by_set', str(main_set) + '.png')
    if wpath and os.path.exists(wpath):
        try:
            wm = Image.open(wpath).convert('RGBA')
            ww, wh = wm.size
            nw = max(1, int(round(S * p['w_w'])))
            nh = max(1, int(round(wh * nw / ww)))
            max_h = max(1, int(round(S * 0.95)))
            if nh > max_h:
                nh = max_h
                nw = max(1, int(round(ww * nh / wh)))
            wm = wm.resize((nw, nh), Image.LANCZOS)
            wx = int(round(S * p['w_left']))
            wy = int(round(S * p['w_top']))
            im.alpha_composite(wm, (max(0, wx), max(0, wy)))
        except Exception:
            pass
    ph = ImageTk.PhotoImage(im)
    mini_icon_cache[key] = ph
    return ph

def _mini_badge_text(info):
    """徽标文字：迷你/职业系列名 + 官方上线日。"""
    nm = info.get('mini_name') or '迷你系列'
    dt = info.get('mini_date') or ''
    kind = '职业系列' if info.get('kind') == 'job' else '迷你系列'
    return f'{nm}  {dt}（{kind}）'.strip()

def _draw_mini_badge(side, name_rect, card_name, icon_px=48):
    """某侧卡牌属于迷你/职业系列时，在卡名识别区下方绘制运行时三层叠加图标 + 系列名 + 上线日。
    仅当 versions.json 的 mini_icon_scheme.enabled 为真时生效；非迷你卡不绘制；异常静默，绝不影响识别。"""
    try:
        if not (mini_scheme and mini_scheme.get('enabled')):
            return
        info = card_mini.get(card_name)
        if not info:
            return
        x1, y1, x2, y2 = name_rect
        ph = _mini_icon_photo(info.get('main_set'), icon_px, info.get('top_layer'),
                              info.get('top_layer_params'))
        ix = x1 if side == 'left' else max(x1, x2 - icon_px)
        iy = y2 + 8
        if iy + icon_px > screen_h - 4:      # 贴屏幕底时上移，避免被裁
            iy = max(0, screen_h - 4 - icon_px)
        img_id = overlay_canvas.create_image(ix, iy, anchor='nw', image=ph)
        result_items.append(img_id)
        txt = _mini_badge_text(info)
        tx = (ix + icon_px + 8) if side == 'left' else (ix - 8)
        anc = 'w' if side == 'left' else 'e'
        t_id = overlay_canvas.create_text(tx, iy + icon_px // 2, anchor=anc, text=txt,
                                          fill='#ffd700', font=('微软雅黑', 12, 'bold'))
        result_items.append(t_id)
    except Exception:
        pass

def _draw_same_version_manual(lc, rc, sn,
                              l_cost, l_atk, l_hp,
                              r_cost, r_atk, r_hp,
                              l_text, r_text,
                              top_txt=None, cand_note=None):
    """关闭三维OCR时的显示：三维框内显示图鉴数值大字，下方显示卡牌描述。
    top_txt: 覆盖顶部提示文字；cand_note: (左说明, 右说明)，用于多版本卡列出候选版本。"""
    _clear_result()
    (lname,rname),(lcost,latk,lhp),(rcost,ratk,rhp),(rw,rh),(lcx,rcx,cy) = get_two_regions()

    # 三维框内显示图鉴数值大字（无值显示"—"）
    def _fmt(v):
        return '—' if v is None else str(v)
    stat_font_big = ('微软雅黑', 22, 'bold')
    stat_defs = [
        # (矩形, 数值, 颜色)
        (lcost, _fmt(l_cost), '#4A90E2'),
        (latk,  _fmt(l_atk),  '#F5A623'),
        (lhp,   _fmt(l_hp),   '#E74C3C'),
        (rcost, _fmt(r_cost), '#4A90E2'),
        (ratk,  _fmt(r_atk),  '#F5A623'),
        (rhp,   _fmt(r_hp),   '#E74C3C'),
    ]
    for rect, val, col in stat_defs:
        x1,y1,x2,y2 = rect
        cx_t,cy_t = (x1+x2)//2, (y1+y2)//2
        # 半透明深色底框（保证数字清晰）
        bg = overlay_canvas.create_rectangle(x1+6,y1+6,x2-6,y2-6,
                                             fill='#101010', outline=col, width=2,
                                             stipple='gray25')
        result_items.append(bg)
        t = overlay_canvas.create_text(cx_t, cy_t, text=val, fill=col, font=stat_font_big)
        result_items.append(t)

    # 描述框：攻击框左缘 → 生命框右缘，位于攻击/生命框正下方
    desc_gap = 8        # 与三维框下边缘间距
    desc_padding = 8    # 文字内边距
    desc_font = ('微软雅黑', 12)
    import tkinter.font as tkfont
    fnt = tkfont.Font(family='微软雅黑', size=12)
    line_h = fnt.metrics('linespace') + 4

    def _draw_desc(cx_, atk_rect, hp_rect, text, side_bg):
        ax1,ay1,ax2,ay2 = atk_rect
        hx1,hy1,hx2,hy2 = hp_rect
        # 描述框边界
        dx1 = ax1; dx2 = hx2
        dy1 = max(ay2, hy2) + desc_gap
        max_w = dx2 - dx1 - desc_padding*2
        lines = _wrap_text_to_width(text, max_w, fnt)
        # 描述框高度自适应
        dh = line_h * len(lines) + desc_padding*2 + 4
        dy2 = dy1 + dh
        # 半透明深色背景
        bg = overlay_canvas.create_rectangle(dx1, dy1, dx2, dy2,
                                             fill='#0A0A0A', outline='#888888', width=1,
                                             stipple='gray25')
        result_items.append(bg)
        # 逐行绘制文字（浅白色）
        ty = dy1 + desc_padding
        for ln in lines:
            t = overlay_canvas.create_text(dx1+desc_padding, ty, text=ln,
                                           fill='#E8E8E8', font=desc_font, anchor='nw')
            result_items.append(t)
            ty += line_h

    _draw_desc(lcx, latk, lhp, l_text, '#101010')
    _draw_desc(rcx, ratk, rhp, r_text, '#101010')

    # 顶部提示大字
    top_txt = top_txt or '⚠ 同版本！三维OCR已关闭，对照图鉴数值和描述文字人工核对'
    tt = overlay_canvas.create_text(screen_cx, 60, text=top_txt,
                                    fill='#FFB347', font=('微软雅黑',22,'bold'))
    result_items.append(tt)
    # 左右卡名小标签（卡名框内顶部，避免遮挡）
    for name_rect, name, col in [(lname, lc, '#4A90E2'),(rname, rc, '#F5A623')]:
        x1,y1,x2,y2 = name_rect
        t = overlay_canvas.create_text((x1+x2)//2, y1+12, text=name,
                                       fill=col, font=('微软雅黑',13,'bold'))
        result_items.append(t)
    # 多版本卡：在卡名上方列出该卡的全部候选版本，供人工核对水印
    if cand_note:
        for name_rect, note, col in [(lname, cand_note[0], '#4A90E2'),
                                     (rname, cand_note[1], '#F5A623')]:
            x1,y1,x2,y2 = name_rect
            t = overlay_canvas.create_text((x1+x2)//2, y1-16, text=note,
                                           fill=col, font=('微软雅黑',11,'bold'))
            result_items.append(t)
    # 迷你/职业系列图标（第4步）：卡名区下方叠三层图标 + 系列名 + 官方上线日
    _draw_mini_badge('left', lname, lc)
    _draw_mini_badge('right', rname, rc)

# ==================== 多版本确认面板（第3步）====================
ICON_SLOT = 72        # 候选行图标槽位尺寸(px)
MV_ROW_W = 268        # 候选行宽
MV_ROW_H = 88         # 候选行高
MV_ROW_GAP = 8        # 候选行间距
MV_BG = (18, 19, 24)  # 面板深色底（沿用此前水印图集的近黑配色）
MV_TITLE_BG = '#141A26'       # 第3条：候选面板标题深色底（略偏蓝，与候选行近黑底区分）
MV_TITLE_OUTLINE = '#3E6DB5'  # 第3条：候选面板标题描边（冷蓝，区别于候选行灰边）
COUNTER_CY_RATIO = 0.88       # 第4条：计数器垂直位置占屏高比例（窗口中心落在该比例处）

def _mv_row_photo(icon_file, selected=False):
    """把 深色圆角底 + 版本图标 预合成为一张候选行位图（版本名/日期另由 Tk 文字叠加）。
    预合成可避免 Tk 对透明通道的合成差异，圆角外透明、圆角内不透明。"""
    key = (icon_file, MV_ROW_W, MV_ROW_H, selected)
    if key in mv_row_cache:
        return mv_row_cache[key]
    im = Image.new('RGBA', (MV_ROW_W, MV_ROW_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    outline = (0, 210, 120) if selected else (86, 88, 100)
    try:
        d.rounded_rectangle([1, 1, MV_ROW_W - 2, MV_ROW_H - 2], radius=14,
                            fill=MV_BG + (255,), outline=outline + (255,),
                            width=4 if selected else 2)
    except AttributeError:
        d.rectangle([1, 1, MV_ROW_W - 2, MV_ROW_H - 2],
                    fill=MV_BG + (255,), outline=outline + (255,),
                    width=4 if selected else 2)
    if icon_file:
        p = os.path.join(SCRIPT_DIR, 'icons_by_set', icon_file)
        if os.path.exists(p):
            try:
                ic = Image.open(p).convert('RGBA')
                iw, ih = ic.size
                if iw > 0 and ih > 0:
                    scale = min(ICON_SLOT / iw, (MV_ROW_H - 16) / ih)
                    nw = max(1, int(round(iw * scale)))
                    nh = max(1, int(round(ih * scale)))
                    ic = ic.resize((nw, nh), Image.LANCZOS)
                    im.alpha_composite(ic, (12 + (ICON_SLOT - nw) // 2, (MV_ROW_H - nh) // 2))
            except Exception:
                pass
    ph = ImageTk.PhotoImage(im)
    mv_row_cache[key] = ph
    return ph

def _mv_paint_candidates():
    """绘制左右两侧候选版本面板：左卡候选贴左卡名区左侧、右卡候选贴右卡名区右侧，
    双侧各管各的可同时显示；每项含 版本图标 + 版本名 + 发布日期，可点选、可重选。"""
    global mv_hits
    mv_hits = []
    if not mv_state:
        return
    (lname, rname), (_, _, _), (_, _, _), (_, _), _ = get_two_regions()
    for side, name_rect in (('left', lname), ('right', rname)):
        st = mv_state[side]
        cands = st['cands']
        x1n, y1n, x2n, y2n = name_rect
        if len(cands) <= 1:
            # 该侧只有一个版本，无需确认：在卡名区上方标注版本
            if cands:
                c = cands[0]
                t = overlay_canvas.create_text((x1n + x2n) // 2, y1n - 16,
                                               text=f'{c["set_name"]}（{c["date"]}）',
                                               fill='#7FC8FF', font=('微软雅黑', 11, 'bold'))
                result_items.append(t)
            continue
        n = len(cands)
        panel_h = n * MV_ROW_H + (n - 1) * MV_ROW_GAP
        if side == 'left':
            px2 = x1n - 16
            px1 = px2 - MV_ROW_W
        else:
            px1 = x2n + 16
            px2 = px1 + MV_ROW_W
        if px1 < 4:
            px1 = 4; px2 = px1 + MV_ROW_W
        if px2 > screen_w - 4:
            px2 = screen_w - 4; px1 = px2 - MV_ROW_W
        py1 = y1n
        if py1 + panel_h > screen_h - 4:
            py1 = max(4, screen_h - 4 - panel_h)
        side_cn = '左侧' if side == 'left' else '右侧'
        _ttl_txt = f'{side_cn}「{st["name"]}」是哪个版本？点此选择'
        # 第3条优化：标题加深色圆角底 + 冷色描边（与候选行近黑底/灰边区分），提升在牌面背景上的可读性
        try:
            import tkinter.font as _tkfont
            _tf = _tkfont.Font(family='微软雅黑', size=12, weight='bold')
            _tw = _tf.measure(_ttl_txt) + 22
            _th = _tf.metrics('linespace') + 12
            _tcx = px1 + MV_ROW_W // 2
            _tcy = py1 - 14
            _bgp = overlay_canvas.create_rectangle(_tcx - _tw // 2, _tcy - _th // 2,
                                                   _tcx + _tw // 2, _tcy + _th // 2,
                                                   fill=MV_TITLE_BG, outline=MV_TITLE_OUTLINE,
                                                   width=2)
            result_items.append(_bgp)
            ttl = overlay_canvas.create_text(_tcx, _tcy, text=_ttl_txt,
                                             fill='#FFB347', font=('微软雅黑', 12, 'bold'))
        except Exception:
            ttl = overlay_canvas.create_text(px1 + MV_ROW_W // 2, py1 - 14,
                                             text=_ttl_txt,
                                             fill='#FFB347', font=('微软雅黑', 12, 'bold'))
        result_items.append(ttl)
        for i, c in enumerate(cands):
            ry1 = py1 + i * (MV_ROW_H + MV_ROW_GAP)
            ry2 = ry1 + MV_ROW_H
            sel = (st['sel'] is not None and st['sel'] == c['ord'])
            ph = _mv_row_photo(c.get('icon'), selected=sel)
            img = overlay_canvas.create_image(px1, ry1, image=ph, anchor='nw')
            result_items.append(img)
            tx = px1 + 12 + ICON_SLOT + 12
            t1 = overlay_canvas.create_text(tx, ry1 + 22, text=c['set_name'], anchor='w',
                                            fill='#FFFFFF', font=('微软雅黑', 14, 'bold'))
            t2 = overlay_canvas.create_text(tx, ry1 + 52, text=c['date'], anchor='w',
                                            fill='#9FD0FF', font=('微软雅黑', 12))
            result_items.append(t1); result_items.append(t2)
            if sel:
                t3 = overlay_canvas.create_text(px2 - 14, ry1 + MV_ROW_H // 2, text='✓',
                                                anchor='e', fill='#00E080',
                                                font=('微软雅黑', 20, 'bold'))
                result_items.append(t3)
            mv_hits.append((side, i, (px1, ry1, px2, ry2), c))
    _mv_try_finalize()

def _mv_paint_all():
    """重绘：底层图鉴数值/描述 + 两侧候选面板（点选后调用，刷新高亮与最终结论）。"""
    if not mv_state:
        return
    b = mv_state['base']
    _draw_same_version_manual(b['lc'], b['rc'], '多版本',
                              b['l_cost'], b['l_atk'], b['l_hp'],
                              b['r_cost'], b['r_atk'], b['r_hp'],
                              b['l_text'], b['r_text'],
                              top_txt='⚠ 多版本卡！请点选左右卡各自所属的版本（对照卡面水印）',
                              cand_note=None)
    _mv_paint_candidates()

def _mv_select(side, cand):
    """用户点选某侧候选版本：更新选择、刷新面板；两侧均确定后自动给出最终方向。"""
    if not mv_state:
        return
    mv_state[side]['sel'] = cand['ord']
    side_cn = '左' if side == 'left' else '右'
    _log(f'[多版本确认] 点选{side_cn}侧版本：{cand["set_name"]}（{cand["date"]}）')
    print(f"[*] 多版本确认：{side_cn}侧 = {cand['set_name']}（{cand['date']}）")
    _mv_paint_all()

def _mv_try_finalize():
    """两侧版本都确定后，按所选版本的发布日期给出"点左/点右"的最终结论。"""
    global last_advice, last_advice_detail
    if not mv_state:
        return
    L, R = mv_state['left'], mv_state['right']
    if L['sel'] is None or R['sel'] is None:
        return
    lo, ro = L['sel'], R['sel']
    lname, rname = mv_state['base']['lc'], mv_state['base']['rc']
    lset = next((c['set_name'] for c in L['cands'] if c['ord'] == lo), '?')
    rset = next((c['set_name'] for c in R['cands'] if c['ord'] == ro), '?')
    ldate, rdate = _fmt_ord(lo), _fmt_ord(ro)
    if lo < ro:
        pick, side_cn = 'left', '左边'
    elif ro < lo:
        pick, side_cn = 'right', '右边'
    else:
        pick, side_cn = 'manual', '任意'
    (lrect, rrect), (_, _, _), (_, _, _), (_, _), _ = get_two_regions()
    if pick == 'manual':
        top_txt = f'⚠ 两侧版本同期（{ldate}），无法判定，请人工核对'
        tcol = '#FFD700'
        last_advice = 'manual'
        last_advice_detail = f'多版本确认后同期：左{lset}({ldate}) 右{rset}({rdate})'
        print("[!] 多版本确认后两侧同期，需人工核对")
    else:
        top_txt = f'◆ 点{side_cn} ◆ 「{lname if pick == "left" else rname}」版本更早'
        tcol = '#00FF88'
        last_advice = pick
        last_advice_detail = f'多版本确认：左{lset}({ldate}) 右{rset}({rdate}) → 选{pick}'
        print(f"[=] 多版本确认结果：{pick}侧更老（左{lset} {ldate} vs 右{rset} {rdate}）")
        _log(f'[多版本确认] 左={lset}({ldate}) 右={rset}({rdate}) → 建议选{pick}侧')
    if pick in ('left', 'right'):
        # 第2条优化：选定版本后改用与单版本一致的结果面板
        # （绿色大面板 + ▼点这张▼ + 卡名 + 理由 + 顶部大字 + 箭头），并保留候选面板以便随时重选。
        picked_name = lname if pick == 'left' else rname
        _paint_result_panel((lname, lset), (rname, rset), pick, '老版本',
                            stat_details=f'多版本已确认：左{lset} / 右{rset}',
                            top_override=f'◆ 点{side_cn} ◆ 「{picked_name}」版本更早',
                            show_fake=False)
    else:
        # 两侧版本同期：无法判定，仅顶部提示人工核对
        tt = overlay_canvas.create_text(screen_cx, 108, text=top_txt, fill=tcol,
                                        font=('微软雅黑', 22, 'bold'))
        result_items.append(tt)

def _draw_multi_version_manual(lc, rc, lv_txt, rv_txt,
                               l_cost, l_atk, l_hp, r_cost, r_atk, r_hp,
                               l_text, r_text):
    """多版本卡方向不唯一：显示图鉴数值 + 描述，并在卡名区外侧弹出左右候选版本面板
    （图标 + 版本名 + 发布日期），供用户点选卡面水印对应的版本，两侧选完自动给出方向。"""
    global mv_state
    lc_c = [c for c in card_version_choices.get(lc, []) if c['ord'] != -1]
    rc_c = [c for c in card_version_choices.get(rc, []) if c['ord'] != -1]
    mv_state = {
        'base': {'lc': lc, 'rc': rc,
                 'l_cost': l_cost, 'l_atk': l_atk, 'l_hp': l_hp,
                 'r_cost': r_cost, 'r_atk': r_atk, 'r_hp': r_hp,
                 'l_text': l_text, 'r_text': r_text},
        'left':  {'name': lc, 'cands': lc_c,
                  'sel': (lc_c[0]['ord'] if len(lc_c) == 1 else None)},
        'right': {'name': rc, 'cands': rc_c,
                  'sel': (rc_c[0]['ord'] if len(rc_c) == 1 else None)},
    }
    _mv_paint_all()

def _ocr_name_region(pil_img, engine=None):
    """识别卡名区域：多预处理策略 + 按文本框坐标排序拼接。
    返回 (候选文本列表, 最佳平均置信度, 明细列表)；候选按长度从大到小排序，供上层依次尝试匹配。
    修复点：
      1) 原来只取最高置信单条，导致「瓦里安，暴风城国王」等被切成两段时只拿到残片；
      2) 拼接时必须按文本框坐标排序，否则会拼出「纯洁圣光米达，」这类乱序结果；
      3) 多套预处理互为补充，降低个别卡名在单一预处理下首遍识别失败的概率。
    engine：可选，指定专用识别引擎（A方案的 medium 模型）；不传则用全局主引擎。"""
    import cv2
    gray = np.array(pil_img.convert('L'))
    variants = []
    variants.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))  # 原始灰度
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
            seen.add(c); uniq.append(c)
    uniq.sort(key=lambda s: -len(s))
    return uniq, best_conf, detail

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

def _ocr_one_variant(pil_img, engine=None, scale=1.0, use_cv_gray=False):
    """对卡名区跑"单一预处理变体"并返回拼接后的卡名字符串（无文本返回 ''）。
    use_cv_gray=True 时用 OpenCV 的 RGB2GRAY 而非 PIL 的 convert('L')：
    两者亮度公式相同、像素仅差 1 个灰度级，但卡名压在检测临界线时这 1 级就能决定整行是否被检出，
    因此失败兜底固定使用 OpenCV 灰度。scale>1 时按该倍数放大后再识别。"""
    import cv2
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
    """在 exe 同级 models/ 目录、脚本根目录查找指定模型文件，找不到返回 None。"""
    for p in (os.path.join(SCRIPT_DIR, 'models', filename),
              os.path.join(SCRIPT_DIR, filename)):
        if os.path.exists(p):
            return p
    return None

def _get_rec_medium_engine():
    """A方案三级兜底：按需加载 rec_medium 识别模型（仅在 small 失败且二级兜底仍失败时使用）。
    只替换识别模型，检测仍用与主引擎相同的输入尺度（det_limit_side_len），
    因此对"笔画密集生僻字认错"有效（如"旗标骷髅"被 small 读成"旗标骨古骨楼"）。
    模型文件放在 exe 同级 models/ 目录（或根目录）；缺失或加载失败均返回 None，
    自动退化为仅 small，不抛异常、不阻塞主流程。用模型路径加载，不依赖运行时联网下载，便于离线打包。"""
    global ocr_engine_rec_medium, _rec_medium_engine_tried
    if ocr_engine_rec_medium is not None:
        return ocr_engine_rec_medium
    if _rec_medium_engine_tried:
        return None
    _rec_medium_engine_tried = True
    if ocr_backend != 'rapidocr':
        return None   # 仅 RapidOCR 后端支持指定 Rec 模型
    rpath = _find_model_file(REC_MEDIUM_FILENAME)
    if not rpath:
        print(f"[!] A方案：缺少 rec_medium 模型（{REC_MEDIUM_FILENAME}），三级兜底不可用（二级 cv 灰度放大仍生效）")
        _log(f'[A方案] 缺少模型 {REC_MEDIUM_FILENAME}（应放在 {os.path.join(SCRIPT_DIR, "models")}），三级兜底不可用')
        return None
    try:
        from rapidocr import RapidOCR
        t0 = time.time()
        # 检测沿用与主引擎相同的输入尺度，识别换成 medium
        eng = RapidOCR(params={'Det.limit_side_len': det_limit_side_len, 'Rec.model_path': rpath})
        warm = np.full((60, 240, 3), 255, dtype=np.uint8)[:, :, ::-1]  # 预热，消除首帧冷启动
        eng(warm)
        ocr_engine_rec_medium = eng
        print(f"[+] A方案：rec_medium 引擎已加载（{time.time()-t0:.1f}s）")
        _log(f'[A方案] rec_medium 引擎已加载：{os.path.basename(rpath)}（耗时{time.time()-t0:.1f}s）')
        return ocr_engine_rec_medium
    except Exception as e:
        print(f"[!] A方案：rec_medium 引擎加载失败：{e}")
        _log(f'[A方案] rec_medium 引擎加载失败：{e}')
        return None

# ==================== 识别流程（后台线程） ====================
def _do_recognize():
    global ocr_busy
    try:
        t0 = time.time()
        (lname,rname),(_,_,_),(_,_,_),(_,_),_ = get_two_regions()

        def _grab_and_ocr():
            """隐藏预览框（避免遮挡卡名）后截图并识别左右卡名区。
            返回识别结果 + 两张截图（供 A方案 medium 升级识别复用，避免重复截图）。"""
            _hide_preview()
            time.sleep(HIDE_WINDOW_DELAY_MS/1000.0)
            limg = pyautogui.screenshot(region=(lname[0],lname[1],lname[2]-lname[0],lname[3]-lname[1]))
            rimg = pyautogui.screenshot(region=(rname[0],rname[1],rname[2]-rname[0],rname[3]-rname[1]))
            _show_preview()
            lc_, ls_, ld_ = _ocr_name_region(limg)
            rc_, rs_, rd_ = _ocr_name_region(rimg)
            return lc_, ls_, rc_, rs_, ld_, rd_, limg, rimg

        t1 = time.time()
        lcands, lscore, rcands, rscore, l_all, r_all, limg, rimg = _grab_and_ocr()
        ltext_raw, lc = _pick_name(lcands)
        rtext_raw, rc = _pick_name(rcands)
        # 首遍未匹配上：短暂等待后重试一次（应对卡面动画未结束、首帧画面未稳定）
        if not lc or not rc:
            time.sleep(0.15)
            lcands2, lscore2, rcands2, rscore2, l_all2, r_all2, limg, rimg = _grab_and_ocr()
            lcands = lcands2 + lcands
            rcands = rcands2 + rcands
            l_all = l_all2 + l_all
            r_all = r_all2 + r_all
            lscore = max(lscore, lscore2)
            rscore = max(rscore, rscore2)
            ltext_raw, lc = _pick_name(lcands)
            rtext_raw, rc = _pick_name(rcands)
        # ===== A方案分级兜底（仅对仍失败的那一侧，命中即止；正常题不触发、不增加耗时）=====
        # 背景：首遍 small 三套预处理(1x/2x/2x增强) 已能解决绝大多数卡。剩下两类失败：
        #   (1) 整行漏检——历史上一类典型失败：OCR 原文为空，卡名压在检测临界线（PIL 灰度与
        #       OpenCV 灰度仅差 1 个灰度级就可能整行检不出），如「盘牙蟠蟒」。该类现已由检测输入
        #       尺度参数根治（见文件顶部），二级兜底再补一层保险。
        #   (2) 认错字——检测到了但识别错误，如「旗标骷髅」被读成「旗标骨古骨楼」，需要更强的识别模型。
        # ===== A方案分级兜底（仅对仍失败的那一侧，命中即止；正常题不触发、不增加耗时）=====
        # 背景：卡名压检测临界线的"整行漏检"已由检测输入尺度参数（Det.limit_side_len=128）根治
        # （见文件顶部 DET_LIMIT_SIDE_LEN_DEFAULT 说明）。这里只兜两种残留：
        #   (1) 个别仍压在临界线的样本——二级用 OpenCV 灰度放大 3 倍再走 small；
        #   (2) 认错字——检测到了但识别错误（如「旗标骷髅」被读成「旗标骨古骨楼」），
        #       换更强识别模型才有效，故三级加载 rec_medium 逐档重跑。
        def _rescue_side(side, img, cands, score):
            """对单侧做二/三级兜底，返回 (新候选列表, 新分数, 命中卡名或None, 命中级别描述)。"""
            # 二级：cv 灰度 3 倍 + small
            j = _ocr_one_variant(img, engine=ocr_engine, scale=RESCUE_CV_SCALE, use_cv_gray=True)
            if j:
                cands = [j] + cands
                m = fuzzy_match(j)
                if m:
                    return cands, score, m, f'cv灰度{RESCUE_CV_SCALE}倍'
            # 三级：rec_medium 识别引擎逐档（命中即止）
            meng = _get_rec_medium_engine()
            if meng is None:
                return cands, score, None, None
            for sc in MEDIUM_RESCUE_SCALES:
                j = _ocr_one_variant(img, engine=meng, scale=sc, use_cv_gray=True)
                if not j:
                    continue
                cands = [j] + cands
                m = fuzzy_match(j)
                if m:
                    return cands, score, m, f'rec-medium {sc}倍'
            return cands, score, None, None

        if not lc or not rc:
            need_rescue = (not lc) or (not rc)
            if need_rescue:
                _log('[A方案] small 未命中，启动分级兜底（cv灰度放大 → rec_medium）')
                msg_queue.put(('status', '加强识别中...'))
            if not lc:
                lcands, lscore, lhit, lstage = _rescue_side('left', limg, lcands, lscore)
                if lhit:
                    lc = lhit
                    ltext_raw = lcands[0] if lcands else ltext_raw
                    _log(f'[A方案] 左侧经【{lstage}】命中「{lc}」')
            if not rc:
                rcands, rscore, rhit, rstage = _rescue_side('right', rimg, rcands, rscore)
                if rhit:
                    rc = rhit
                    rtext_raw = rcands[0] if rcands else rtext_raw
                    _log(f'[A方案] 右侧经【{rstage}】命中「{rc}」')
        name_ocr_ms = int((time.time() - t1) * 1000)
        print(f"[识别] 左={ltext_raw}→{lc} 右={rtext_raw}→{rc}")
        if not lc or not rc:
            msg_queue.put(('f5_done', None, '未识别到卡名', ltext_raw, lc, rtext_raw, rc, name_ocr_ms))
            return
        li = card_db[lc]; ri = card_db[rc]
        lo,lsn,l_cost,l_atk,l_hp = li
        ro,rsn,r_cost,r_atk,r_hp = ri
        print(f"[版本] 左={lc}({lsn},{_fmt_ord(lo)}) 右={rc}({rsn},{_fmt_ord(ro)})")
        # 读取描述文本和牌型（供关闭三维OCR时使用）
        l_text = card_text.get(lc, '')
        r_text = card_text.get(rc, '')
        l_type = card_type.get(lc, '')
        r_type = card_type.get(rc, '')
        # ===== 多版本卡安全判定 =====
        # 一张卡在 cards.json 中可能同时存在原版与重印版（核心系列/时光之穴/传承等），
        # 卡面水印不同，但 OCR 读不出水印，无法知道游戏当前显示的是哪一版。
        # 因此取该卡"全部版本的年代区间"：
        #   左右区间完全不重叠 → 无论显示哪一版方向都相同，仍可自动判定；
        #   区间有重叠         → 方向可能翻转，交人工核对卡面水印。
        lv_all = card_versions.get(lc, [])
        rv_all = card_versions.get(rc, [])
        lv_ords = sorted(set(v[0] for v in lv_all if v[0] != -1))
        rv_ords = sorted(set(v[0] for v in rv_all if v[0] != -1))
        is_multi = (len(lv_ords) > 1) or (len(rv_ords) > 1)
        multi_pick = None
        multi_ambig = False
        if is_multi:
            if not lv_ords or not rv_ords:
                multi_ambig = True
            elif lv_ords[-1] < rv_ords[0]:
                multi_pick = 'left'
            elif rv_ords[-1] < lv_ords[0]:
                multi_pick = 'right'
            else:
                multi_ambig = True
        if multi_ambig:
            lv_txt = '、'.join(f'{v[1]}({_fmt_ord(v[0])})' for v in sorted(lv_all, key=lambda x: (x[0], str(x[1]))))
            rv_txt = '、'.join(f'{v[1]}({_fmt_ord(v[0])})' for v in sorted(rv_all, key=lambda x: (x[0], str(x[1]))))
            _log(f'[版本判定] 多版本卡方向不唯一：左「{lc}」候选=[{lv_txt}]，右「{rc}」候选=[{rv_txt}] → 人工核对水印')
            print(f"[!] 多版本卡方向不唯一：左「{lc}」{lv_txt} | 右「{rc}」{rv_txt}")
            msg_queue.put(('f5_done', ('multi_version_manual', lc, rc, lv_txt, rv_txt,
                                       l_cost,l_atk,l_hp, r_cost,r_atk,r_hp,
                                       l_text, r_text,
                                       ltext_raw,lscore,rtext_raw,rscore,name_ocr_ms,
                                       l_type, r_type), None))
            return
        if multi_pick:
            reason = '多版本卡但方向唯一'
            _log(f'[版本判定] 多版本卡，左候选={[_fmt_ord(x) for x in lv_ords]} 右候选={[_fmt_ord(x) for x in rv_ords]}，区间不重叠 → 建议选{multi_pick}侧')
            print(f"[=] 判定(多版本)：{multi_pick}侧更老，方向唯一")
            msg_queue.put(('f5_done', (lc,rc,lo,ro,lsn,rsn,multi_pick,reason,None,None,None,None,None,
                                       ltext_raw,lscore,rtext_raw,rscore,name_ocr_ms,0,
                                       None,None,None,None,None,None,
                                       l_cost,l_atk,l_hp,r_cost,r_atk,r_hp,
                                       l_type,r_type,l_text,r_text), None))
            return
        # ===== 多版本卡安全判定结束 =====
        # 同版本
        if lo == ro and lo != -1:
            if cur_stat_ocr:
                # 模式A：开启三维OCR → 自动比对数值找假卡
                msg_queue.put(('status','正在OCR三维数值...'))
                (lname2,rname),(lcst,latk_,lhp_),(rcst,ratk_,rhp_),(_,_),(_) = get_two_regions()
                ts2 = time.time()
                lc_v = _ocr_stat(lcst); la_v = _ocr_stat(latk_); lh_v = _ocr_stat(lhp_)
                rc_v = _ocr_stat(rcst); ra_v = _ocr_stat(ratk_); rh_v = _ocr_stat(rhp_)
                stat_ocr_ms = int((time.time()-ts2)*1000)
                print(f"[三维OCR] 左:费={lc_v} 攻={la_v} 血={lh_v} | 右:费={rc_v} 攻={ra_v} 血={rh_v}")
                l_stats_ok = r_stats_ok = None
                l_stat_err = r_stat_err = []
                stat_details = None
                def _chk(val, expect, side, name):
                    nonlocal l_stat_err, r_stat_err
                    if val is None or expect is None: return None
                    ok = (val == expect)
                    if not ok:
                        (l_stat_err if side=='left' else r_stat_err).append(f"{name}{val}(应{expect})")
                    return ok
                lco = _chk(lc_v,l_cost,'left','费用'); lao = _chk(la_v,l_atk,'left','攻击'); lho = _chk(lh_v,l_hp,'left','生命')
                rco = _chk(rc_v,r_cost,'right','费用'); rao = _chk(ra_v,r_atk,'right','攻击'); rho = _chk(rh_v,r_hp,'right','生命')
                results_l = [x for x in [lco,lao,lho] if x is not None]
                results_r = [x for x in [rco,rao,rho] if x is not None]
                l_stats_ok = all(results_l) if results_l else None
                r_stats_ok = all(results_r) if results_r else None
                pick = None
                if l_stats_ok == False and r_stats_ok == True: pick='right'
                elif r_stats_ok == False and l_stats_ok == True: pick='left'
                if l_stat_err or r_stat_err:
                    stat_details = ''
                    if l_stat_err: stat_details += '左边数值错:'+','.join(l_stat_err)+'  '
                    if r_stat_err: stat_details += '右边数值错:'+','.join(r_stat_err)
                if not pick:
                    msg_queue.put(('f5_done', ('same_version',lc,rc,lsn,l_stats_ok,r_stats_ok,
                                              l_stat_err,r_stat_err,stat_details,
                                              ltext_raw,lscore,rtext_raw,rscore,
                                              name_ocr_ms,stat_ocr_ms,
                                              lc_v,la_v,lh_v,rc_v,ra_v,rh_v,
                                              l_cost,l_atk,l_hp,r_cost,r_atk,r_hp,
                                              l_type,r_type,l_text,r_text), None))
                    return
                msg_queue.put(('f5_done', (lc,rc,lo,ro,lsn,rsn,pick,'老版本',
                                           l_stats_ok,r_stats_ok,l_stat_err,r_stat_err,stat_details,
                                           ltext_raw,lscore,rtext_raw,rscore,
                                           name_ocr_ms,stat_ocr_ms,
                                           lc_v,la_v,lh_v,rc_v,ra_v,rh_v,
                                           l_cost,l_atk,l_hp,r_cost,r_atk,r_hp,
                                           l_type,r_type,l_text,r_text), None))
                return
            else:
                # 模式B：关闭三维OCR → 不做OCR，返回图鉴标准值+描述文本，由主线程直接显示
                msg_queue.put(('f5_done', ('same_version_manual',
                    lc, rc, lsn,
                    l_cost, l_atk, l_hp,
                    r_cost, r_atk, r_hp,
                    l_text, r_text,
                    ltext_raw,lscore,rtext_raw,rscore,name_ocr_ms,
                    l_type, r_type), None))
                return
        # 不同版本 → 选老版本（ord 更小）。
        # 关键修正：若任一侧系列未收录（ord=-1），不再"反选另一侧"（那会把方向猜反），
        # 而是标记 pick='unknown' 交人工核对。
        if lo == -1 or ro == -1:
            pick = 'unknown'
            reason = '系列未收录'
        elif lo < ro:
            pick = 'left'
            reason = '老版本'
        elif ro < lo:
            pick = 'right'
            reason = '老版本'
        else:
            msg_queue.put(('f5_done', ('same_version',lc,rc,lsn,None,None,None,None,None,
                                       ltext_raw,lscore,rtext_raw,rscore,name_ocr_ms,0,
                                       None,None,None,None,None,None,
                                       l_cost,l_atk,l_hp,r_cost,r_atk,r_hp,
                                       l_type,r_type,l_text,r_text), None))
            return
        msg_queue.put(('f5_done', (lc,rc,lo,ro,lsn,rsn,pick,reason,None,None,None,None,None,
                                   ltext_raw,lscore,rtext_raw,rscore,name_ocr_ms,0,
                                   None,None,None,None,None,None,
                                   l_cost,l_atk,l_hp,r_cost,r_atk,r_hp,
                                   l_type,r_type,l_text,r_text), None))
    except Exception as e:
        import traceback; traceback.print_exc()
        msg_queue.put(('f5_done', None, str(e), '', None, '', None, 0))
    finally:
        ocr_busy = False

def _do_debug_save():
    try:
        (lname,rname),(lcst,latk_,lhp_),(rcst,ratk_,rhp_),(_,_),(_) = get_two_regions()
        _hide_preview()
        time.sleep(HIDE_WINDOW_DELAY_MS/1000.0)
        for nm,r in [('capture_debug_left.png',lname),('capture_debug_right.png',rname),
                     ('debug_left_cost.png',lcst),('debug_left_atk.png',latk_),('debug_left_hp.png',lhp_),
                     ('debug_right_cost.png',rcst),('debug_right_atk.png',ratk_),('debug_right_hp.png',rhp_)]:
            x1,y1,x2,y2 = r
            if x2-x1>5 and y2-y1>5:
                pyautogui.screenshot(region=(x1,y1,x2-x1,y2-y1)).save(os.path.join(SCRIPT_DIR,nm))
        _show_preview()
        msg_queue.put(('f8_done',))
    except Exception as e:
        msg_queue.put(('f8_done', str(e)))

# ==================== 主线程消息处理 ====================
def _refresh_counter_label():
    """更新计数器标签：显示当前张数+三维OCR模式状态"""
    mode_str = 'OCR开' if cur_stat_ocr else 'OCR关'
    counter_label.config(text=f'[{mode_str}] 已识别: {cur_count} 张  (点击归零)')

def _update_counter(delta=0, reset=False):
    global cur_count
    if reset: cur_count = 0
    else: cur_count += delta
    _refresh_counter_label()
    _save_config()

def _on_counter_click(e):
    # 点击计数器归零走与F6相同路径（包含日志归档）
    msg_queue.put(('counter_reset',))
    orig_bg = counter_label.cget('bg')
    counter_label.config(bg='#2980B9')
    counter_root.after(500, lambda: counter_label.config(bg=orig_bg))

def process_queue():
    global ocr_busy, drag_active, drag_target, drag_start_mx, drag_start_my
    global drag_orig_rect, drag_offsets, last_move_time
    global cur_w, cur_h, cur_cy, cur_gap, cur_stat_ocr
    global cur_left_dx, cur_right_dx
    global l_cost_dxw,l_cost_dyh,l_atk_dxw,l_atk_dyh,l_hp_dxw,l_hp_dyh
    global r_cost_dxw,r_cost_dyh,r_atk_dxw,r_atk_dyh,r_hp_dxw,r_hp_dyh
    global result_hide_timer, result_state, drag_mode, drag_handles, last_advice, last_advice_detail, mv_state
    try:
        while not msg_queue.empty():
            msg = msg_queue.get()
            cmd = msg[0]

            # ------- Ctrl键状态切换拖拽模式 -------
            if cmd == 'key_ctrl_press':
                if not drag_mode and not ocr_busy:
                    _enter_drag_mode()
            elif cmd == 'key_ctrl_release':
                if drag_mode:
                    if drag_active:
                        # 结束拖动并退出
                        pass
                    _exit_drag_mode_and_apply()
            elif cmd == 'key_shift_press':
                pass
            elif cmd == 'key_shift_release':
                pass
            elif cmd == 'key_alt_press':
                pass
            elif cmd == 'key_alt_release':
                pass

            # ------- 鼠标事件（仅在拖拽模式下处理） -------
            elif cmd == 'mouse_press':
                _, mx, my = msg
                if drag_mode and not drag_active:
                    # 判断命中哪个把手矩形（点在矩形内）
                    hit = None
                    for h,side,key,x1,y1,x2,y2 in drag_handles:
                        c = overlay_canvas.coords(h)
                        hx1,hy1,hx2,hy2 = c[0],c[1],c[2],c[3]
                        if hx1 <= mx <= hx2 and hy1 <= my <= hy2:
                            hit = (h,side,key,hx1,hy1,hx2,hy2)
                            break
                    if hit:
                        h,side,key,hx1,hy1,hx2,hy2 = hit
                        drag_active = True
                        drag_target = (h,side,key)
                        drag_start_mx, drag_start_my = mx, my
                        drag_orig_rect = (hx1,hy1,hx2,hy2)
                        # 记录所有把手当前位置快照
                        drag_offsets = []
                        for hh,_,_,ox1,oy1,ox2,oy2 in [(hh,s,k,*overlay_canvas.coords(hh)) for hh,s,k,_,_,_,_ in drag_handles]:
                            drag_offsets.append((hh,ox1,oy1,ox2,oy2))
                elif (not drag_mode) and result_items:
                    # 多版本确认面板优先：点中某侧的候选版本行，即选中该版本（可重选）
                    if mv_state and mv_hits:
                        hit = None
                        for _side, _idx, _rect, _cand in mv_hits:
                            _x1,_y1,_x2,_y2 = _rect
                            if _x1 <= mx <= _x2 and _y1 <= my <= _y2:
                                hit = (_side, _cand); break
                        if hit:
                            _mv_select(hit[0], hit[1])
                            continue
                    # 提示显示中：用户在卡名识别区一定范围内点击 → 视为已做出选择，提示消失
                    hit_side = _click_in_name_range(mx, my)
                    if hit_side:
                        # 计算到两侧距离，用于日志
                        try:
                            (lname,rname),(_,_,_),(_,_,_),(_,_),_ = get_two_regions()
                            dl = _dist_point_rect(mx,my,lname)
                            dr = _dist_point_rect(mx,my,rname)
                        except Exception:
                            dl = dr = -1
                        _log(f'[用户选择] 点击({mx},{my})，距左卡中心={dl:.0f}px，距右卡中心={dr:.0f}px → 选择{hit_side}侧')
                        advice = last_advice or '未知'
                        detail = last_advice_detail or ''
                        if advice in ('left','right'):
                            match = '✅ 一致' if advice == hit_side else '❌ 不一致'
                            _log(f'[对比] 提示建议=选{advice}侧（{detail}），用户实际选择={hit_side}侧 → {match}')
                        else:
                            _log(f'[对比] 提示建议={advice}（{detail}），用户实际选择={hit_side}侧（提示无明确方向）')
                        _clear_result()
                        mv_state = None
                        print(f"[*] 检测到{hit_side}侧卡名区点击，提示已清除")
            elif cmd == 'mouse_release':
                if drag_active:
                    drag_active = False
                    drag_target = None
                    # 注意：不在这里退出拖拽模式，等Ctrl松开才退出并保存
            elif cmd == 'mouse_move':
                _, mx, my = msg
                now = time.time()
                if now - last_move_time < MOVE_THROTTLE_MS/1000.0:
                    continue
                last_move_time = now
                if drag_active and drag_target and drag_orig_rect:
                    h,side,key = drag_target
                    dx = mx - drag_start_mx
                    dy = my - drag_start_my
                    ox1,oy1,ox2,oy2 = drag_orig_rect
                    nw = ox2-ox1; nh = oy2-oy1
                    nx1 = ox1+dx; ny1 = oy1+dy
                    nx2 = nx1+nw; ny2 = ny1+nh
                    _move_drag_handle(h, nx1,ny1,nx2,ny2)
                    # 若拖动的是卡名把手，该侧3个三维把手同步移动
                    if key == 'card':
                        # 找出该侧所有其他把手，按同样delta移动
                        for hh,ss,kk,_,_,_,_ in drag_handles:
                            if ss==side and kk!='card':
                                # 从drag_offsets找起始位置
                                for hoff in drag_offsets:
                                    if hoff[0]==hh:
                                        _,hox1,hoy1,hox2,hoy2 = hoff
                                        _move_drag_handle(hh, hox1+dx, hoy1+dy, hox2+dx, hoy2+dy)
                                        break

            # ------- 滚轮事件 -------
            elif cmd == 'wheel':
                _, delta = msg
                if drag_active: continue  # 拖动时忽略滚轮
                now = time.time()
                if now - last_wheel_time < 0.08: continue
                last_wheel_time = now
                # 修饰键状态由发送方附带
                ctrl, shift, alt = msg[1] if len(msg)>1 else (False,False,False), msg[2], msg[3]
                # 实际上我们已经在发送时打包了修饰键，这里重新解析
                pass  # 直接用下面的wheel_ctrl/shift/alt消息

            elif cmd == 'wheel_ctrl':
                _,d = msg
                cur_w = max(0.05, min(0.5, cur_w + d*STEP_W))
                _param_changed()
            elif cmd == 'wheel_shift':
                _,d = msg
                cur_h = max(0.03, min(0.3, cur_h + d*STEP_H))
                _param_changed()
            elif cmd == 'wheel_alt':
                _,d = msg
                cur_cy = int(cur_cy + d*STEP_V)
                _param_changed()
            elif cmd == 'wheel_ctrlshift':
                _,d = msg
                cur_gap = max(0.05, min(0.8, cur_gap + d*STEP_GAP))
                _param_changed()

            # ------- 键盘调参 -------
            elif cmd == 'kb_wplus': cur_w = min(0.5, cur_w+STEP_W); _param_changed()
            elif cmd == 'kb_wminus': cur_w = max(0.05, cur_w-STEP_W); _param_changed()
            elif cmd == 'kb_hplus': cur_h = min(0.3, cur_h+STEP_H); _param_changed()
            elif cmd == 'kb_hminus': cur_h = max(0.03, cur_h-STEP_H); _param_changed()
            elif cmd == 'kb_vplus': cur_cy += STEP_V; _param_changed()
            elif cmd == 'kb_vminus': cur_cy -= STEP_V; _param_changed()
            elif cmd == 'kb_gapplus': cur_gap = min(0.8, cur_gap+STEP_GAP); _param_changed()
            elif cmd == 'kb_gapminus': cur_gap = max(0.05, cur_gap-STEP_GAP); _param_changed()
            elif cmd == 'kb_reset':
                cur_w=REGION_W_DEFAULT; cur_h=REGION_H_DEFAULT
                cur_cy=REGION_CY_DEFAULT; cur_gap=REGION_GAP_DEFAULT
                cur_left_dx=LEFT_DX_DEFAULT; cur_right_dx=RIGHT_DX_DEFAULT
                l_cost_dxw,l_cost_dyh=STAT_COST_DX_W_DEFAULT,STAT_COST_DY_H_DEFAULT
                l_atk_dxw,l_atk_dyh=STAT_ATK_DX_W_DEFAULT,STAT_ATK_DY_H_DEFAULT
                l_hp_dxw,l_hp_dyh=STAT_HP_DX_W_DEFAULT,STAT_HP_DY_H_DEFAULT
                r_cost_dxw,r_cost_dyh=STAT_COST_DX_W_DEFAULT,STAT_COST_DY_H_DEFAULT
                r_atk_dxw,r_atk_dyh=STAT_ATK_DX_W_DEFAULT,STAT_ATK_DY_H_DEFAULT
                r_hp_dxw,r_hp_dyh=STAT_HP_DX_W_DEFAULT,STAT_HP_DY_H_DEFAULT
                _param_changed()
                print("[*] 参数已重置为默认值")
            elif cmd == 'kb_mirror':
                # 卡名识别框：水平镜像（右侧 dx = -左侧 dx）；垂直位置左右共用 cur_cy，不单独镜像
                cur_right_dx = -cur_left_dx
                # 三维识别区相对卡名中心的偏移：直接同步复制，不取负
                # （费用恒在卡牌左上、攻击左下、生命右下，左右两张卡这个相对布局一致）
                r_cost_dxw,r_cost_dyh = l_cost_dxw, l_cost_dyh
                r_atk_dxw, r_atk_dyh  = l_atk_dxw,  l_atk_dyh
                r_hp_dxw,  r_hp_dyh   = l_hp_dxw,   l_hp_dyh
                _param_changed()
                print("[*] 已将左侧布局镜像到右侧（卡名镜像，三维偏移同步）")
            elif cmd == 'kb_toggle_stat':
                cur_stat_ocr = not cur_stat_ocr
                _save_config()
                mode_str = '开启（自动OCR三维数值判假）' if cur_stat_ocr else '关闭（显示图鉴数值+描述，人工核对）'
                print(f"[*] 三维OCR模式已切换：{mode_str}")
                _refresh_counter_label()
                _log(f'[F7] 三维OCR模式切换为：{mode_str}')

            # ------- 识别（F5 或 鼠标右键，两者等效） -------
            elif cmd == 'f5' or cmd == 'mouse_right':
                if ocr_busy:
                    print("[*] 识别中...")
                    continue
                if drag_mode:
                    print("[*] 请先松开Ctrl退出拖拽模式")
                    continue
                if not engine_loaded:
                    print("[!] OCR 引擎未就绪"); continue
                ocr_busy = True
                _clear_result()
                mv_state = None
                last_advice = None; last_advice_detail = None   # 避免上一题建议残留
                _log('-'*40)
                _log('【识别开始】')
                threading.Thread(target=_do_recognize, daemon=True).start()
            elif cmd == 'f5_done':
                # 兼容变长消息：只按位置取业务字段，避免消息元素个数变化导致解包崩溃
                res = msg[1] if len(msg) > 1 else None
                err = msg[2] if len(msg) > 2 else None
                # OCR辅助字段位置（err时也可用）
                ltr  = msg[3] if len(msg)>3  else ''
                lmc  = msg[4] if len(msg)>4  else None
                rtr  = msg[5] if len(msg)>5  else ''
                rmc  = msg[6] if len(msg)>6  else None
                nom  = msg[7] if len(msg)>7  else 0
                if err:
                    print(f"[!] 识别失败: {err}")
                    fail_reason = err
                    # 区分具体失败原因
                    if not lmc and not rmc:
                        fail_reason = f'左右卡名都未识别到（OCR原文：左="{ltr}" 右="{rtr}"）'
                    elif not lmc:
                        fail_reason = f'左侧未识别到卡名（OCR原文="{ltr}"，右侧识别为{rmc}）'
                    elif not rmc:
                        fail_reason = f'右侧未识别到卡名（OCR原文="{rtr}"，左侧识别为{lmc}）'
                    _log(f'[OCR卡名] 卡名OCR耗时={nom}ms 左原文="{ltr}"→{lmc} 右原文="{rtr}"→{rmc}')
                    _log(f'[识别失败] {fail_reason}')
                    last_advice = 'failed'; last_advice_detail = fail_reason
                elif res:
                    if res[0]=='same_version':
                        (_,lc,rc,sn,lok,rok,ler,rer,sd,
                         l_raw,l_sc,r_raw,r_sc,n_ms,s_ms,
                         lc_v,la_v,lh_v,rc_v,ra_v,rh_v,
                         l_cost_exp,l_atk_exp,l_hp_exp,r_cost_exp,r_atk_exp,r_hp_exp,
                         l_type,r_type,l_text,r_text) = res
                        print(f"[=] 同版本：{lc} / {rc}")
                        _log(f'[OCR卡名] 卡名OCR耗时={n_ms}ms 左=「{lc}」(原="{l_raw}", conf={l_sc:.3f}) 右=「{rc}」(原="{r_raw}", conf={r_sc:.3f})')
                        _log(f'[版本判定] 同版本（{sn}），左牌型={l_type or "未知"} 右牌型={r_type or "未知"}')
                        if sd:
                            # 已检测到假卡（三维数值被改）：完整面板提示
                            pick_side = 'left' if (ler and not rer) else 'right'
                            _log(f'[三维OCR] 三维OCR耗时={s_ms}ms')
                            _log(f'[三维OCR] 左：费={lc_v}(应{l_cost_exp}) 攻={la_v}(应{l_atk_exp}) 血={lh_v}(应{l_hp_exp}) | 右：费={rc_v}(应{r_cost_exp}) 攻={ra_v}(应{r_atk_exp}) 血={rh_v}(应{r_hp_exp})')
                            if ler: _log(f'[三维比对] 左边数值不符：{",".join(ler)}')
                            if rer: _log(f'[三维比对] 右边数值不符：{",".join(rer)}')
                            _log(f'[判定结果] 检测到假卡 → 建议选{pick_side}侧（{"左边错" if pick_side=="right" else "右边错"}）')
                            _draw_result((lc,sn),(rc,sn),pick_side,'老版本',
                                         lok,rok,ler,rer,sd)
                            result_state = 'same_version_fake'
                            last_advice = pick_side
                            last_advice_detail = f'同版本假卡：{",".join(ler) if ler else ""} {",".join(rer) if rer else ""}'
                        else:
                            # 数值识别不全 或 三维数值一致：仅顶部大字提示，需人工核对
                            if lok is None or rok is None:
                                top_txt = '⚠ 同版本！数值识别不全，请人工核对费用/攻击/生命'
                                tcol = '#FFA500'
                                _log(f'[三维OCR] 三维OCR耗时={s_ms}ms')
                                _log(f'[三维OCR] 左：费={lc_v} 攻={la_v} 血={lh_v} | 右：费={rc_v} 攻={ra_v} 血={rh_v}')
                                _log('[判定结果] 三维数值识别不全 → 提示：请人工核对')
                                last_advice_detail = '数值识别不全，需人工核对'
                            else:
                                top_txt = '⚠ 同版本！三维数值一致，请人工核对描述文字'
                                tcol = '#FFD700'
                                _log(f'[三维OCR] 三维OCR耗时={s_ms}ms')
                                _log(f'[三维OCR] 左：费={lc_v} 攻={la_v} 血={lh_v} | 右：费={rc_v} 攻={ra_v} 血={rh_v}')
                                _log('[判定结果] 三维数值一致 → 提示：请人工核对描述文字')
                                last_advice_detail = '三维数值一致，需人工核对描述'
                            tt = overlay_canvas.create_text(screen_cx,60,text=top_txt,
                                                            fill=tcol,font=('微软雅黑',22,'bold'))
                            result_items.append(tt)
                            result_state = 'same_version_manual'
                            last_advice = 'manual'
                        _log(f'[计数] 当前计数={cur_count+1}')
                        _log_recognitions_safe()
                        _update_counter(1)
                    elif res[0]=='same_version_manual':
                        (_,lc,rc,sn,l_cost,l_atk,l_hp,r_cost,r_atk,r_hp,l_text,r_text,
                         l_raw,l_sc,r_raw,r_sc,n_ms,l_type,r_type) = res
                        print(f"[=] 同版本（人工核对模式）：{lc} / {rc}")
                        _log(f'[OCR卡名] 卡名OCR耗时={n_ms}ms 左=「{lc}」(原="{l_raw}", conf={l_sc:.3f}) 右=「{rc}」(原="{r_raw}", conf={r_sc:.3f})')
                        _log(f'[版本判定] 同版本（{sn}），三维OCR已关闭，左牌型={l_type or "未知"} 右牌型={r_type or "未知"}')
                        _log(f'[图鉴数值] 左：费={l_cost} 攻={l_atk} 血={l_hp} | 右：费={r_cost} 攻={r_atk} 血={r_hp}')
                        _log('[判定结果] 显示图鉴数值+描述 → 提示：人工核对')
                        _draw_same_version_manual(lc, rc, sn,
                                                  l_cost, l_atk, l_hp,
                                                  r_cost, r_atk, r_hp,
                                                  l_text, r_text)
                        result_state = 'same_version_manual'
                        last_advice = 'manual'
                        last_advice_detail = 'OCR关：人工核对图鉴数值+描述'
                        _log(f'[计数] 当前计数={cur_count+1}')
                        _log_recognitions_safe()
                        _update_counter(1)
                    elif res[0]=='multi_version_manual':
                        (_,lc,rc,lv_txt,rv_txt,
                         l_cost,l_atk,l_hp,r_cost,r_atk,r_hp,
                         l_text,r_text,
                         l_raw,l_sc,r_raw,r_sc,n_ms,l_type,r_type) = res
                        print(f"[!] 多版本卡（人工核对）：{lc} / {rc}")
                        _log(f'[OCR卡名] 卡名OCR耗时={n_ms}ms 左=「{lc}」(原="{l_raw}", conf={l_sc:.3f}) 右=「{rc}」(原="{r_raw}", conf={r_sc:.3f})')
                        _log('[版本判定] 多版本卡方向不唯一 → 人工核对卡面水印')
                        _log(f'[候选版本] 左「{lc}」=[{lv_txt}] | 右「{rc}」=[{rv_txt}]')
                        _log(f'[图鉴数值] 左：费={l_cost} 攻={l_atk} 血={l_hp} | 右：费={r_cost} 攻={r_atk} 血={r_hp}')
                        _draw_multi_version_manual(lc, rc, lv_txt, rv_txt,
                                                   l_cost,l_atk,l_hp,r_cost,r_atk,r_hp,
                                                   l_text,r_text)
                        result_state = 'multi_version_manual'
                        last_advice = 'manual'
                        last_advice_detail = f'多版本卡：左[{lv_txt}] 右[{rv_txt}]'
                        _log(f'[计数] 当前计数={cur_count+1}')
                        _log_recognitions_safe()
                        _update_counter(1)
                    else:
                        (lc,rc,lo,ro,lsn,rsn,pick,reason,lok,rok,ler,rer,sd,
                         l_raw,l_sc,r_raw,r_sc,n_ms,s_ms,
                         lc_v,la_v,lh_v,rc_v,ra_v,rh_v,
                         l_cost_exp,l_atk_exp,l_hp_exp,r_cost_exp,r_atk_exp,r_hp_exp,
                         l_type,r_type,l_text,r_text) = res
                        _log(f'[OCR卡名] 卡名OCR耗时={n_ms}ms 左=「{lc}」(原="{l_raw}", conf={l_sc:.3f}, {lsn}, {_fmt_ord(lo)}) 右=「{rc}」(原="{r_raw}", conf={r_sc:.3f}, {rsn}, {_fmt_ord(ro)})')
                        if pick == 'unknown':
                            # 某侧系列未收录：不给方向，提示人工核对（不再反选另一侧）
                            verdict_detail = f'左={lsn}({_fmt_ord(lo)})、右={rsn}({_fmt_ord(ro)})，存在未收录系列，无法自动判定'
                            _log(f'[版本判定] 无法自动判定：{verdict_detail}')
                            top_txt = '⚠ 系列未收录，无法自动判定新旧，请人工核对'
                            tt = overlay_canvas.create_text(screen_cx, 60, text=top_txt,
                                                            fill='#FF6666', font=('微软雅黑',22,'bold'))
                            result_items.append(tt)
                            result_state = 'unknown_set'
                            last_advice = 'manual'
                            last_advice_detail = verdict_detail
                            print(f"[!] 系列未收录，无法自动判定：左={lsn}({_fmt_ord(lo)}) 右={rsn}({_fmt_ord(ro)})")
                        else:
                            if lo < ro:
                                verdict_detail = f'左边{lsn}({_fmt_ord(lo)}) 比 右边{rsn}({_fmt_ord(ro)}) 更老'
                            else:
                                verdict_detail = f'右边{rsn}({_fmt_ord(ro)}) 比 左边{lsn}({_fmt_ord(lo)}) 更老'
                            _log(f'[版本判定] 不同版本，{verdict_detail} → 建议选{pick}侧')
                            _draw_result((lc,lsn),(rc,rsn),pick,reason,lok,rok,ler,rer,sd)
                            result_state = 'different_version'
                            last_advice = pick
                            last_advice_detail = f'不同版本选老：{verdict_detail}'
                            print(f"[=] 判定：{pick}侧「{lc if pick=='left' else rc}」是真卡（{reason}）")
                        _log(f'[计数] 当前计数={cur_count+1}')
                        _log_recognitions_safe()
                        _update_counter(1)

            elif cmd == 'f8':
                if drag_mode:
                    print("[*] 请先松开Ctrl退出拖拽模式"); continue
                _log('[F8] 保存调试图（8张区域截图）')
                threading.Thread(target=_do_debug_save, daemon=True).start()
            elif cmd == 'f8_done':
                err = msg[1] if len(msg)>1 else None
                if err:
                    print(f"[!] 保存失败: {err}")
                    _log(f'[F8] 调试图保存失败: {err}')
                else:
                    print("[+] 调试图已保存到脚本目录（8张）")
                    _log('[F8] 调试图保存成功')

            elif cmd == 'clear':
                _log('[R] 手动清除提示')
                _clear_result()
                mv_state = None
            elif cmd == 'counter_reset':
                _log(f'[F6/点击归零] 计数器归零，当前计数={cur_count}，准备归档日志')
                _update_counter(reset=True)
                _archive_log(reason='计数器归零')
            elif cmd == 'exit':
                _log('[ESC] 用户退出程序')
                _save_config()
                # 第6条优化：退出时若本轮有实质记录且计数>0，自动归档到 logs/（不重开新日志）
                if _log_has_content and cur_count > 0:
                    _archive_log(reason='ESC退出自动保存', reopen=False)
                    print('[+] 退出前已自动归档本轮日志到 logs/ 目录')
                else:
                    _log_close(reason='用户退出')
                try: keyboard.unhook_all()
                except: pass
                if mouse_listener:
                    try: mouse_listener.stop()
                    except: pass
                try: overlay_root.destroy()
                except: pass
                try: counter_root.destroy()
                except: pass
                os._exit(0)
            elif cmd == 'status':
                print(f"[*] {msg[1]}")
    except Exception as e:
        import traceback; traceback.print_exc()
    if overlay_root and overlay_root.winfo_exists():
        overlay_root.after(50, process_queue)

def _param_changed():
    if drag_mode:
        # 拖拽模式下参数变化时重绘把手位置（仅非拖动时）
        if not drag_active:
            # 删除所有拖拽元素重进
            for h,_,_,_,_,_,_ in drag_handles:
                try: overlay_canvas.delete(h)
                except: pass
            overlay_canvas.delete('_drag')
            _enter_drag_mode()
    else:
        redraw_preview()
    _save_config()
    print(f"[*] 参数：宽={cur_w:.3f} 高={cur_h:.3f} 垂直={cur_cy}px 间距={cur_gap:.3f} 左dx={cur_left_dx} 右dx={cur_right_dx}")

def update_preview_loop():
    if not drag_mode:
        redraw_preview()
    if overlay_root and overlay_root.winfo_exists():
        overlay_root.after(50, update_preview_loop)

# ==================== pynput滚轮/鼠标监听 ====================
def _start_pynput():
    global _HAS_PYNPUT, mouse_listener, ctrl_held, shift_held, alt_held
    try:
        from pynput import mouse as pynput_mouse
        from pynput import keyboard as pynput_kb
    except ImportError:
        print("[!] pynput未安装，滚轮调参不可用（可用键盘方向键调参）")
        print("    pip install pynput")
        return False
    def _mods():
        return (keyboard.is_pressed('ctrl'), keyboard.is_pressed('shift'), keyboard.is_pressed('alt'))
    def on_scroll(x,y,dx,dy):
        c,s,a = _mods()
        d = 1 if dy>0 else -1
        if c and not s and not a:
            msg_queue.put(('wheel_ctrl', d))
        elif s and not c and not a:
            msg_queue.put(('wheel_shift', d))
        elif a and not c and not s:
            msg_queue.put(('wheel_alt', d))
        elif c and s and not a:
            msg_queue.put(('wheel_ctrlshift', d))
    def on_click(x,y,button,pressed):
        if button == pynput_mouse.Button.left:
            if pressed:
                msg_queue.put(('mouse_press', int(x), int(y)))
            else:
                msg_queue.put(('mouse_release', int(x), int(y)))
        elif button == pynput_mouse.Button.right:
            # 右键按下即触发识别（与F5等效），拖拽模式下由主线程忽略
            if pressed:
                msg_queue.put(('mouse_right',))
    def on_move(x,y):
        if drag_mode:
            msg_queue.put(('mouse_move', int(x), int(y)))
    listener = pynput_mouse.Listener(on_scroll=on_scroll, on_click=on_click, on_move=on_move)
    listener.daemon = True
    listener.start()
    mouse_listener = listener
    # 用keyboard库监听Ctrl键切换拖拽模式（keyboard库对修饰键更稳定）
    _HAS_PYNPUT = True
    return True

# ==================== UI初始化 ====================
def init_ui():
    global overlay_root, overlay_canvas
    global left_rect, right_rect
    global l_cost_box,l_atk_box,l_hp_box,r_cost_box,r_atk_box,r_hp_box
    global l_cost_txt,l_atk_txt,l_hp_txt,r_cost_txt,r_atk_txt,r_hp_txt
    global counter_root, counter_label

    overlay_root = tk.Tk()
    overlay_root.overrideredirect(True)
    overlay_root.attributes('-topmost', True)
    overlay_root.attributes('-transparentcolor', 'black')
    overlay_root.attributes('-alpha', 0.95)
    overlay_root.config(bg='black')
    overlay_root.geometry(f"{screen_w}x{screen_h}+0+0")
    overlay_canvas = tk.Canvas(overlay_root, width=screen_w, height=screen_h,
                               bg='black', highlightthickness=0, bd=0)
    overlay_canvas.pack(fill=tk.BOTH, expand=True)
    # 卡名框（金边实线）
    left_rect  = overlay_canvas.create_rectangle(0,0,0,0, outline='gold', width=3)
    right_rect = overlay_canvas.create_rectangle(0,0,0,0, outline='gold', width=3)
    # 三维预览小框（彩色细线）
    l_cost_box = overlay_canvas.create_rectangle(0,0,0,0, outline='#4A90E2', width=2)
    l_atk_box  = overlay_canvas.create_rectangle(0,0,0,0, outline='#F5A623', width=2)
    l_hp_box   = overlay_canvas.create_rectangle(0,0,0,0, outline='#E74C3C', width=2)
    r_cost_box = overlay_canvas.create_rectangle(0,0,0,0, outline='#4A90E2', width=2)
    r_atk_box  = overlay_canvas.create_rectangle(0,0,0,0, outline='#F5A623', width=2)
    r_hp_box   = overlay_canvas.create_rectangle(0,0,0,0, outline='#E74C3C', width=2)
    # 三维小标签
    l_cost_txt = overlay_canvas.create_text(0,0,text='费',fill='#4A90E2',font=('微软雅黑',9),state='hidden')
    l_atk_txt  = overlay_canvas.create_text(0,0,text='攻',fill='#F5A623',font=('微软雅黑',9),state='hidden')
    l_hp_txt   = overlay_canvas.create_text(0,0,text='血',fill='#E74C3C',font=('微软雅黑',9),state='hidden')
    r_cost_txt = overlay_canvas.create_text(0,0,text='费',fill='#4A90E2',font=('微软雅黑',9),state='hidden')
    r_atk_txt  = overlay_canvas.create_text(0,0,text='攻',fill='#F5A623',font=('微软雅黑',9),state='hidden')
    r_hp_txt   = overlay_canvas.create_text(0,0,text='血',fill='#E74C3C',font=('微软雅黑',9),state='hidden')

    # 计数器窗口（独立Toplevel，普通不透明窗口，可点击）
    counter_root = tk.Toplevel(overlay_root)
    counter_root.overrideredirect(True)
    counter_root.attributes('-topmost', True)
    counter_root.config(bg='#1E1E1E')
    cw, ch = 260, 42
    cx = (screen_w - cw)//2
    # 第4条优化：计数器垂直位置改为按屏幕高度比例（默认 88%），窗口中心落在该比例处，适配不同分辨率
    cy = int(screen_h * COUNTER_CY_RATIO) - ch // 2
    counter_root.geometry(f"{cw}x{ch}+{cx}+{cy}")
    counter_label = tk.Label(counter_root, text=f'已识别: {cur_count} 张  (点击归零)',
                             bg='#1E1E1E', fg='white', font=('微软雅黑',14),
                             padx=20, pady=6)
    counter_label.pack(fill=tk.BOTH, expand=True)
    counter_label.bind('<Button-1>', _on_counter_click)
    # 初始化计数器标签显示（带OCR模式状态）
    _refresh_counter_label()

# ==================== 热键绑定 ====================
def bind_hotkeys():
    keyboard.add_hotkey('f5', lambda: msg_queue.put(('f5',)))
    keyboard.add_hotkey('f8', lambda: msg_queue.put(('f8',)))
    keyboard.add_hotkey('f6', lambda: msg_queue.put(('counter_reset',)))
    keyboard.add_hotkey('f7', lambda: msg_queue.put(('kb_toggle_stat',)))
    keyboard.add_hotkey('r',  lambda: msg_queue.put(('clear',)))
    keyboard.add_hotkey('m',  lambda: msg_queue.put(('kb_mirror',)))
    keyboard.add_hotkey('esc',lambda: msg_queue.put(('exit',)))
    # 键盘调参
    keyboard.add_hotkey('ctrl+up',   lambda: msg_queue.put(('kb_wplus',)))
    keyboard.add_hotkey('ctrl+down', lambda: msg_queue.put(('kb_wminus',)))
    keyboard.add_hotkey('shift+up',  lambda: msg_queue.put(('kb_hplus',)))
    keyboard.add_hotkey('shift+down',lambda: msg_queue.put(('kb_hminus',)))
    keyboard.add_hotkey('alt+up',    lambda: msg_queue.put(('kb_vminus',)))
    keyboard.add_hotkey('alt+down',  lambda: msg_queue.put(('kb_vplus',)))
    keyboard.add_hotkey('alt+left',  lambda: msg_queue.put(('kb_gapminus',)))
    keyboard.add_hotkey('alt+right', lambda: msg_queue.put(('kb_gapplus',)))
    keyboard.add_hotkey('alt+0',     lambda: msg_queue.put(('kb_reset',)))
    # Ctrl键按下/松开 用于切换拖拽模式
    keyboard.on_press_key('ctrl',   lambda e: msg_queue.put(('key_ctrl_press',)))
    keyboard.on_release_key('ctrl', lambda e: msg_queue.put(('key_ctrl_release',)))

# ==================== OCR初始化（后台） ====================
def init_ocr_engine():
    global ocr_engine, ocr_backend, engine_loaded
    # 首选 RapidOCR：ONNX 推理，模型随包内置，体积小、可完全离线、打包友好
    try:
        from rapidocr import RapidOCR
        # 关键：把检测输入短边归一到 det_limit_side_len（默认 128），根治扁条卡名区的"整行漏检"并显著提速
        ocr_engine = RapidOCR(params={'Det.limit_side_len': det_limit_side_len})
        warm = np.full((80, 300, 3), 255, dtype=np.uint8)  # 预热，消除首帧冷启动
        ocr_engine(warm)
        ocr_backend = 'rapidocr'
        engine_loaded = True
        print(f"[+] OCR 引擎加载完成（RapidOCR / ONNXRuntime，可离线；检测短边归一={det_limit_side_len}）")
        if MEDIUM_PRELOAD:
            # 可选：后台静默预加载 rec_medium（默认关闭，避免常驻；失败题触发三级时才加载）
            threading.Thread(target=_get_rec_medium_engine, daemon=True).start()
        return
    except Exception as e:
        print(f"[-] RapidOCR 不可用（{e}），尝试回退 PaddleOCR ...")
    # 回退：PaddleOCR（需自行安装 paddleocr + paddlepaddle）
    try:
        from paddleocr import PaddleOCR
        ocr_engine = PaddleOCR(lang=OCR_LANG)
        warm = Image.new('RGB', (200, 100), (255, 255, 255))
        ocr_engine.predict(np.array(warm)[:,:,::-1])
        ocr_backend = 'paddleocr'
        engine_loaded = True
        print("[+] OCR 引擎加载完成（PaddleOCR，回退模式）")
    except Exception as e:
        print(f"[-] OCR 引擎加载失败: {e}")

# ==================== 入口 ====================
def _check_assets():
    """第1条加固：启动自检关键素材目录（缺失会导致多版本面板无版本图标、迷你图标条不显示）。"""
    try:
        base = SCRIPT_DIR
        need = [('icons_by_set', '版本图标（多版本候选面板）'),
                ('mini_icon', '迷你图标素材（外框/星际徽记）')]
        miss = []
        for d, desc in need:
            p = os.path.join(base, d)
            if not os.path.isdir(p) or not os.listdir(p):
                miss.append((d, desc))
        if miss:
            print('[!] 素材目录缺失或为空，相关图标将不显示：')
            for d, desc in miss:
                print(f'    - {d}/  （{desc}）')
            print('    请确认随包分发 icons_by_set/ 与 mini_icon/ 两个目录。')
            _log('[素材自检] 缺失：' + '、'.join(d for d, _ in miss))
        else:
            print('[+] 素材自检通过：icons_by_set、mini_icon 均已就位')
            _log('[素材自检] icons_by_set、mini_icon 均已就位')
    except Exception as e:
        print(f'[!] 素材自检异常: {e}')

def main():
    global set_index
    print("="*60)
    print("  炉石传说 - 费林「或此或彼」谜题双卡辅助工具")
    print("="*60)
    load_versions()          # 先加载真实发布日期表，供 build_set_index / 迷你卡序号使用
    set_index = build_set_index()
    load_card_db()
    _load_config()
    # 初始化日志系统（在_load_config之后，确保cur_count等配置已加载）
    _log_init()
    _check_assets()
    db_count = len(card_db)
    _log(f'程序启动，数据库共 {db_count} 张可收集卡')
    print("-"*60)
    print("  F5/鼠标右键=识别判定   F8=保存调试图   R=清除提示")
    print("  F6=计数器归零(归档日志)   F7=切换三维OCR开/关   M=镜像左侧到右侧   ESC=退出")
    print("  提示不会自动消失：在卡名识别区附近点击鼠标即视为已做出选择，提示随即关闭")
    print("  鼠标: Ctrl+滚轮=宽  Shift+滚轮=高  Alt+滚轮=垂直  Ctrl+Shift+滚轮=间距")
    print("  键盘: Ctrl+↑↓=宽  Shift+↑↓=高  Alt+↑↓=垂直  Alt+←→=间距  Alt+0=重置")
    print("  拖拽: 按住Ctrl显示8个等大小把手，拖动金色把手移卡名、拖彩色把手调三维位置")
    print("-"*60)
    print(f"[+] 日志已启用：{LOG_PATH}（归零归档至 logs/ 目录）")
    print("[*] 初始化界面...")
    init_ui()
    redraw_preview()
    bind_hotkeys()
    print("[*] 启动滚轮/拖拽监听...")
    _start_pynput()
    if _HAS_PYNPUT:
        print("[+] 滚轮调参已启用（Ctrl/Shift/Alt + 滚轮）")
    overlay_root.after(100, process_queue)
    overlay_root.after(200, update_preview_loop)
    print("[*] 后台加载 OCR 引擎中...（首次运行需要下载模型，请稍候）")
    threading.Thread(target=init_ocr_engine, daemon=True).start()
    try:
        overlay_root.mainloop()
    except KeyboardInterrupt:
        msg_queue.put(('exit',))

if __name__ == "__main__":
    main()
