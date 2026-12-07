# -*- coding: utf-8 -*-
"""
把本目录下调试好的 feilin_config.json 注入到成品目录 dist/FeilinHelper/，
这样打包出来的 exe 一启动就是你调好的识别区参数，对方无需再手动调节。

- 源文件不存在时：跳过（成品使用内置默认参数）。
- 注入时会把 count（识别计数）强制归零，避免把你这局的计数带给对方。
- 其余参数（识别区宽/高/垂直/间距、左右水平偏移、三维偏移、三维OCR开关）原样保留。
"""
import json
import os
import sys

SRC = 'feilin_config.json'
DST_DIR = os.path.join('dist', 'FeilinHelper')
DST = os.path.join(DST_DIR, 'feilin_config.json')


def main():
    if not os.path.exists(SRC):
        print('[skip] 未发现 feilin_config.json，成品将使用内置默认参数。')
        print('       若要带上你的调试参数，请把 feilin_config.json 放到本目录后再打包。')
        return 0

    if not os.path.isdir(DST_DIR):
        print('[warn] 未找到成品目录 dist/FeilinHelper，打包可能失败了。')
        return 1

    try:
        with open(SRC, 'r', encoding='utf-8') as f:
            cfg = json.load(f)
    except Exception as e:
        print(f'[warn] 读取 feilin_config.json 失败，已跳过：{e}')
        return 1

    cfg['count'] = 0  # 发布版计数器归零

    try:
        with open(DST, 'w', encoding='utf-8') as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f'[warn] 写入成品配置失败，已跳过：{e}')
        return 1

    keys = ('region_w', 'region_h', 'region_cy', 'region_gap',
            'left_dx', 'right_dx', 'stat_ocr', 'det_limit_side_len')
    brief = {k: cfg.get(k) for k in keys if k in cfg}
    print('[ok] 已把你的配置注入成品：')
    print('     ' + json.dumps(brief, ensure_ascii=False))
    print('     成品路径：' + DST)
    return 0


if __name__ == '__main__':
    sys.exit(main())
