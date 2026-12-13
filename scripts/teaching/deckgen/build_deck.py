"""Build the teaching deck's slide files from scripts/teaching/out/*.json.

Usage: python3 build_deck.py OUT_DIR   (writes OUT_DIR/project/slides/<id>.html and deck.json)
"""
import json, sys, os, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import part1, part2, part3

SECTIONS = {
 "s1": ("问题、威胁模型和模拟名单", "cover"),
 "s2": ("把名字和生日变成向量：规范化、三元组、MinHash、日期哈希、加权拼接", "normalize"),
 "s3": ("一个内积就是加权相似度，阈值 0.8 的含义", "scores"),
 "s4": ("离线标准化、余弦 K-Means 分簇、补齐矩阵", "whycluster"),
 "s5": ("CKKS 从零讲起：环、编码、RLWE、运算、旋转，玩具数值和真实参数", "ck_need"),
 "s6": ("两轮协议的真实密文运行", "div_proto"),
 "s7": ("三种恶意查询攻击与加固", "div_attack"),
 "s8": ("问题、改进方向、自测和重跑方法", "div_reflect"),
}

def main(out):
    slides = part1.SL + part2.SL + part3.SL
    os.makedirs(os.path.join(out, "project", "slides"), exist_ok=True)
    for sid, h in slides:
        open(os.path.join(out, "project", "slides", sid + ".html"), "w").write(h)
    deck = {
        "v": 5,
        "createdOnFiles": {"v": 1, "at": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")},
        "lists": "css",
        "format": {"v": 1, "shared": ["project/deck.css"]},
        "title": "隐私模糊匹配从零讲透：一个小名单走完全程",
        "order": [s for s, _ in slides],
        "sections": {k: {"description": d, "start": st} for k, (d, st) in SECTIONS.items()},
        "cover": "cover",
        "faces": {
            "noto-sans-sc": {"family": "Noto Sans SC", "href": "https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@400;700&display=swap"},
            "noto-serif-sc": {"family": "Noto Serif SC", "href": "https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@600;700&display=swap"},
            "jetbrains-mono": {"family": "JetBrains Mono", "href": "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&display=swap"},
        },
        "designSystems": [],
    }
    json.dump(deck, open(os.path.join(out, "project", "deck.json"), "w"), ensure_ascii=False, indent=1)
    return slides

if __name__ == "__main__":
    s = main(sys.argv[1] if len(sys.argv) > 1 else ".")
    print(len(s), "slides")
