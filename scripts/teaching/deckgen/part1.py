from common import *
SL = []
def add(sid, body, notes, stage=None, cls="", trans="fade"):
    SL.append((sid, sec(sid, body, notes, stage, cls, trans)))

db = W['db']; qs = W['queries']; nm = W['normalize']; tg = W['trigrams']; jc = W['jaccard']
sc = W['scores']

# ---------------- cover
add("cover", f'''
<p class="deb rise" style="--i:0">教学讲解 · private-fuzzy-matching-core</p>
<h1 class="ct rise" style="--i:1">隐私模糊匹配，从零讲透</h1>
<p class="dtx rise" style="--i:2;width:1500px">用一个 8 人的小名单和 4 个查询，把规范化、MinHash、向量编码、聚类、CKKS 加密解密、两轮协议、攻击与加固的每一步真实数值算给你看。</p>
<p class="dsm rise" style="--i:3;width:1500px">所有数字来自 scripts/teaching/ 下两个脚本的一次真实运行（仓库分支 teaching-walkthrough）：仓库自己的代码 + TenSEAL 0.3.18 + 一个手写的玩具 CKKS。</p>
''', "这一套幻灯片的目标：学过微积分、线性代数、概率论、机器学习和 C++ 的人，不需要任何密码学背景，就能从头跟到尾。每一个出现的数字都来自脚本的一次真实运行，脚本放在仓库的 teaching-walkthrough 分支 scripts/teaching/ 里，可以自己重跑。", None, "cover")

# ---------------- roadmap
parts = [
 ("1 问题", "两家机构要比对名单，但谁都不能把数据交出去。", "无"),
 ("2 文本→向量", "规范化、三元组、Jaccard、MinHash、日期哈希、加权拼接。", "集合、哈希、概率（期望、方差）"),
 ("3 打分", "一个内积就等于加权相似度；阈值 0.8 意味着什么。", "内积、余弦、范数"),
 ("4 离线分簇", "标准化 + 余弦 K-Means，把名单分成 3 簇并补齐成矩阵。", "K-Means、标准化"),
 ("5 CKKS", "多项式环、单位根编码、RLWE 加密、加法、乘法、重缩放、旋转求和。", "复数单位根、取模、多项式乘法"),
 ("6 两轮协议", "先在密文里选簇，再在簇内逐列打分、加掩码、解密看符号。", "把前面拼起来"),
 ("7 攻击与反思", "三种恶意查询攻击、加固方法和代价、召回上限、该往哪改。", "二分查找、随机掩码"),
]
cards = "".join(f'<div class="card rise" style="--i:{i+2}"><h3 class="hb">{e(a)}</h3><p class="tx">{e(b)}</p><p class="sm">需要：{e(c)}</p></div>' for i,(a,b,c) in enumerate(parts))
add("roadmap", head("路线图", "七个部分，每个数学工具都在用到前一刻才讲") + f'<div class="g4">{cards}</div>',
"每部分开头都会说明需要哪门基础课。CKKS 部分最长，因为它是唯一需要新数学的地方；但它只用到多项式乘法、复数单位根和取模，这些在线性代数和离散数学里都见过。", 0)

# ---------------- scene
add("scene", head("1 · 问题", "A 想问 B：“这位客户在你的名单上吗？”") + f'''
<div class="row">
<div class="card col rise" style="--i:2"><h3 class="hb">机构 A（查询方，例如银行）</h3>
<p class="tx">手里有客户：<b>Wladimir Petrow，30.11.1968</b></p>
<p class="tx">不想让 B 知道自己在查谁。</p></div>
<div class="card col rise" style="--i:3"><h3 class="ho">机构 B（名单方）</h3>
<p class="tx">手里有一份 8 人观察名单，其中有 <b>Vladimir Petrov，1968-11-30</b></p>
<p class="tx">不想把名单交给 A。</p></div>
</div>
<div class="row">
<div class="cardo col rise" style="--i:4"><h3 class="h">难点一：同一个人，拼写不同</h3><p class="tx">V/W、v/w、日期格式都不一样，精确比较会漏掉。所以要“模糊”匹配：算一个 0 到 1 的相似度，超过阈值才算命中。</p></div>
<div class="cardo col rise" style="--i:5"><h3 class="h">难点二：比较时谁都不能看见对方</h3><p class="tx">相似度必须在 B 看不到查询、A 看不到名单的情况下算出来。工具是同态加密：B 直接在 A 的密文上做加法和乘法。</p></div>
</div>
<p class="lead rise" style="--i:6">A 最后只应该得到一句话：<span style="color:#1F5FB8"><b>命中</b></span> 或 <span style="color:#A84F14"><b>未命中</b></span>（命中时附带一个可追责的命中令牌）。</p>
''', "这个场景来自反洗钱和制裁名单筛查：银行要查客户是否在名单上，名单方和银行都有保密义务。整套方案就是在回答：怎么在不交换明文的前提下，算出两个名字加生日的相似度并和阈值比较。", 0)

# ---------------- threat model
rows = [
 ["A 查询方", "查询明文；CKKS 私钥", "命中与否；命中时的令牌", "名单内容、簇心、其他人的分数"],
 ["B 名单方", "名单明文；只有公钥上下文，没有私钥", "什么都不该得到", "查询内容、是否命中"],
]
add("threat", head("1 · 威胁模型", "谁持有什么，谁应该知道什么") +
 f'<div class="rise" style="--i:2">' + table(["角色","持有","应该得到","不应得到"], rows, "tz", ["14%","28%","26%","32%"]) + '</div>' +
 f'''<div class="row">
<div class="card col rise" style="--i:3"><h3 class="hb">本课的假设</h3><p class="tx">B 按协议计算（半诚实）。因为 B 只看到 A 公钥下的密文，B 学不到查询。</p></div>
<div class="cardo col rise" style="--i:4"><h3 class="ho">真正难防的一方是 A</h3><p class="tx">A 握着私钥，解密什么都看得见。恶意 A 可以发构造过的“查询”，从解密结果里套出名单信息。第 7 部分专门讲这三种攻击。</p></div>
<div class="card col rise" style="--i:5"><h3 class="h">不在本课范围</h3><p class="tx">B 故意算错（只影响正确性）；A、B 串通；侧信道。</p></div>
</div>''',
"注意私钥在 A 手里：这是这个方案的结构决定的。B 在 A 的公钥下计算，所以 B 天然看不到任何东西；反过来，A 能解密 B 返回的一切，所以所有泄露风险都集中在 A 能解密到什么。这就是后面加固全部针对查询方的原因。", 0)

# ---------------- toy DB
dbrows = [[d['id'], e(d['name']), d['dob']] for d in db]
note_zh = {"Q1":"同一人；波兰/德式拼写，日.月.年格式","Q2":"同一人；另一种音译，带连字符","Q3":"不在名单；名字像 B0/B1，生日不同","Q4":"同一人；姓在前，缺中间名，无重音"}
qrows = [[q['id'], e(q['name']), q['dob_raw'], (q['truth'] or "—"), note_zh[q['id']]] for q in qs]
add("toydb", head("1 · 例子", "模拟名单 8 人，查询 4 个") + f'''
<div class="row">
<div class="col rise" style="--i:2;flex:0.9"><h3 class="ho">B 的名单</h3>{table(["编号","姓名","生日"], dbrows, "tb", ["16%","54%","30%"])}</div>
<div class="col2 rise" style="--i:3;flex:1.4"><h3 class="hb">A 的查询</h3>{table(["编号","姓名","生日原文","真身","说明"], qrows, "tbs", ["9%","28%","17%","9%","37%"])}
<p class="tx">四个查询是挑过的，各自会演示一种情况：Q1 正常命中，Q2 同一人却漏掉，Q3 正确地不命中（也被用来演示攻击），Q4 因为选错簇而漏掉。</p></div>
</div>''',
"名单故意放了两对容易混的名字：B0 和 B1 都叫 Mohammed/Mohammad Rashid(i)，B2 和 B3 都姓 Petrov(a)。Q3 不在名单上，但名字和 B0、B1 都很像，生日不同。后面每张幻灯片都用这 8 行和 4 个查询。", 0)

# ---------------- pipeline
def flow(items, start):
    out=[]
    for k,(t,cls) in enumerate(items):
        if k: out.append(f'<p class="sm pop" style="--i:{start+2*k-1}">→</p>')
        out.append(f'<p class="{cls} pop" style="--i:{start+2*k}">{e(t)}</p>')
    return '<div class="chips" style="align-items:center">' + "".join(out) + '</div>'
add("pipeline", head("全景", "整条数据流：先看一眼地图，后面逐段放大") + f'''
<h3 class="hb rise" style="--i:2">A 在本地（明文）</h3>
{flow([("规范化","chip"),("三元组集合","chip"),("MinHash 签名","chip"),("名字向量","chip"),("生日哈希向量","chip"),("√w 加权拼接","chipb"),("用 B 给的均值方差标准化","chip"),("CKKS 加密","chipb")],2)}
<h3 class="ho rise" style="--i:5">B 离线准备（明文）</h3>
{flow([("同样编码 8 条记录","chip"),("标准化","chip"),("余弦 K-Means 分 3 簇","chipon"),("按簇排成矩阵并补齐","chip")],6)}
<h3 class="h rise" style="--i:9">在线两轮（B 只碰密文，A 只解密结果）</h3>
{flow([("第 1 轮：密文查询 · 每个簇心","chipb"),("A 解密，选最近的簇","chip"),("第 2 轮：选择器取列、内积、加掩码","chipb"),("A 解密，只看正负号","chip"),("命中令牌 / 审计","chipon")],10)}
''', "这张图是整套方案的地图。蓝色框是用到线性代数或加密的步骤，橙色是之后会出问题的地方。接下来每部分底部的进度条会显示我们在地图的哪一段。", 0)

# ---------------- normalize
pairs = [("Q1","Wladimir Petrow"),("B2","Vladimir Petrov"),("Q2","Muhammad Al-Rasheed"),("B0","Mohammed Al Rashid"),("B6","María González"),("Q4","Gomez Juan"),("B7","Juan Carlos Gómez")]
nrows = [[k, e(r), e(nm[k])] for k,r in pairs]
add("normalize", head("2 · 文本→向量", "第一步：规范化，让写法不同的同一个字母变成同一个字符") + f'''
<div class="row">
<div class="col rise" style="--i:2">{table(["编号","原文","规范化后"], nrows, "tb", ["14%","43%","43%"])}</div>
<div class="col rise" style="--i:3">
<p class="fx">NFKC → casefold → 只留字母、组合符号和空格 → 合并空白</p>
<p class="tx">这是仓库 clean_name_unicode 的做法。两点值得记住：</p>
<div class="cardo"><p class="tx"><b>连字符被直接删掉</b>，不是变成空格：“Al-Rasheed” 变成 “alrasheed”，两个词粘在一起，后面会少掉好几个和 “al rashid” 共有的三元组。</p></div>
<div class="cardo"><p class="tx"><b>重音保留</b>：“gómez” 和 “gomez” 是不同字符串。这条路径不做音译（不调用 anyascii）。</p></div>
</div></div>''', "NFKC 把全角字母、合字之类的兼容字符统一成标准形式；casefold 比 lower 更彻底的大小写折叠；然后只保留 Unicode 类别为 L（字母）和 M（组合标记）的字符以及空格。注意这一步完全不做音译，所以 ó 和 o 不同，这会在 Q4 那里显现。", 1)

# ---------------- trigrams
def chipset(key, other, start):
    s=[]
    for k,g in enumerate(tg[key]):
        on = g in tg[other]
        s.append(f'<p class="chipon mark" style="--i:{k}">{e(g.replace(" ","␣"))}</p>' if on else f'<p class="chip">{e(g.replace(" ","␣"))}</p>')
    return '<div class="chips">' + "".join(s) + '</div>'
add("trigrams", head("2 · 文本→向量", "第二步：切成三元组（3-gram）集合") + f'''
<p class="fx rise" style="--i:2">“wladimir petrow” → 窗口长度 3 逐字滑动 → 去重 → 集合（␣ 表示空格）</p>
<div class="row">
<div class="col rise" style="--i:3"><h3 class="hb">Q1 · wladimir petrow（{len(tg["Q1"])} 个）</h3>{chipset("Q1","B2",0)}</div>
<div class="col rise" style="--i:4"><h3 class="ho">B2 · vladimir petrov（{len(tg["B2"])} 个）</h3>{chipset("B2","Q1",0)}</div>
</div>
<p class="lead rise" style="--i:5">橙色是两边都有的 {len(jc["Q1-B2"]["common"])} 个。只差首字母和尾字母，所以只坏掉 “wla/vla” 和 “row/rov” 这两对。</p>
''', "三元组包括跨越空格的那几个，比如 r␣p 和 ␣pe，它们编码了姓和名之间的边界。集合会去重，所以顺序信息只保留在三个字符的窗口里。一个字母的差别只会影响包含它的最多 3 个三元组，这正是三元组对拼写错误鲁棒的原因。", 1)

# ---------------- jaccard
J = [("Q1-B2","Q1 vs B2（同一人）"),("Q3-B0","Q3 vs B0（不同人）"),("Q3-B1","Q3 vs B1（不同人）"),("B2-B3","B2 vs B3（同姓）"),("Q2-B0","Q2 vs B0（同一人）"),("B0-B6","B0 vs B6（无关）")]
bars = "".join(bar(jc[k]["j"],1.0,620,"baro" if k=="Q2-B0" else "bar",i,e(lbl),360,f'{len(jc[k]["common"])}/{jc[k]["union"]} = {jc[k]["j"]:.3f}',260) for i,(k,lbl) in enumerate(J))
add("jaccard", head("2 · 文本→向量", "Jaccard 相似度：交集大小除以并集大小") + f'''
<p class="fx rise" style="--i:2">J(A, B) = |A ∩ B| / |A ∪ B|　∈ [0, 1]</p>
<div class="stack rise" style="--i:3">{bars}</div>
<div class="row">
<div class="cardo col rise" style="--i:4"><p class="tx"><b>Q2 和 B0 是同一个人，J 只有 0.231。</b>音译把 o/u、e/ee、i/ee 都换了，再加上连字符粘连，26 个三元组里只共享 6 个。</p></div>
<div class="card col rise" style="--i:5"><p class="tx"><b>Q3 不在名单上，和 B0 的 J 却有 0.667</b>，比真身 Q2 还高。只靠名字分不开，这就是要加入生日的原因。</p></div>
</div>''', "Jaccard 是集合相似度的标准定义。这里的六个数字是直接对三元组集合算的精确值，没有任何近似。后面 MinHash 是在估计这个量，而仓库实际用的分数又和它不一样，这是理解整个方案打分问题的关键。", 1)

# ---------------- MinHash idea + proof
add("whymh", head("2 · 文本→向量", "MinHash：把集合压成定长向量，同时保住 Jaccard") + f'''
<div class="row">
<div class="col">
<p class="tx rise" style="--i:2">集合大小不一（Q1 有 13 个，Q2 有 16 个），而加密计算需要定长向量。MinHash 的做法：</p>
<p class="fx rise" style="--i:3">随机取一个置换 π，h_π(S) = min π(x)，x ∈ S</p>
<p class="fxb rise" style="--i:4">定理：P[ h_π(A) = h_π(B) ] = J(A, B)</p>
<p class="tx rise" style="--i:5">取 k 个独立置换，数相等的个数：</p>
<p class="fx rise" style="--i:6">Ĵ = (1/k) Σ 1[h_i(A) = h_i(B)]　E[Ĵ] = J　Var[Ĵ] = J(1−J)/k</p>
</div>
<div class="col">
<div class="card fragment"><h3 class="hb">证明 ①</h3><p class="tx">设 U = A ∪ B。π 随机，所以 U 中每个元素成为“π 值最小者”的概率相同，都是 1/|U|（对称性）。</p></div>
<div class="card fragment"><h3 class="hb">证明 ②</h3><p class="tx">记最小者为 x*。若 x* ∈ A ∩ B，两边的最小值都是 π(x*)，相等。若 x* 只在 A 里，则 h(A) = π(x*) 严格小于 h(B)，不等。</p></div>
<div class="card fragment"><h3 class="hb">证明 ③</h3><p class="tx">所以相等 ⇔ x* ∈ A ∩ B，概率 = |A ∩ B| / |U| = J。k 次独立就是 k 个伯努利变量的平均。</p></div>
</div></div>''', "这是 MinHash 的核心定理，证明只用到对称性。点击三次依次显示证明。方差公式来自 k 个独立伯努利(J) 的均值。注意：这个定理要求 π 真的是随机置换，而且估计量是“相等的比例”。后面会看到仓库在这两点上都和教科书不同。", 1)

# ---------------- hash family
hf = W['hash_family_first8']
mh = W['minhash_hand']
adi = [r for r in mh['Q1'] if r['gram']=='adi'][0]
calc = (hf['a'][0]*adi['sha_mod'] + hf['b'][0]) % (1<<20)
assert calc == adi['perm'][0], (calc, adi)
hrows = [[f"π{i+1}", str(hf['a'][i]), str(hf['b'][i]), ("偶数，不是置换" if hf['a'][i]%2==0 else "奇数，是置换")] for i in range(4)]
hrows = [[r[0],r[1],r[2],(r[3],"hl") if "偶" in r[3] else r[3]] for r in hrows]
add("hashfam", head("2 · 文本→向量", "仓库怎么“随机置换”：先哈希到 2²⁰，再做仿射变换") + f'''
<div class="row">
<div class="col">
<p class="fx rise" style="--i:2">h(g) = int(sha256(g)) mod 2²⁰</p>
<p class="fx rise" style="--i:3">π_i(h) = (a_i · h + b_i) mod 2²⁰</p>
<p class="tx rise" style="--i:4">a_i、b_i 由 np.random.RandomState(42) 生成，A 和 B 用同一组，所以同一个三元组在两边得到同一个值。</p>
<div class="cardb rise" style="--i:5"><h3 class="h">手算一个：三元组 “adi”</h3>
<p class="mono">h = sha256("adi") mod 2²⁰ = {adi["sha_mod"]}</p>
<p class="mono">π1 = ({hf["a"][0]} × {adi["sha_mod"]} + {hf["b"][0]}) mod 2²⁰</p>
<p class="mono">&#160;&#160;&#160;= <b>{calc}</b></p></div>
</div>
<div class="col rise" style="--i:6">
{table(["函数","a","b","a 的奇偶"], hrows, "tb", ["16%","22%","22%","40%"])}
<p class="tx">当 a 为奇数时，乘 a 在模 2²⁰ 下可逆，这是真正的置换；a 为偶数时不是，会有碰撞。第 2 个函数的 a = {hf["a"][1]} 就是偶数。</p>
<p class="sm">影响：严格说偶数 a 的那些函数不满足定理的前提。实际仍近似可用，但这是仓库与教科书的一个差别。</p>
</div></div>''', f"仓库没有生成真正的随机置换（所有可能三元组的置换太大），而是用 sha256 把三元组映射到 0 到 2^20−1，再用线性同余变换模拟置换。手算的 {calc} 和脚本里记录的值一致。a 为偶数时 a·h 总是偶数，加上 b 以后只能落到一半的值上，所以不是双射。", 1)

# ---------------- hand table
union = sorted(set(tg['Q1'])|set(tg['B2']))
qmap = {r['gram']:r['perm'] for r in mh['Q1']}; bmap = {r['gram']:r['perm'] for r in mh['B2']}
pm = {**qmap, **bmap}
qmin = [min(qmap[g][c] for g in qmap) for c in range(4)]
bmin = [min(bmap[g][c] for g in bmap) for c in range(4)]
rows=[]
for g in union:
    inq = g in qmap; inb = g in bmap
    r=[e(g.replace(" ","␣")), "两边" if inq and inb else ("仅 Q1" if inq else "仅 B2")]
    for c in range(4):
        v = pm[g][c]; cls=None
        if (inq and v==qmin[c]) or (inb and v==bmin[c]):
            cls = "hb" if qmin[c]==bmin[c] else "hl"
        r.append((str(v),cls) if cls else str(v))
    rows.append(r)
sq = W['sig_first8']['Q1']; sb = W['sig_first8']['B2']
eq8 = sum(1 for a,b in zip(sq,sb) if a==b)
mk8 = " ".join("=" if a==b else "≠" for a,b in zip(sq,sb))
add("mhhand", head("2 · 文本→向量", "手算 Q1 和 B2 的前 4 个 MinHash 值") + f'''
<div class="row">
<div class="rise" style="--i:2;width:860px">{table(["三元组","属于","π1","π2","π3","π4"], rows, "tc", ["15%","17%","17%","17%","17%","17%"])}</div>
<div class="col rise" style="--i:3">
<p class="tx">每一列在 Q1 的行里取最小、在 B2 的行里取最小。蓝色：两边的最小值来自同一个共享三元组，相等；橙色：不等。</p>
<p class="tx">π2 上 B2 独有的 “rov” 拿到 {bmin[1]}，比 Q1 的最小值 {qmin[1]} 还小，于是这一位不等。</p>
<div class="card"><h3 class="h">签名（每列的最小值）</h3>
{table(["","π1","π2","π3","π4"], [["Q1"]+[str(x) for x in qmin], ["B2"]+[str(x) for x in bmin], [""]+[("相等","hb") if x==y else ("不等","hl") for x,y in zip(qmin,bmin)]], "tc", ["16%","21%","21%","21%","21%"])}
<p class="tx">继续算下去：前 8 位里 {eq8} 位相等，前 50 位里相等的比例是 {W["minhash_convergence"]["Q1-B2"]["equal_frac"]["50"]:.2f}。</p></div>
</div></div>''', "这张表是用仓库同一套哈希族算出来的真实值。共享三元组在两边产生完全一样的数（因为是同一个确定性函数），所以只要“全体最小”落在共享三元组上，两边的签名这一位就相等。π2 这一列正好演示了定理里“x* 只在一边”的情形。", 1)

# ---------------- convergence
cv = W['minhash_convergence']
ks = ["1","5","10","25","50","100","200"]
cards=[]
for ci,(key,lbl) in enumerate([("Q1-B2","Q1–B2 同一人"),("Q2-B0","Q2–B0 同一人"),("B0-B6","B0–B6 无关")]):
    J0 = cv[key]['true']
    rr = "".join(bar(cv[key]['equal_frac'][k],1.0,300,"bar",ci*7+j,f"k={k}",110,f(cv[key]['equal_frac'][k],3),110) for j,k in enumerate(ks))
    sd50 = math.sqrt(J0*(1-J0)/50)
    cards.append(f'<div class="card col rise" style="--i:{ci+2}"><h3 class="h">{lbl}</h3><p class="tx">真实 J = <b>{J0:.3f}</b></p>{rr}<p class="sm">k=50 时理论标准差 √(J(1−J)/50) = {sd50:.3f}</p></div>')
add("converge", head("2 · 文本→向量", "“相等比例” Ĵ 随 k 增大逼近真实 J") + f'<div class="row">{"".join(cards)}</div>' +
 P("k = 1 时只能是 0 或 1；k = 200 时三组分别是 0.725、0.255、0.000，都落在真实值附近。这就是教科书里 MinHash 的样子。", "lead", 5),
"这里的 Ĵ 是教科书估计量：签名中相等的位数除以 k。三组的收敛都符合 J(1−J)/k 的方差。完全无关的 B0 和 B6 没有一个共享三元组，所以无论 k 多大，相等比例永远是 0。请记住这一点，下一张它会变成 0.58。", 1)

# ---------------- repo cosine
s = W['all_db_pairs_summary']
crow = [["Q1–B2 同一人", f(cv["Q1-B2"]["true"],3), f(cv["Q1-B2"]["equal_frac"]["50"],3), (f(cv["Q1-B2"]["raw_cos"]["50"],3),"hb")],
        ["Q2–B0 同一人", f(cv["Q2-B0"]["true"],3), f(cv["Q2-B0"]["equal_frac"]["50"],3), (f(cv["Q2-B0"]["raw_cos"]["50"],3),"hl")],
        ["B0–B6 无关", f(cv["B0-B6"]["true"],3), f(cv["B0-B6"]["equal_frac"]["50"],3), (f(cv["B0-B6"]["raw_cos"]["50"],3),"hl")],
        ["名单内 28 对", f"最大 {s['jaccard_max']:.3f}", f"最大 {s['est50_max']:.3f}", f"{s['repo_cos50_min']:.3f} ~ {s['repo_cos50_max']:.3f}"]]
add("repocos", head("2 · 文本→向量 · 与教科书不同", "仓库没有数“相等个数”，而是把最小值本身当成向量算余弦") + f'''
<p class="fxo rise" style="--i:2">name_sim(A, B) = ⟨ s_A/‖s_A‖ , s_B/‖s_B‖ ⟩，　s = (min π_1, …, min π_50) 的原始数值</p>
<div class="rise" style="--i:3">{table(["组合","真实 J","教科书 Ĵ（k=50）","仓库余弦（k=50）"], crow, "tb", ["31%","20%","24%","25%"])}</div>
<div class="row">
<div class="cardo col rise" style="--i:4"><p class="tx"><b>没有一个共同三元组的 B0 和 B6，仓库给出 0.582。</b>名单里 28 对互不相同的人，余弦全部落在 {s['repo_cos50_min']:.3f} 到 {s['repo_cos50_max']:.3f}，中位数 {s['repo_cos50_median']:.3f}。</p></div>
<div class="card col rise" style="--i:5"><p class="tx">为什么这么做：余弦就是归一化后的内积，而 CKKS 最擅长算内积。代价是分数的“零点”不在 0，分数被挤在一小段区间里。</p></div>
</div>''', "这是理解整个方案打分问题最重要的一张。教科书估计 Jaccard 的方法是数相等的位数；仓库的 encoder 把 50 个最小值组成实数向量，各自 L2 归一化，然后用内积作为名字相似度。这个量不是 Jaccard 的估计，它对无关名字也给出 0.5 以上的值。数字来自 all_db_pairs 和 minhash_convergence 两个字段。", 1)

# ---------------- baseline derivation
def base(n): return (n+2)/(2*(n+1))
nsz = sorted(len(tg[k]) for k in tg if k.startswith("B"))
add("baseline", head("2 · 文本→向量 · 与教科书不同", "无关名字为什么也有 0.5 以上：一个概率论小推导") + f'''
<div class="row">
<div class="col">
<p class="tx rise" style="--i:2">把哈希值缩放到 [0,1)。无关的两个名字，各自的每个最小值 X、Y 可近似看成独立的“n 个均匀变量的最小值”：</p>
<p class="fx rise" style="--i:3">E[X] = 1/(n+1)　E[X²] = 2/((n+1)(n+2))</p>
<p class="tx rise" style="--i:4">50 维向量的余弦，按大数定律近似为</p>
<p class="fxb rise" style="--i:5">cos ≈ k·E[X]E[Y] / (k·E[X²]) = (n+2) / (2(n+1))</p>
<p class="tx rise" style="--i:6">名单里集合大小 n 在 {nsz[0]} 到 {nsz[-1]} 之间：</p>
<p class="mono rise" style="--i:7">n={nsz[0]} → {base(nsz[0]):.3f}　n=13 → {base(13):.3f}　n={nsz[-1]} → {base(nsz[-1]):.3f}</p>
</div>
<div class="col">
<div class="cardo rise" style="--i:8"><h3 class="ho">结论</h3><p class="tx">所有坐标都是正数，向量都挤在第一象限，余弦不可能接近 0。n 越大越接近 0.5，但永远到不了 0。</p></div>
<div class="card rise" style="--i:9"><h3 class="h">对照三个数</h3><p class="tx">粗略模型：约 0.53<br>本例 28 对中位数：{s["repo_cos50_median"]:.3f}<br>仓库大规模报告：中位数 0.55，99 分位 0.73</p><p class="sm">最后一行出自 compare-tracks 分支的 docs/TRACK_COMPARISON.md（合成数据）。</p></div>
<div class="card rise" style="--i:10"><p class="tx">一种改法：把每个最小值做 one-hot 或按位编码，内积就等于“相等的个数”，回到教科书估计量。</p></div>
</div></div>''', "推导用到两个事实：n 个独立 U(0,1) 的最小值服从 Beta(1,n)，均值 1/(n+1)，二阶矩 2/((n+1)(n+2))；两个独立向量的内积除以范数乘积，在维数较大时近似为 E[XY]/E[X²]。这只是粗略模型，实际集合大小不同、50 维也不算大，所以小样本中位数偏高一些，但量级完全对得上。最后一条改法是建议，不是仓库现状。", 1)

# ---------------- DOB
vec = W['vectors']; dn = vec['dob_nonzero']
drows = [[k, (q['dob'] if k.startswith('Q') else [d for d in db if d['id']==k][0]['dob']), f"{dn[k][0]}, {dn[k][1]}"] for k,q in [("Q1",qs[0]),("B2",None),("Q2",qs[1]),("B0",None),("Q3",qs[2]),("B1",None)]]
drows = [[r[0],r[1],(r[2],"hb") if r[0] in ("Q1","B2","Q2","B0") else (r[2],"hl")] for r in drows]
add("dob", head("2 · 文本→向量", "生日：两次哈希到 256 维的稀疏向量") + f'''
<div class="row">
<div class="col">
<p class="tx rise" style="--i:2">先统一成 ISO 格式（Q1 的 “30.11.1968” 按日在前解析为 1968-11-30），然后：</p>
<p class="fx rise" style="--i:3">桶 b₀ = H("20260904:0:" + 日期) mod 128<br>桶 b₁ = H("20260904:1:" + 日期) mod 128</p>
<p class="fx rise" style="--i:4">向量 256 维：第 b₀ 位和第 128+b₁ 位为 1/√2 ≈ {vec["dob_amplitude"]:.4f}，其余为 0</p>
<p class="tx rise" style="--i:5">单位向量。同一日期内积 = ½ + ½ = 1；不同日期几乎总是 0（每块撞桶概率约 1/128）。</p>
</div>
<div class="col rise" style="--i:6">
{table(["编号","日期","非零位置"], drows, "tb", ["18%","40%","42%"])}
<div class="cardo"><p class="tx"><b>日期这里没有“模糊”。</b>Q3 的 1981-02-02 和 B1 的 1980-07-02 只差几个月，内积是 0；差一天也是 0。</p></div>
</div></div>''', "日期属性的 kind 是 exact_hash_vector：两块各 128 个桶，用 sha256 加固定种子 20260904 选桶。这样设计的好处是同一日期内积恰好为 1，且向量是单位向量；坏处是完全没有容错，打错一位、月日颠倒都会变成 0。表里的位置编号是 0 到 255 的下标，第二块已经加了 128。", 1)

# ---------------- concat
q1 = vec['name_match_unit_first8']['Q1'][:4]; q1m = vec['q1_match_first8'][:4]
w07 = math.sqrt(0.7)
add("concat", head("2 · 文本→向量", "加权拼接：一个内积就等于加权相似度") + f'''
<p class="fxb rise" style="--i:2">v = [ √0.7 · 名字单位向量 ; √0.3 · 生日单位向量 ]</p>
<p class="fxb rise" style="--i:3">⟨v_q, v_r⟩ = 0.7·⟨n_q, n_r⟩ + 0.3·⟨d_q, d_r⟩ = 0.7·名字相似度 + 0.3·生日相似度</p>
<div class="rowc rise" style="--i:4"><div style="width:274px;height:56px;background:#1F5FB8;border-radius:8px 0 0 8px"></div><div style="width:1390px;height:56px;background:#A84F14;border-radius:0 8px 8px 0"></div></div>
<div class="rowc"><p class="sm" style="width:274px">名字 50 维</p><p class="sm" style="width:1390px">生日 256 维（只有 2 个非零）　→ 匹配向量共 {vec["match_dim"]} 维，‖v‖² = 0.7 + 0.3 = 1</p></div>
<div class="row">
<div class="card col rise" style="--i:5"><h3 class="h">Q1 的匹配向量，真实数值</h3>
<p class="mono">名字单位向量前 4 维 {lst(q1,6)}</p>
<p class="mono">× √0.7 = {w07:.5f}</p>
<p class="mono">→ {lst(q1m,6)}</p>
<p class="mono">第 145、265 维 = √0.3 × 1/√2 = {vec["weighted_dob_amplitude"]:.6f}</p></div>
<div class="card col rise" style="--i:6"><h3 class="h">还有一个更长的“分簇向量”</h3><p class="tx">名字用 200 个 MinHash 而不是 50 个，拼上同样的 256 维生日，共 {vec["cluster_dim"]} 维。它只用于第 1 轮找簇，最终打分用 306 维的匹配向量。</p></div>
</div>''', "√w 的技巧：两段各自是单位向量，分别乘以权重的平方根再拼接，拼接向量的内积自动变成加权和，范数平方等于权重之和 1。这样最终打分只需要一次内积，而内积正是 CKKS 最便宜的操作。Q1 的生日桶 95 和 215 在拼接后的下标是 50+95=145 和 50+215=265。", 1)

# ---------------- score heatmap
smat = W['score_matrix']
hrows=[]
for qi,q in enumerate(qs):
    r=[q['id']]
    for bi in range(8):
        v=smat[qi][bi]; bid=f"B{bi}"
        if v>=0.8: r.append((f"{v:.3f}","hb"))
        elif q['truth']==bid: r.append((f"{v:.3f}","hl"))
        else: r.append(f"{v:.3f}")
    hrows.append(r)
verdict = [("Q1","B2 得 0.940，命中，正确","hb"),("Q2",f"真身 B0 只有 {sc['Q2-B0']['total']:.3f}（名字 {sc['Q2-B0']['name']:.3f}），漏掉","hl"),("Q3",f"最高是 B0 的 {sc['Q3-B0']['total']:.3f}，不命中，正确","hb"),("Q4",f"B7 得 {sc['Q4-B7']['total']:.3f}，明文里能命中（但第 6 部分会被分簇漏掉）","hb")]
add("scores", head("3 · 打分", "4 个查询 × 8 条记录的全部分数（明文，阈值 τ = 0.8）") +
 f'<div class="rise" style="--i:2">' + table(["查询"]+[f"B{i}" for i in range(8)], hrows, "tb", ["10%"]+["11.25%"]*8) + '</div>' +
 '<div class="g2">' + "".join(f'<div class="{"cardb" if c=="hb" else "cardo"} rise" style="--i:{i+3}"><p class="tx"><b>{k}</b>　{e(t)}</p></div>' for i,(k,t,c) in enumerate(verdict)) + '</div>',
"这是明文下的“标准答案”：后面加密协议算出来的每一个分数都应该和这张表一致（只差 1e-5 量级的 CKKS 误差）。蓝色是达到 0.8 的格子，橙色是真身却没达到 0.8 的格子。Q2 的 0.7236 = 0.7 × 0.6052 + 0.3 × 1。", 2)

# ---------------- DOB gate
hi = [p for p in W['all_db_pairs'] if p['repo_cos50'] >= (0.8-0.3)/0.7]
add("dobgate", head("3 · 打分", "把 0.8 的阈值拆开看：生日实际上是一道必须完全相等的门") + f'''
<p class="fxb rise" style="--i:2">0.7 · 名字 + 0.3 · 生日 ≥ 0.8</p>
<div class="row">
<div class="card col rise" style="--i:3"><h3 class="h">生日不同（= 0）</h3><p class="tx">需要 名字 ≥ 0.8 / 0.7 = 1.143，不可能。</p><p class="big">不可能命中</p></div>
<div class="card col rise" style="--i:4"><h3 class="h">生日相同（= 1）</h3><p class="tx">需要 名字 ≥ 0.5 / 0.7 = {(0.5/0.7):.3f}</p><p class="big">{(0.5/0.7):.3f}</p></div>
</div>
<div class="row">
<div class="cardo col rise" style="--i:5"><h3 class="ho">后果一：漏报</h3><p class="tx">生日录错一位就必然漏；生日对了，名字还得过 {(0.5/0.7):.3f}，而同一人的 Q2 只有 {sc["Q2-B0"]["name"]:.3f}。</p></div>
<div class="cardo col rise" style="--i:6"><h3 class="ho">后果二：误报</h3><p class="tx">名单 28 对里有 {len(hi)} 对名字余弦超过 {(0.5/0.7):.3f}（{", ".join(p["pair"]+" "+f(p["repo_cos50"],3) for p in hi)}）。仓库报告无关名字 99 分位是 0.73，所以同生日的陌生人里约 1% 会被判命中。</p></div>
</div>''', "这一页是全部打分逻辑的浓缩。因为生日相似度只能是 0 或 1，而名字相似度的“地板”在 0.5 左右，阈值 0.8 实际上变成了：生日必须完全相同，并且名字余弦要超过 0.714。所谓模糊只发生在名字那 0.714 到 1 的窄区间里。0.73 这个 99 分位数来自 TRACK_COMPARISON.md。", 2)

# ---------------- check 1
qa = [
 ("为什么 MinHash 两边相等的概率恰好是 Jaccard？", "随机置换下，并集里每个元素等可能成为最小者；两边相等当且仅当这个最小者在交集里，概率 |A∩B|/|A∪B|。"),
 ("仓库的名字余弦为什么对毫无关系的名字也有 0.5 以上？", "它用的是最小值的原始数值。这些数都是正的，向量都在第一象限；粗算余弦约为 (n+2)/(2(n+1))，永远大于 0.5。"),
 (f"Q3 与 B0 的名字余弦高达 {sc['Q3-B0']['name']:.3f}，为什么不会命中？", f"生日不同，生日项为 0，总分最多 0.7 × 1 = 0.7 < 0.8。实际是 {sc['Q3-B0']['total']:.3f}。"),
]
blocks = "".join(f'<div class="card"><h3 class="h">{i+1}. {e(q)}</h3><p class="tx fragment">答：{e(a)}</p></div>' for i,(q,a) in enumerate(qa))
add("check1", head("自测 · 1", "先停一下，不看答案能答出来吗？") + f'<div class="stack">{blocks}</div>',
"点击依次显示答案。三题分别检查：MinHash 定理的证明思路、仓库实现和教科书的差别、阈值拆解。如果第三题答不出来，回看上一页的不等式。", 2, "alt")
