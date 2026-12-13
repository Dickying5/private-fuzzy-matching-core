from common import *
SL = []
def add(sid, body, notes, stage=None, cls="", trans="fade"):
    SL.append((sid, sec(sid, body, notes, stage, cls, trans)))
db = W['db']; qs = W['queries']; off = W['offline']; r1 = W['round1_plain']; rk = W['round1_rank']
lg = W['legacy']; hd = W['hardened']; at = W['attacks']; sc = W['scores']
name = {d['id']:d['name'] for d in db}

# ---------------- divider for protocol
add("div_proto", '''<p class="deb rise" style="--i:0">6 · 两轮协议</p>
<h2 class="dt rise" style="--i:1">现在把所有零件装起来</h2>
<p class="dtx rise" style="--i:2" >A 有加密好的查询，B 有分好簇的名单矩阵和 A 的公开上下文。下面用真实的 TenSEAL 运行，跟着 Q1 走完两轮。</p>''',
"从这里开始所有密文运算都是 TenSEAL 真实执行的结果，参数是 N = 8192、模数 60+40+40+60、Δ = 2^40。这一部分讲的是仓库的原始（legacy）协议，加固版在第 7 部分。", None, "dark")

# ---------------- round 1
rows=[]
for q in qs:
    qid=q['id']; v=r1[qid]; o=rk[qid]['order']; tc=rk[qid]['true_cluster']
    ch=o[0]
    ok = "—" if tc is None else ("对", "hb") if ch==tc else ("错：真身在簇 %d，排第 %d" % (tc, rk[qid]['true_rank']), "hl")
    rows.append([qid]+[f(x,4) for x in v]+[f"簇 {ch}", ok])
add("p_round1", head("6 · 两轮协议", "第 1 轮：在密文里和 3 个簇心做内积，A 解密后选最近的簇") + f'''
<div class="row">
<div class="col">
<p class="fx rise" style="--i:2">A → B：Enc(Q1 标准化分簇向量)，{W["ckks_real"]["ct_cluster_bytes"]:,} 字节</p>
<p class="fxb rise" style="--i:3">B：对每个簇心 c_j 算 Enc(⟨q, c_j⟩) = (Enc(q) × c_j).sum()</p>
<p class="tx rise" style="--i:4">一次密文乘明文，加一次旋转求和（456 维要 9 次旋转）。3 个结果密文一起发回，共 {lg["Q1"]["down1_bytes"]:,} 字节。</p>
<p class="fx rise" style="--i:5">A 解密：{lst(lg["Q1"]["round1_decrypted"],8)}</p>
<p class="tx rise" style="--i:6">和明文 {lst(r1["Q1"],4)} 相差 {lg["Q1"]["round1_err"]:.1e}。最大的是簇 1，B2 就在簇 1。</p>
</div></div>
<div class="rise" style="--i:7">{table(["查询","簇 0","簇 1","簇 2","A 选","选得对吗"], rows, "tb", ["10%","14%","14%","14%","12%","36%"])}</div>
''', "第 1 轮 A 拿到的是 3 个原始内积值。B 什么都看不到，但 A 看到了查询和每个簇心的精确内积，这正是第 7 部分 e_i 攻击利用的地方。Q4 的真身 B7 在簇 1，但簇 1 的分数排第 3，A 会去查簇 2，从此看不到 B7。", 5)

# ---------------- selector
add("p_select", head("6 · 两轮协议", "第 2 轮的钥匙：加密的 one-hot 选择器，B 不知道自己取的是哪一簇") + f'''
<div class="row">
<div class="col">
<p class="tx rise" style="--i:2">A 选了簇 1，于是把选择器 s = [0, 1, 0] 加密后发给 B（同时发 Enc(306 维匹配向量)）。</p>
<p class="tx rise" style="--i:3">对每一列 c = 0..4，B 抽一个随机掩码 m_c ∈ [1, 10]，算：</p>
<p class="fxb rise" style="--i:4">Enc(s) × (m_c · M[:, c, :])　→ Enc(m_c · 被选簇第 c 列的记录向量)</p>
<p class="fxb rise" style="--i:5">· Enc(q)　→ Enc(m_c · 分数)</p>
<p class="fxb rise" style="--i:6">+ (−m_c · τ)　→ Enc(m_c · (分数 − 0.8))</p>
<p class="sm rise" style="--i:7">第一步是密文 × 明文矩阵（1 层），第二步是密文 × 密文（1 层，需要重线性化），正好用满 2 层。</p>
</div>
<div class="col">
<div class="card rise" style="--i:8"><h3 class="h">第 0 列时 M[:, 0, :] 的 3 行</h3>
<div class="rowc"><p class="chip" style="width:110px">s₀ = 0</p><p class="tx">簇 0 第 0 列：B1</p></div>
<div class="rowc"><p class="chipon mark" style="width:110px">s₁ = 1</p><p class="tx"><b>簇 1 第 0 列：B2</b></p></div>
<div class="rowc"><p class="chip" style="width:110px">s₂ = 0</p><p class="tx">簇 2 第 0 列：B0</p></div>
<p class="tx">s 和矩阵相乘 = 0·B1 + 1·B2 + 0·B0 = B2 的向量。但这个乘法发生在密文里，B 看不到 s。</p></div>
<div class="cardo rise" style="--i:9"><p class="tx">掩码 m_c 被乘进明文矩阵和阈值里，不额外消耗层数。A 解密得到的是 m_c(分数 − τ)：正负号可靠，大小被打乱。</p></div>
</div></div>''', "这是整个协议最巧妙的地方：B 不知道 A 选了哪个簇，因为选择器是加密的；但 B 仍然能在密文上把那一簇的每一列取出来。代价是一个密文乘密文。仓库代码在 protocol.py 的 column_wise_multi_probe_matching。", 5)

# ---------------- round 2 numbers Q1
rows=[]
for r in lg["Q1"]["round2"]:
    rows.append([str(r["col"]), r["record"] or "补齐", f(r["m"],4), f(r["score"],6), f(r["expected"],6), (f(r["decrypted"],6),"hb" if r["hit"] else None) if r["hit"] else f(r["decrypted"],6), ("命中","hb") if r["hit"] else "否"])
add("p_round2", head("6 · 两轮协议", "第 2 轮的真实数值（Q1，簇 1 的 5 列）") +
 f'<div class="rise" style="--i:2">' + table(["列","记录","掩码 m","真实分数","m·(分数−0.8)","A 解密","判定"], rows, "tb", ["7%","10%","13%","15%","19%","19%","17%"]) + '</div>' + f'''
<div class="row">
<div class="cardb col rise" style="--i:3"><p class="tx">B2：1.840414 × (0.939954 − 0.8) = {lg["Q1"]["round2"][0]["expected"]:.6f}，解密得 {lg["Q1"]["round2"][0]["decrypted"]:.6f}，误差 {abs(lg["Q1"]["round2"][0]["err"]):.1e}。大于 0，命中。</p></div>
<div class="card col rise" style="--i:4"><p class="tx">其他 4 列都是负数。A 只知道“不够”，不知道差多少，因为每列的 m 不同且 A 不知道。判定规则在仓库里是“解密值 &gt; 10⁻⁴”，留出 CKKS 误差余量。</p></div>
</div>''', "每列各自的随机掩码 m 让 A 无法比较不同列的远近，只能看正负号。仓库的判定阈值是 1e-4 而不是 0，用来吸收 CKKS 的 1e-5 量级误差。每个结果密文 131,216 字节。", 5)

# ---------------- other queries + Q4 exhaustive
def r2(q):
    return ", ".join(f'{(r["record"] or "补齐")} {r["decrypted"]:.3f}' for r in lg[q]["round2"])
q4all = W['legacy_Q4_all_probes']
b7 = [r for r in q4all['round2'] if r['record']=='B7'][0]
add("p_others", head("6 · 两轮协议", "另外三个查询：一个正确拒绝，两个漏掉，漏的原因不同") + f'''
<div class="g3">
<div class="cardo rise" style="--i:2"><h3 class="ho">Q2 漏（打分问题）</h3><p class="tx">选对了簇 2。B0 解密 {lg["Q2"]["round2"][0]["decrypted"]:.4f} &lt; 0：真实分数 {sc["Q2-B0"]["total"]:.4f}，名字只有 {sc["Q2-B0"]["name"]:.4f}，没过 0.714。</p><p class="monos">{r2("Q2")}</p></div>
<div class="cardb rise" style="--i:3"><h3 class="hb">Q3 正确拒绝</h3><p class="tx">选了簇 0（只有 B1）。B1 解密 {lg["Q3"]["round2"][0]["decrypted"]:.4f}，补齐列全负。Q3 本就不在名单上。</p><p class="monos">{r2("Q3")}</p></div>
<div class="cardo rise" style="--i:4"><h3 class="ho">Q4 漏（选簇问题）</h3><p class="tx">明文分数 {sc["Q4-B7"]["total"]:.3f} 本可命中，但第 1 轮选了簇 2，B7 在簇 1，根本没被比较。</p><p class="monos">{r2("Q4")}</p></div>
</div>
<div class="row">
<div class="card col rise" style="--i:5"><h3 class="h">把 3 个簇都查一遍</h3><p class="tx">扫 {q4all["scanned"]} 列而不是 5 列：B7 解密 {b7["decrypted"]:.4f} &gt; 0，命中。查得越多，越接近逐条比较，分簇省下的成本就没了。</p></div>
<div class="card col rise" style="--i:6"><h3 class="h">大规模上的同一问题（仓库报告，合成数据）</h3><p class="tx">只查前 3 个簇：1 千条漏 10.8%，4 千条漏 17.1%，1 万条漏 17.0%。查前 20 个簇，1 万条仍漏 10.2%。</p></div>
</div>''', "Q2 和 Q4 是两种完全不同的漏报：Q2 是打分不够好，比较了但分数不够；Q4 是候选选择不够好，根本没比较。第二种在大规模时更严重，数字来自 compare-tracks 分支的 TRACK_COMPARISON.md 第 2.2 节。", 5)

# ---------------- token & accountability
tk = W['token_Q1']
add("p_token", head("6 · 两轮协议", "命中之后：命中令牌、明文复核、可追责") + f'''
<div class="row">
<div class="col">
<div class="cardb rise" style="--i:2"><h3 class="h">本次运行真的走了的部分</h3>
<p class="tx">Q1 命中令牌：通道 {tk["lane"]}，探测 {tk["probe"]}，位置 {tk["position"]}，列 {tk["column"]}。</p>
<p class="tx">B 用自己保存的置换把位置 {tk["position"]} 映回簇 {tk["perm_maps_to_cluster"]}，第 {tk["column"]} 列就是 <b>{tk["record"]}</b>。</p>
<p class="tx">披露前在明文里复核：{tk["plaintext_recheck_score"]:.6f} ≥ {tk["tau"]}，通过。</p></div>
<div class="card rise" style="--i:3"><h3 class="h">令牌里没有名字</h3><p class="tx">A 只拿到一串位置坐标，真正是谁只有 B 能解开。A 要拿到身份，必须走披露流程。</p></div>
</div>
<div class="col">
<div class="card rise" style="--i:4"><h3 class="h">仓库的问责层（PR #2，已合并）</h3>
<p class="tx">· 每次查询都要一份 Ed25519 签名的授权，承诺案件和查询内容<br>· 授权和收据写进 Merkle 透明日志，检查点有共同签名<br>· 每个通道的置换密封给合规方托管<br>· 披露台做 8 项检查，含上面的明文复核<br>· “不得联系客户”标记，防止泄密提醒</p></div>
<div class="cardo rise" style="--i:5"><p class="tx">签名、透明日志和托管这些步骤，本次教学运行<b>没有执行</b>，这里只按仓库文档介绍。</p></div>
</div></div>''', "命中令牌的设计让“谁被命中”这件事只能通过受控流程揭开：A 拿到的只是位置，B 才能映射回记录，而披露台会在明文里重新算一次分数，防止 CKKS 误差或恶意构造造成的假命中。问责层的细节在 docs/ACCOUNTABILITY_AND_DISCLOSURE.md。", 5)

# ---------------- divider attacks
add("div_attack", '''<p class="deb rise" style="--i:0">7 · 攻击与加固</p>
<h2 class="dt rise" style="--i:1">如果 A 不老实呢？</h2>
<p class="dtx rise" style="--i:2">A 握着私钥，解密什么都看得见。只要能自己构造“查询”，就能把 B 的计算变成一台回答问题的机器。下面三种攻击都在原始协议上真实跑过。</p>''',
"三种攻击分别针对第 1 轮的原始内积、第 2 轮查询向量的长度、第 2 轮选择器的取值。每一种后面都有对应的加固。", None, "dark")

# ---------------- e_i attack
rows=[]
lab = {0:"名字第 1 维",1:"名字第 2 维",2:"名字第 3 维",295:"生日桶 95（B2 的生日）",255:"生日桶 55（B0 的生日）"}
for r in at['ei_legacy']:
    rows.append([lab[r['dim']], lst(r['recovered'],6), lst(r['true'],6)])
add("a_ei", head("7 · 攻击一", "e_i 探测：查询换成单位向量，第 1 轮直接吐出簇心坐标") + f'''
<p class="fxo rise" style="--i:2">查询 = e_i（第 i 维为 1，其余 0）→ B 返回 ⟨e_i, c_j⟩ = c_j[i]，j = 0, 1, 2</p>
<div class="rise" style="--i:3">{table(["探测的维","A 解密得到（簇 0, 1, 2）","真实簇心坐标"], rows, "tb", ["36%","32%","32%"])}</div>
<div class="row">
<div class="cardo col rise" style="--i:4"><p class="tx">456 次查询拿到全部簇心。误差约 1.2e-5，等于精确。</p></div>
<div class="cardo col rise" style="--i:5"><p class="tx">生日维最危险：桶 95 只在簇 1 为正，说明簇 1 里有人生日落在这个桶。日期只有约 3.6 万种，逐个算桶就能反查名单成员的生日。</p></div>
</div>''', "这个攻击在仓库测试 test_legacy_round1_leaks_centroid_coordinates 里有记录。表里的“真实簇心坐标”是标准化空间里的簇心，A 本不该知道。生日维 295 = 200 + 95，对应 B2 的生日 1968-11-30 的第一个桶。", 6)

# ---------------- norm amplification
na = at['norm_amp_legacy']
chips = "".join(f'<p class="{"chipb" if t["hit"] else "chip"} pop" style="--i:{i}">λ={t["lam"]:.4f} {"命中" if t["hit"] else "否"}</p>' for i,t in enumerate(na['trace']))
add("a_norm", head("7 · 攻击二", "放大查询长度 + 二分查找，读出“不命中”的人的精确分数") + f'''
<div class="row">
<div class="col">
<p class="fxo rise" style="--i:2">把匹配向量乘 λ：分数变成 λ·s，判定变成 λ·s ≥ 0.8 吗？</p>
<p class="tx rise" style="--i:3">对 λ 二分查找命中/不命中的分界 λ*，就得到 s = 0.8 / λ*。</p>
<p class="tx rise" style="--i:4">目标：Q3 对簇 0 里的 B1（Q3 本该得不到任何信息）。</p>
</div>
<div class="col">
<div class="cardo rise" style="--i:5"><p class="tx">{na["queries_used"]} 次查询后 λ* = {na["lambda_star"]:.6f}</p><p class="big">s ≈ {na["recovered_score"]:.4f}</p><p class="tx">真实分数 {na["true_best_score"]:.6f}。掩码 m 只影响大小，不影响正负号，所以挡不住。</p></div>
</div></div>
<div class="chips">{chips}</div>
<p class="tx rise" style="--i:6">能读出任意名字和名单记录的精确相似度，就能一边换名字一边重建名单。</p>
''', "原始协议从不检查查询向量是不是单位长度。分数和查询长度成正比，所以 A 可以用长度做旋钮。每次查询只泄露一个比特（命中或不命中），但二分查找每次把区间减半，14 次就把分数精确到 1e-4。", 6)

# ---------------- selector abuse
sl = at['selector_legacy']
add("a_sel", head("7 · 攻击三", "选择器不是 0/1：把 1 改成 2，分数翻倍，造出假命中") + f'''
<div class="row">
<div class="card col rise" style="--i:2"><h3 class="h">诚实选择器 [1, 0, 0]</h3>
<p class="tx">B1 的列：解密 {sl["one_hot"][0]["decrypted"]:.4f}，去掉掩码是 {sl["one_hot"][0]["unmasked"]:.4f}，不命中。</p></div>
<div class="cardo col rise" style="--i:3"><h3 class="ho">篡改选择器 [2, 0, 0]</h3>
<p class="tx">同一列：解密 <b>+{sl["doubled"][0]["decrypted"]:.4f}</b>，去掉掩码是 {sl["doubled"][0]["unmasked"]:.4f}，被判为命中。</p></div>
</div>
<div class="row">
<div class="card col rise" style="--i:4"><p class="tx">原理：Enc(s) × M 是线性的。s 放大，取出的记录向量就放大；s 有两个 1，就把两个簇的记录加在一起。B 看不到 s，无从检查。</p></div>
<div class="cardo col rise" style="--i:5"><p class="tx">后果：A 能对任意列造“命中”，拿到命中令牌去申请披露；或者用多个 1 一次探测多个簇。</p></div>
</div>''', "和攻击二一样，根源是 B 在密文上无法检查 A 提供的输入是否合法。选择器应该是 one-hot，查询应该是单位向量，但原始协议对这两点都没有约束。", 6)

# ---------------- hardening round 1
h4 = hd['Q4']; eih = at['ei_hardened']
add("h_round1", head("7 · 加固 · 第 1 轮", "每次查询随机打乱簇的顺序，并做正的仿射变换") + f'''
<p class="fxb rise" style="--i:2">位置 j 上返回 a·⟨q, c_π(j)⟩ + b，　π 每次重新随机，a ∈ [1, 1000]（对数均匀），b ∈ [−1000, 1000]</p>
<div class="row">
<div class="card col rise" style="--i:3"><h3 class="h">诚实的 Q4</h3>
<p class="monos">明文　　 {lst(r1["Q4"],4)}（簇 0,1,2）</p>
<p class="monos">a = {h4["a"]:.2f}，b = {h4["b"]:.2f}，π = {h4["perm"]}</p>
<p class="monos">A 解密　 {lst(h4["masked_decrypted"],2)}（位置 0,1,2）</p>
<p class="tx">a &gt; 0 保序：最大的是位置 {h4["positions"][0]}，B 知道它对应簇 {h4["cluster_of_position"][0]}，和原协议选的一样。A 不再知道簇编号。</p></div>
<div class="cardo col rise" style="--i:4"><h3 class="h">e_i 探测再试一次</h3>
<p class="monos">维 0：看到 {lst(eih[0]["seen"],2)}</p>
<p class="monos">真实 {lst(eih[0]["true"],4)}</p>
<p class="tx">每次的 a、b、π 都不同（这次 a = {eih[0]["a"]:.1f}，b = {eih[0]["b"]:.1f}），拼不起来。</p></div>
</div>
<div class="card rise" style="--i:5"><p class="tx"><b>仍然泄露：</b>排名本身（选簇需要），以及每次 3 个数之间的比例关系。仓库文档还指出：如果打开批量里的“洗牌组”选项，用一个固定锚点查询对齐，大约 d·s/(s−1) 次查询（d 是维数，s 是组大小）就能恢复全部簇心；默认每次查询单独洗牌，可以挡住。</p></div>
''', "a 被乘进明文簇心里，b 作为明文加上，不增加乘法深度。因为 a 大于 0，排序不变，所以协议功能不受影响。数据来自 hardened 字段。锚点攻击的描述来自 docs/QUERIER_HARDENING.md。", 6)

# ---------------- hardening round 2
h1 = hd['Q1']['round2'][0]; nh = at['norm_amp_hardened']; shd = at['selector_hardened']
add("h_round2", head("7 · 加固 · 第 2 轮", "把“输入合法”写成多项式：合法时为 0，不合法时变成大随机数") + f'''
<p class="fxb rise" style="--i:2">z = m(分数 − τ) + Σ r_j·s_j(s_j − 1) + r₀·(Σs_j − 1)² + r_n·(‖q′‖² − 1)，　r 每列重新抽，∈ [−20, 20]</p>
<p class="tx rise" style="--i:3">s_j ∈ {{0,1}} 时 s_j(s_j−1) = 0；恰有一个 1 时 (Σs_j−1)² = 0；A 先补一维 √(1−‖q‖²) 使 ‖q′‖ = 1，诚实时最后一项也是 0。</p>
<div class="g3">
<div class="cardb rise" style="--i:4"><h3 class="h">诚实 Q1</h3><p class="tx">B2 列：期望 {h1["expected"]:.6f}，解密 {h1["decrypted"]:.6f}，命中。额外项全为 0。</p></div>
<div class="cardo rise" style="--i:5"><h3 class="h">放大 λ = 1.3</h3><p class="tx">‖q′‖² − 1 = {nh["outputs"][0]["norm_dev"]:.2f}，乘 r_n = {nh["outputs"][0]["r_norm"]:.2f}。B1 列解密 {nh["outputs"][0]["decrypted"]:.3f}，补齐列 {", ".join(f'{o["decrypted"]:.2f}' for o in nh["outputs"][1:])}。</p></div>
<div class="cardo rise" style="--i:6"><h3 class="h">选择器 [2,0,0]</h3><p class="tx">s(s−1) = 2，(Σs−1)² = 1。5 列解密：{", ".join(f'{o["decrypted"]:.2f}' for o in shd["outputs"])}</p></div>
</div>
<p class="lead rise" style="--i:7">作弊时正负号由随机的 r 决定，二分查找失效；造出的“命中”在披露台的明文复核里也会被拦下。</p>
''', f"这个技巧叫“有效性绑定”：B 不需要看到 A 的输入就能惩罚不合法的输入，因为不合法会让一个以随机系数加权的非零项混进结果。诚实时误差稍大（这次 {abs(h1['err']):.1e}），因为多了几次密文乘法。仓库代码在 hardened.py 的 hardened_column_matching。", 6)

# ---------------- guard & cost
al = W['audit_log_first']
add("h_guard", head("7 · 加固 · 预算与审计", "数学挡不住的，就用次数限制和日志来管") + f'''
<div class="row">
<div class="col">
<div class="card rise" style="--i:2"><h3 class="h">QueryGuard</h3><p class="tx">每个查询方有时间窗内的查询预算（本次设为每窗 1000 次、每次最多 3 个探测），每次发放一次性票据；超出直接拒绝。</p></div>
<div class="card rise" style="--i:3"><h3 class="h">哈希链审计日志（本次 {W["audit_log_entries"]} 条）</h3>
<p class="monos">principal: {al["principal"]}　event: {al["event"]}　decision: {al["decision"]}</p>
<p class="monos">prev: {al["prev"][:16]}…</p>
<p class="monos">hash: {al["hash"][:16]}…</p>
<p class="tx">每条记录包含上一条的哈希，改动任何一条都会让后面的链断掉。</p></div>
</div>
<div class="col">
<div class="cardo rise" style="--i:4"><h3 class="h">加固的代价（仓库实测）</h3>
<p class="tx">1 千条名单、k = 31：15.3 秒 → <b>30.7 秒</b></p>
<p class="tx">4 千条名单、k = 63：30.1 秒 → <b>110.1 秒</b></p>
<p class="tx">输出完全一致；成本主要来自多出的密文乘法和检查项。</p>
<p class="sm">出自 docs/QUERIER_HARDENING.md，20 个查询、每次查前 3 个簇。</p></div>
</div></div>''', "预算是兜底：即使攻击还能一点点地提取信息，次数限制决定了能提取多少。仓库文档明确说，1000 次每天的默认预算足够在一天内完成锚点攻击（如果打开了洗牌组），这也是默认不打开洗牌组的原因。", 6)

# ---------------- divider reflect
add("div_reflect", '''<p class="deb rise" style="--i:0">8 · 反思</p>
<h2 class="dt rise" style="--i:1">这个方案的问题在哪里，该往哪里改</h2>
<p class="dtx rise" style="--i:2">小例子里看到的每一个现象，在大规模合成数据上都更明显。</p>''',
"这一部分把前面零散出现的问题收拢起来，并说明为什么讨论的方向是“先改打分，再改候选选择，最后才是加密方式”。", None, "dark")

# ---------------- problems
add("r_problems", head("8 · 反思", "四类问题，每类都有本例的证据和大规模的数字") + f'''
<div class="g2">
<div class="cardo rise" style="--i:2"><h3 class="ho">打分</h3><p class="tx">名字余弦地板约 0.55，生日必须全等。本例：Q2 同一人只有 {sc["Q2-B0"]["total"]:.3f}。大规模：AUC 0.855（4 千）/ 0.835（1 万）；要 99% 召回，100% 的无关查询都得人工复核。</p></div>
<div class="cardo rise" style="--i:3"><h3 class="ho">候选选择（召回上限）</h3><p class="tx">本例：Q4 因选错簇而漏。大规模：查前 3 簇漏 10.8% ~ 17.1%；1 万条时 100 个簇、最大簇 420 条。</p></div>
<div class="cardo rise" style="--i:4"><h3 class="ho">泄露</h3><p class="tx">原始第 1 轮泄露簇心；第 2 轮可被放大和篡改。加固后仍泄露排名。另有一处：B 发给 A 的标准化均值本身会泄露生日（下一页）。</p></div>
<div class="cardo rise" style="--i:5"><h3 class="ho">成本</h3><p class="tx">公开上下文 35 MB；本例一次查询：上行两个查询密文各约 330 KB，第 1 轮回传约 705 KB，第 2 轮 5 个结果各约 131 KB。单属性 1 万条：CKKS 169.8 秒，对照的 PSI 融合过滤 7.7 秒。加固再翻 2 ~ 4 倍。</p></div>
</div>
<p class="sm rise" style="--i:6">大规模数字出自 compare-tracks 分支 docs/TRACK_COMPARISON.md（合成数据）与 docs/QUERIER_HARDENING.md。</p>
''', "打分和候选选择是两条路（CKKS 和 PSI）共同的问题，不是协议选择的问题；泄露和成本是 CKKS 这条路特有的。所以改进顺序是：先在明文里把打分和候选选择做好，再决定用什么密码学把它包起来。", 7)

# ---------------- scaler leak
sl2 = W['scaler_leak']
add("r_scaler", head("8 · 反思 · 本次准备时发现", "标准化用的均值 μ，本身就是一个“生日在不在名单上”的查询器") + f'''
<div class="row">
<div class="col">
<p class="tx rise" style="--i:2">μ 的第 200 ~ 455 维是 8 条记录生日向量（已乘 √0.3）的平均。某个桶里没人，均值就是 0。</p>
<div class="cardb rise" style="--i:3"><h3 class="h">名单上有的日期 1968-11-30</h3><p class="mono">桶 {sl2["in_list"][0]["bucket"]}：μ = {sl2["in_list"][0]["mean"]}</p><p class="mono">桶 {sl2["in_list"][1]["bucket"]}：μ = {sl2["in_list"][1]["mean"]}</p><p class="tx">= √0.3 × (1/√2) / 8，正好一个人。</p></div>
<div class="card rise" style="--i:4"><h3 class="h">名单上没有的日期 1968-12-01</h3><p class="mono">桶 {sl2["not_in_list"][0]["bucket"]}：μ = {sl2["not_in_list"][0]["mean"]}</p><p class="mono">桶 {sl2["not_in_list"][1]["bucket"]}：μ = {sl2["not_in_list"][1]["mean"]}</p></div>
</div>
<div class="col">
<div class="cardo rise" style="--i:5"><p class="tx">A 不用发任何查询，拿到 μ 就能离线检查任意日期：两个桶都非零，这个日期就可能在名单上。本例 256 个生日维里只有 {sl2["nonzero_dob_mean_slots"]} 个非零。</p></div>
<div class="card rise" style="--i:6"><p class="tx">名单很大时几乎所有桶都非零，这个“是否”的信号会变弱；但均值仍然给出每个桶里大约有多少人。</p></div>
<div class="card rise" style="--i:7"><p class="tx">可能的改法：生日维不做标准化；或者不把 μ、σ 交给 A，改为在密文里做平移（⟨q−μ, c⟩ = ⟨q, c⟩ − ⟨μ, c⟩，后一项 B 自己能算）。</p></div>
</div></div>''', "这一点仓库文档里没有提到，是这次做教学运行时发现的，建议核实后作为一个问题记录。0.048412 = 0.387298 / 8：第二块桶 215 在分簇向量里的下标是 200 + 215 = 415。最后一条改法只是思路，没有实现和测试。", 7)

# ---------------- PR #3
tw = W['threeway_toy']
add("r_pr3", head("8 · 反思 · 未合并", "PR #3 的三方输出：让结果不只落在 A 手里") + f'''
<div class="cardo rise" style="--i:2"><p class="tx"><b>状态：PR #3 尚未合并，是参考实现。本课没有运行它的代码，</b>下面只是用本例的数做了一遍算术。</p></div>
<div class="row">
<div class="col">
<p class="tx rise" style="--i:3">问题：原协议里只有 A 能解密，命中与否只有 A 知道，B 和监管方只能相信 A。</p>
<p class="fx rise" style="--i:4">① B 在返回前给 y = m(分数 − τ) 加一个很大的随机数 r</p>
<p class="fx rise" style="--i:5">② A 解密得到 a = y + r，看不出 y</p>
<p class="fx rise" style="--i:6">③ 双方用混淆电路比较 a − r ≥ 0，结果可以交给第三方</p>
<p class="fx rise" style="--i:7">④ 再加一个消息认证码 c = α·y + β，防 A 改数</p>
</div>
<div class="col">
<div class="card rise" style="--i:8"><h3 class="h">用 Q1 / B2 的数（取 m = 1）</h3><p class="mono">y = {tw["y"]}</p><p class="mono">r = {tw["r_example"]}</p><p class="mono">a = y + r = {tw["a"]}</p></div>
<div class="card rise" style="--i:9"><p class="tx">PR 里手写了混淆电路（free-XOR、half-gates）和不经意传输扩展（IKNP + KOS）。仓库报告的成本：1 千 × 32 用 45.7 秒、488 MB。</p></div>
</div></div>''', "这里取 m 等于 1，所以 y 就是 分数减阈值 = 0.139954，只是为了演示加法掩蔽。PR 3 的具体电路和协议细节请看该分支，本课不展开，也没有执行它。", 7)

# ---------------- rethink
add("r_rethink", head("8 · 反思", "改进方向：先找候选，再精细打分；先明文，后密码学") + f'''
<div class="row">
<div class="cardb col rise" style="--i:2"><h3 class="h">① 两步走</h3><p class="tx">先用很多“精确键”找出几十个候选：名字的 LSH 分段、音近键、容错的生日键（年 ±1、月日互换）。再只对候选精细打分。合成数据上，PSI + 名字分段键 25×2 + 生日键：漏 0.13%（4 千）/ 0.33%（1 万），每次只比 51 / 123 条。</p></div>
<div class="cardb col rise" style="--i:3"><h3 class="h">② 成熟的协议积木</h3><p class="tx">候选这一步用不平衡 PSI 或关键字 PIR（名单方大、查询方小）；打分这一步用成熟的两方计算框架（如 EMP、MP-SPDZ），不手写。</p></div>
</div>
<div class="row">
<div class="card col rise" style="--i:4"><h3 class="h">③ 先做明文引擎</h3><p class="tx">先在明文里达标：100 万规模候选召回 ≥ 99%，灰区小到人工复核得过来，用真实测试数据（例如制裁名单别名）校准。</p></div>
<div class="card col rise" style="--i:5"><h3 class="h">④ 问责层保留</h3><p class="tx">授权、透明日志、命中令牌、披露台与具体密码学无关，换掉底层后照样用。</p></div>
<div class="cardo col rise" style="--i:6"><h3 class="h">⑤ 信任假设要先定</h3><p class="tx">纯密码学，还是可信执行环境（TEE）？这决定了整个架构，需要业务方拍板。</p></div>
</div>''', "这些方向来自之前的讨论和 TRACK_COMPARISON.md 的建议：CKKS 这条路冻结为参考实现，PR 3 不合并。数字 0.13% 和 0.33% 是合成数据上的候选漏失率。", 7)

# ---------------- check 3
qa = [
 ("原始协议第 1 轮，A 用什么查询能读出簇心的第 i 维？为什么加固后不行？", "用单位向量 e_i。加固后每次查询的位置被随机打乱，数值被 a·x + b 变换，a、b、π 每次都换，拼不出坐标。"),
 ("放大攻击里，随机掩码 m 为什么挡不住？", "m > 0 只改大小不改正负号，而二分查找只需要正负号。"),
 ("有效性绑定项为什么对诚实用户没有影响？", "选择器是 0/1 且只有一个 1、查询补齐到单位长度时，三类检查项都恰好为 0。"),
 ("Q2 和 Q4 都是漏报，哪个能靠“多查几个簇”救回来？", "只有 Q4。Q2 是选对了簇但分数不够，问题在打分。"),
]
blocks = "".join(f'<div class="card"><h3 class="h">{i+1}. {e(q)}</h3><p class="tx fragment">答：{e(a)}</p></div>' for i,(q,a) in enumerate(qa))
add("check3", head("自测 · 3", "攻击和问题，能讲清楚原因吗？") + f'<div class="g2">{blocks}</div>',
"点击依次显示答案。第四题最能检验是否理解了“打分”和“候选选择”是两个独立的问题。", 7, "alt")

# ---------------- recap
q1r2 = lg["Q1"]["round2"][0]
steps = [
 ("规范化", "“Wladimir Petrow” → “wladimir petrow”"),
 ("三元组", f"13 个，与 B2 共享 11 个，J = {W['jaccard']['Q1-B2']['j']:.3f}"),
 ("MinHash", f"50 个最小值 → 名字余弦 {sc['Q1-B2']['name']:.4f}"),
 ("生日", "30.11.1968 → 1968-11-30 → 桶 95、215，与 B2 相同"),
 ("拼接", f"306 维单位向量；明文总分 {sc['Q1-B2']['total']:.6f}"),
 ("第 1 轮", f"解密 {lst(lg['Q1']['round1_decrypted'],3)} → 簇 1"),
 ("第 2 轮", f"B2 列 m = {q1r2['m']:.3f}：解密 {q1r2['decrypted']:.6f} &gt; 0"),
 ("命中之后", f"令牌 → B2 → 明文复核 {W['token_Q1']['plaintext_recheck_score']:.6f} ≥ 0.8"),
]
rows = "".join(f'<div class="rowc slidel" style="--i:{i}"><p class="tag" style="width:150px">{e(a)}</p><p class="tx">{b}</p></div>' for i,(a,b) in enumerate(steps))
add("recap", head("总结", "一句话版本：Q1 从输入到命中的 8 步") + f'<div class="stack">{rows}</div>' +
 P("每一步都在前面讲过，数字也都一样。能把这张图从头讲到尾，就真的懂了。", "lead", 9),
"这张是全片的浓缩。建议自己对着它从头讲一遍：每一步用了什么数学，产生了什么数，B 看到了什么，A 看到了什么。", 7)

# ---------------- code
add("rerun", head("自己动手", "所有数字都能重跑出来") + f'''
<div class="row">
<div class="col">
<p class="tx rise" style="--i:2">仓库 Dickying5/private-fuzzy-matching-core，分支 <b>teaching-walkthrough</b>，目录 scripts/teaching/：</p>
<p class="fx rise" style="--i:3">toy_ckks.py　手写玩具 CKKS（N = 8，不安全）</p>
<p class="fx rise" style="--i:4">walkthrough.py　用仓库代码 + TenSEAL 跑完整流程</p>
<p class="fx rise" style="--i:5">deckgen/　从两份 JSON 生成这套幻灯片</p>
<p class="tx rise" style="--i:6">依赖：tenseal、numpy、scikit-learn、scipy、pandas、anyascii。walkthrough.py 约 12 秒跑完。</p>
</div>
<div class="col">
<div class="card rise" style="--i:7"><h3 class="h">动手题</h3><p class="tx">① 把 Q2 的生日改错一天，重跑，看分数变成多少。<br>② 把 k 从 3 改成 1，Q4 还会漏吗？<br>③ 把名字相似度换成“相等比例”，再看 28 对名单内余弦的范围。<br>④ 在玩具 CKKS 里把 Δ 改成 2¹⁶，解密误差会怎样？</p></div>
<div class="card rise" style="--i:8"><h3 class="h">简化之处</h3><p class="tx">玩具 CKKS 用 2 的幂作模数、按位分解做密钥切换；协议只演示了单查询路径，批量和多通道没有展开；问责层的签名与日志、PR #3 的电路没有运行。</p></div>
</div></div>''', "动手题的答案都可以通过改一两行脚本得到。第 1 题答案：生日项变 0，Q2 分数变成 0.7 × 0.605 ≈ 0.42。第 2 题：k = 1 时所有记录在一个簇里，Q4 不会因选簇而漏。", 7)
