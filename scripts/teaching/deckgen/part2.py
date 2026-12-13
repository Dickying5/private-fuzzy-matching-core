from common import *
SL = []
def add(sid, body, notes, stage=None, cls="", trans="fade"):
    SL.append((sid, sec(sid, body, notes, stage, cls, trans)))
db = W['db']; qs = W['queries']; off = W['offline']; r1 = W['round1_plain']

# ---------------- why cluster
add("whycluster", head("4 · 离线分簇", "为什么要分簇：不想对每条记录都做一次密文运算") + f'''
<div class="row">
<div class="card col rise" style="--i:2"><h3 class="h">直接比</h3><p class="tx">每条记录做一次密文内积：n 次。名单 1 万人就是 1 万次。</p><p class="big">n</p></div>
<div class="cardb col rise" style="--i:3"><h3 class="h">先分簇</h3><p class="tx">第 1 轮和 k 个簇心比，选最近的簇；第 2 轮只扫这个簇的 max_size 列。</p><p class="big">k + max_size</p></div>
</div>
<div class="row">
<div class="card col rise" style="--i:4"><p class="tx">本例 n = 8，k = {len(off["sizes"])}，簇大小 {off["sizes"]}，max_size = {off["max_size"]}：3 + 5 = 8，<b>小例子里没有省</b>，只是为了把流程走一遍。仓库默认 k ≈ √n。</p></div>
<div class="cardo col rise" style="--i:5"><p class="tx">代价：真身如果不在最近的簇里，就再也看不到它。这是召回率的硬上限（第 6 部分 Q4 会撞上）。</p></div>
</div>''', "分簇是纯性能优化，和隐私无关。k 加 max_size 远小于 n 的前提是簇大小比较均匀；簇不均匀时 max_size 会很大，而且因为每次都要扫满 max_size 列（防止泄露簇大小），最大的那个簇决定了成本。", 3)

# ---------------- standardize
add("standardize", head("4 · 离线分簇", "标准化：减掉每一维的均值，名字向量的“正数偏置”就没了") + f'''
<p class="fxb rise" style="--i:2">z_i = (x_i − μ_i) / σ_i　　μ、σ 由 B 用自己 8 条记录的 456 维分簇向量算出（StandardScaler）</p>
<div class="row">
<div class="col rise" style="--i:3">
{table(["", "第1维","第2维","第3维","第4维","第5维","第6维"], [
 ["μ（前 6 维）"]+[f(v,2) for v in off["scaler_mean_first6"]],
 ["σ（前 6 维）"]+[f(v,2) for v in off["scaler_scale_first6"]],
 ["B2 原始"]+[f(v,3) for v in off["b2_cluster_first6"]],
 [("B2 标准化","hb")]+[(f(v,3),"hb") for v in off["b2_std_first6"]],
 [("Q1 标准化","hl")]+[(f(v,3),"hl") for v in off["q1_std_first6"]],
], "tb", ["22%"]+["13%"]*6)}
</div></div>
<div class="row">
<div class="card col rise" style="--i:4"><p class="tx">原始坐标全是正数；标准化后有正有负，B2 和 Q1 的符号模式几乎一样（−, +, +, −, +, +）。这正好去掉了上一部分说的“地板”。</p></div>
<div class="cardo col rise" style="--i:5"><p class="tx">A 也必须用同样的 μ、σ 处理查询，所以 <b>B 要把 μ 和 σ 发给 A</b>。这一步会泄露信息，第 7 部分再说。</p></div>
</div>''', "标准化只用在分簇向量上（第 1 轮），不用在最终打分的匹配向量上。表里的 μ 和 σ 只显示两位小数，B2 原始值乘以 1 再减 μ 除 σ 就得到标准化值。Q1 标准化值是 A 用 B 给的 μ、σ 算的，和 B2 的值很接近，因为两个人的三元组大部分相同、生日完全相同。", 3)

# ---------------- kmeans
asg = off['assignments']
rows=[]
for ci in range(len(off['sizes'])):
    mem=[k for k,v in asg.items() if v==ci]
    rows.append([f"簇 {ci}", " ".join(mem), ", ".join(e(d['name']) for d in db if d['id'] in mem)])
add("kmeans", head("4 · 离线分簇", "余弦 K-Means：在单位球面上做 K-Means") + f'''
<div class="row">
<div class="col">
<p class="tx rise" style="--i:2">输入：8 条标准化后的 456 维向量。k = 3，random_state = 42，最多 20 轮。</p>
<p class="fx rise" style="--i:3">① 随机选 3 条记录，归一化，作初始簇心</p>
<p class="fx rise" style="--i:4">② 每条记录归到余弦最大的簇心</p>
<p class="fx rise" style="--i:5">③ 簇心 = 成员均值，再归一化到单位长度</p>
<p class="fx rise" style="--i:6">④ 重复 ②③，簇心不再变化就停</p>
<p class="sm rise" style="--i:7">和普通 K-Means 的区别只在“距离”换成余弦、簇心每轮投影回单位球面（仓库 run_cosine_kmeans）。</p>
</div>
<div class="col rise" style="--i:8">
{table(["簇","成员","姓名"], rows, "tz", ["16%","24%","60%"])}
<div class="cardo"><p class="tx">只有 8 个点、456 维，分簇谈不上有语义：B0、B1 两个 Rashid 被分开，B7 和两个 Petrov 在一起。真实名单大得多，但“相似的人不一定同簇”这个风险一直在。</p></div>
<p class="tx">簇心都是单位向量（范数 {", ".join(f(v,3) for v in off["centroid_norms"])}）。</p>
</div></div>''', "第 1 轮比较的是查询和簇心的内积。因为簇心是单位向量、查询向量对每个簇心都一样，按内积排序就等于按余弦排序。分簇结果来自一次真实运行，固定随机种子 42。", 3)

# ---------------- layout
lay = off['layout']
cells=[]
for ci,row in enumerate(lay):
    for c,rid in enumerate(row):
        if rid: cells.append(f'<div class="cardb pop" style="--i:{ci*5+c}"><p class="mono">{rid}</p><p class="sm">{e([d["name"] for d in db if d["id"]==rid][0])}</p></div>')
        else: cells.append(f'<div class="card pop" style="--i:{ci*5+c}"><p class="mono">补齐</p><p class="sm">全零向量</p></div>')
add("layout", head("4 · 离线分簇", "按簇排成矩阵 k × max_size × 306，短的簇用全零列补齐") + f'''
<div class="row">
<div class="col2">
<div class="rowc"><p class="tx" style="width:120px">　</p>{"".join(f'<p class="tx" style="width:230px">第 {c} 列</p>' for c in range(5))}</div>
{"".join(f'<div class="rowc"><p class="tx" style="width:120px">簇 {ci}</p>' + "".join(f'<div style="width:230px">{cells[ci*5+c]}</div>' for c in range(5)) + '</div>' for ci in range(3))}
</div></div>
<div class="row">
<div class="card col rise" style="--i:16"><p class="tx">每一格里放的是那条记录的 306 维<b>匹配向量</b>（不是分簇向量）。第 2 轮“取某一列”就是取出 3 个簇在这一列上的 3 条记录。</p></div>
<div class="card col rise" style="--i:17"><p class="tx">为什么补齐：第 2 轮总是扫满 5 列，B 的计算量不随选中的簇变化；全零列的分数是 0，掩码后是负数，永远不会命中。</p></div>
</div>''', "矩阵的形状是 3 个簇乘 5 列乘 306 维。补齐的全零向量和任何查询的内积都是 0，0 减阈值再乘掩码一定是负数，所以对结果没有影响，只是让每次查询的计算形状完全一样。", 3)

# ---------------- CKKS: what we need
def flow(items, start):
    out=[]
    for k,(t,cls) in enumerate(items):
        if k: out.append(f'<p class="sm pop" style="--i:{start+2*k-1}">→</p>')
        out.append(f'<p class="{cls} pop" style="--i:{start+2*k}">{t}</p>')
    return '<div class="chips" style="align-items:center">' + "".join(out) + '</div>'
add("ck_need", head("5 · CKKS", "需要一种能在密文上算内积的加密") + f'''
<p class="tx rise" style="--i:2">B 要算的东西全是“加法、乘法、把向量各分量加起来”。CKKS 正好提供这三件事，代价是结果带一点点误差（本例约 10⁻⁵）。</p>
{flow([("实数向量 z","chip"),("编码","chipb"),("多项式 m(X)","chip"),("加密","chipb"),("两个大系数多项式 (c₀, c₁)","chip"),("加 / 乘 / 旋转","chipon"),("解密","chipb"),("m′(X)","chip"),("解码","chipb"),("z′ ≈ 结果","chip")],3)}
<div class="row">
<div class="card col rise" style="--i:23"><h3 class="h">接下来先用玩具参数</h3><p class="tx">N = 8（4 个槽），Δ = 2²⁴，模数 q = 2⁷⁸。数字小到能全部摊开看。完全不安全，只为看清每一步。</p></div>
<div class="card col rise" style="--i:24"><h3 class="h">最后换成真实参数</h3><p class="tx">TenSEAL：N = 8192（4096 个槽），模数链 60+40+40+60 位，Δ = 2⁴⁰，约 128 位安全。</p></div>
</div>''', "CKKS 是近似同态加密：它把实数向量当作带误差的定点数处理。玩具实现在 scripts/teaching/toy_ckks.py，用 Python 大整数手写，参数故意取得极小。它和 SEAL 的实现方式在两处不同（模数用 2 的幂而不是 RNS 素数，密钥切换用按位分解而不是特殊素数），最后一页会说明。", 4)

# ---------------- ring
xc = T['encode']['x_coeffs']
N = len(xc)
xX = [-xc[-1]] + xc[:-1]
row1 = "".join(f'<p class="chip pop" style="--i:{i}">{v}</p>' for i,v in enumerate(xc))
row2 = "".join((f'<p class="chipon">{v}</p>' if i==0 else f'<p class="chip">{v}</p>') for i,v in enumerate(xX))
add("ck_ring", head("5 · CKKS", "舞台：多项式环 R_q = Z_q[X] / (X^N + 1)") + f'''
<div class="row">
<div class="col">
<p class="tx rise" style="--i:2">元素是次数小于 N 的整数系数多项式，系数模 q。用 C++ 的话说：就是一个长度 N 的整数数组。</p>
<p class="fxb rise" style="--i:3">乘法 = 普通多项式乘法，再把 X^N 换成 −1</p>
<p class="tx rise" style="--i:4">所以“乘以 X”= 数组右移一位，挤出去的最后一个系数<b>变号</b>后回到第 0 位（负循环）。</p>
</div>
<div class="col rise" style="--i:5">
<div class="card"><h3 class="h">为什么偏偏是 X^N + 1</h3><p class="tx">N 是 2 的幂时，X^N + 1 的 N 个根正好是全部“2N 次本原单位根”ξ, ξ³, …, ξ^(2N−1)，ξ = e^(iπ/N)。下一页的编码就靠这些根。</p></div>
</div></div>
<p class="sm rise" style="--i:6">玩具例子 N = 8，x(X) 的 8 个系数：</p>
<div class="chips">{row1}</div>
<p class="sm fragment">乘以 X 之后：</p>
<div class="chips fragment">{row2}</div>
<p class="tx fragment">原来第 7 位的 {xc[-1]} 移到第 0 位成了 {xX[0]}，其余整体右移一位。</p>
''', "这个环是 RLWE 加密的舞台，也是 CKKS 编码的舞台。负循环卷积是它唯一和普通多项式不同的地方：X^N 等于负一。点击三次看乘以 X 的效果。这 8 个系数就是下一页向量 [0.5, 0.3, 0.7, 0.4] 编码出来的多项式。", 4)

# ---------------- roots / encode
enc = T['encode']; roots = enc['roots']
pts=[]
for ex in range(1,16,2):
    ang = math.pi*ex/8
    pts.append((ex, 200+160*math.cos(ang), 200-160*math.sin(ang)))
slot_ex = [1,5,9,13]
circ = ''.join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{14 if ex in slot_ex else 9}" fill="{"#1F5FB8" if ex in slot_ex else "#9A9184"}"/>' for ex,x,y in pts)
svg = f'<svg width="400" height="400" viewBox="0 0 400 400" aria-label="单位圆上的 8 个 16 次本原单位根，4 个用作槽"><circle cx="200" cy="200" r="160" fill="none" stroke="#C8BFAE" stroke-width="3"/><line x1="20" y1="200" x2="380" y2="200" stroke="#D8CFBD" stroke-width="2"/><line x1="200" y1="20" x2="200" y2="380" stroke="#D8CFBD" stroke-width="2"/>{circ}</svg>'
labs=''
for ex,x,y in pts:
    lx = x + (24 if x>=200 else -84); ly = y + (-16 if y<200 else -16)
    col = "#1F5FB8" if ex in slot_ex else "#5E6672"
    labs += f'<p class="sm" style="position:absolute;left:{lx:.0f}px;top:{ly:.0f}px;width:60px;color:{col}">ξ{"" if ex==1 else "<sup></sup>"}{ex if ex!=1 else ""}</p>'
labs = ''
for ex,x,y in pts:
    lx = x + (22 if x>=200 else -78); ly = y - 18
    col = "#1F5FB8" if ex in slot_ex else "#5E6672"
    labs += f'<p class="sm" style="position:absolute;left:{lx:.0f}px;top:{ly:.0f}px;width:60px;color:{col}">ξ^{ex}</p>'
add("ck_encode", head("5 · CKKS", "编码：让多项式在 4 个单位根上的取值等于 4 个数") + f'''
<div class="row">
<div class="rise" style="--i:2;position:relative;width:420px;height:400px">{svg}{labs}</div>
<div class="col">
<p class="fxb rise" style="--i:3">找实系数 m(X)，使 m(ξ^(5^j)) = Δ·z_j，j = 0..3，再取整</p>
<p class="tx rise" style="--i:4">槽用的根是 ξ¹, ξ⁵, ξ⁹, ξ¹³（指数是 5^j mod 16），蓝点；另外 4 个灰点是它们的共轭，实系数多项式在那里的值自动是共轭，不占自由度。所以 N = 8 只有 4 个槽。</p>
<p class="mono rise" style="--i:5">z = {enc["x"]}，Δ = 2²⁴</p>
<p class="mono rise" style="--i:6">系数 ≈ [{enc["x_coeffs_unrounded"][0]:.1f}, {enc["x_coeffs_unrounded"][1]:.1f}, …] → 取整</p>
<p class="mono rise" style="--i:7">= {ints(enc["x_coeffs"])}</p>
<p class="tx rise" style="--i:8">常数项 {enc["x_coeffs_unrounded"][0]:.1f} / 2²⁴ = {enc["x_coeffs_unrounded"][0]/2**24:.3f}，正好是 4 个数的平均。解码只差取整误差：{", ".join(f"{abs(v):.1e}" for v in enc["x_rounding_error"])}。</p>
</div></div>''', "编码就是一个复数线性方程组：未知数是 N 个实系数，方程是多项式在 N/2 个单位根处的取值（共轭根自动满足）。这正是离散傅里叶变换的一个变体，所以实现里用类 FFT 算法。乘以 Δ 再取整，相当于把实数变成定点数，Δ 越大精度越高。", 4)

# ---------------- homomorphism property
add("ck_slots", head("5 · CKKS", "关键性质：多项式相乘 = 槽位逐个相乘；换元 X→X⁵ = 槽位旋转") + f'''
<div class="row">
<div class="card col rise" style="--i:2"><h3 class="hb">为什么乘法逐槽</h3>
<p class="tx">在根 ξ 处求值是环同态：(m₁·m₂)(ξ) = m₁(ξ)·m₂(ξ)。而 ξ^N = −1，所以“把 X^N 换成 −1”不改变在 ξ 处的值。</p>
<p class="mono">x = {enc["x"]}</p><p class="mono">y = {enc["y"]}</p>
<p class="mono">x·y 解码 = {lst(enc["product_decoded"],6)}</p>
<p class="mono">逐槽乘积 = {lst(enc["slotwise_product"],3)}</p></div>
<div class="card col rise" style="--i:3"><h3 class="hb">为什么 X→X⁵ 是旋转</h3>
<p class="tx">m(X⁵) 在 ξ^(5^j) 处的值 = m(ξ^(5^(j+1)))，也就是第 j+1 个槽原来的值。槽号整体前移一位。</p>
<p class="mono">x 解码 = {enc["x"]}</p>
<p class="mono">x(X⁵) 解码 = {lst(enc["x_rot5_decoded"],6)}</p>
<p class="tx">整体左移一位：0.5 从第 0 位转到了第 3 位。</p></div>
</div>
<p class="lead rise" style="--i:4">内积 = 先逐槽乘，再把所有槽加起来。逐槽乘有了，“加起来”要靠旋转，后面会用到。</p>
''', "这一页把代数结构和我们要的运算对上了：逐槽乘法来自求值同态；旋转来自 Galois 自同构 X 映到 X^5，因为 5 生成了模 2N 的乘法群里槽指数那一半。两行数字都是玩具实现真实算出来的，误差在 1e-7 量级，是编码取整造成的。", 4)

# ---------------- RLWE keys
k = T['keys']
add("ck_keys", head("5 · CKKS", "密钥：RLWE，“带噪声的线性方程”在多项式环上的版本") + f'''
<div class="row">
<div class="col">
<p class="fx rise" style="--i:2">私钥 s：系数只取 −1, 0, 1 的小多项式</p>
<p class="mono rise" style="--i:3">s = {ints(k["secret"])}　即 X² + X⁴ − X⁶ − X⁷</p>
<p class="fx rise" style="--i:4">公钥 (b, a)：a 在 R_q 里均匀随机，e 是小噪声（σ = 3.2）</p>
<p class="fxb rise" style="--i:5">b = −a·s + e　(mod q)</p>
<p class="mono rise" style="--i:6">a₀ = {k["pk_a"][0]}<br>b₀ = {k["pk_b"][0]}</p>
<p class="mono rise" style="--i:7">验算 b + a·s = {ints(k["check_b_plus_a_s"])} = e</p>
</div>
<div class="col">
<div class="card rise" style="--i:8"><h3 class="h">为什么安全</h3><p class="tx">没有 e，从 (a, b) 解 s 只是解线性方程组。加了小噪声 e 再取模，几何结构被模运算打碎，目前没有已知高效算法（RLWE 假设，格密码）。</p></div>
<div class="card rise" style="--i:9"><h3 class="h">直觉</h3><p class="tx">b 看起来和随机数一样；只有知道 s 的人，算 b + a·s 才会突然得到一个很小的东西。解密就靠这个“突然变小”。</p></div>
</div></div>''', "a 和 b 的系数在 2 的 78 次方量级，看起来完全随机；而 b 加 a 乘 s 却等于 8 个小整数 2, 0, −5, 9, 1, −3, 6, −2，这就是噪声 e。玩具里 N 只有 8，用格基约化可以瞬间破解，真实参数 N = 8192 才有安全性。", 4)

# ---------------- encrypt / decrypt
c = T['encrypt']
add("ck_encdec", head("5 · CKKS", "加密与解密：消掉 a·s，只剩消息加小噪声") + f'''
<div class="row">
<div class="col">
<p class="fx rise" style="--i:2">加密：取小随机 v、e₀、e₁<br>c₀ = b·v + e₀ + m　　c₁ = a·v + e₁</p>
<p class="fxb fragment">解密：c₀ + c₁·s<br>= (−a·s + e)·v + e₀ + m + a·v·s + e₁·s<br>= m + (e·v + e₀ + e₁·s)</p>
<p class="tx fragment">a·v·s 两项正好抵消。括号里全是小多项式的乘积和，仍然很小，这就是噪声。</p>
</div>
<div class="col">
<div class="card rise" style="--i:3"><h3 class="h">真实数值（消息 = 上一页的 x）</h3>
<p class="mono">c₀ 第 0 位 = {c["c0"][0]}</p>
<p class="mono">c₁ 第 0 位 = {c["c1"][0]}</p></div>
<div class="cardb fragment"><p class="mono">解密多项式 {ints(c["decrypted_poly"][:4])}…</p>
<p class="mono">原消息　　 {ints(c["message_poly"][:4])}…</p>
<p class="mono">噪声 = {ints(c["noise_poly"])}</p></div>
<div class="cardb fragment"><p class="mono">解码 = {lst(c["decoded"],7)}</p><p class="tx">误差约 {max(abs(v) for v in c["decode_error"]):.1e}：噪声最大 {max(abs(v) for v in c["noise_poly"])}，除以 Δ = 16,777,216 后就很小了。</p></div>
</div></div>''', "点击依次显示解密推导和真实数值。核心只有一行代数：a·v·s 在 c0 和 c1·s 里各出现一次，符号相反。CKKS 不去掉噪声，而是把噪声当作数值误差的一部分，只要噪声远小于 Δ，解码后误差就很小。这里噪声最大 18，Δ 约一千六百万，所以误差约 1e-6。", 4)

# ---------------- add & multiply & rescale
ad = T['add']; mp = T['mul_plain']
add("ck_ops", head("5 · CKKS", "加法、明文乘法和重缩放：每一步噪声怎么变") + f'''
<div class="row">
<div class="card col rise" style="--i:2"><h3 class="hb">密文 + 密文</h3><p class="tx">(c₀+c₀′, c₁+c₁′)，噪声相加。</p>
<p class="mono">x + y 解码 = {lst(ad["decoded"],6)}</p>
<p class="mono">精确值 = {lst(ad["exact"],2)}</p>
<p class="tx">噪声最大值 18 → {T["noise_summary"]["after_add"]}</p></div>
<div class="card col rise" style="--i:3"><h3 class="hb">密文 × 明文</h3><p class="tx">两个分量都乘编码后的 y。结果的缩放因子变成 Δ² = 2⁴⁸。</p>
<p class="mono">噪声最大 {abs(mp["noise_before_rescale"][0]):,}</p>
<p class="tx">看着大，但相对 2⁴⁸ 只有 {abs(mp["noise_before_rescale"][0])/2**48:.1e}。</p></div>
<div class="cardb col rise" style="--i:4"><h3 class="hb">重缩放 rescale</h3><p class="tx">所有系数除以 Δ，模数从 2⁷⁸ 降到 2⁵⁴，缩放因子回到 Δ。</p>
<p class="mono">解码 = {lst(mp["decoded_after_rescale"],8)}</p>
<p class="tx">误差最大 {max(abs(v) for v in mp["error_after_rescale"]):.1e}</p></div>
</div>
<div class="cardo rise" style="--i:5"><p class="tx"><b>层数预算。</b>模数链 2³⁰ → 2⁵⁴ → 2⁷⁸：每做一次乘法就要 rescale 一次，用掉一层。玩具能做 2 次乘法，TenSEAL 的 60+40+40+60 中间两个 40 位素数也正好给 2 层。第 2 轮“选择器 × 矩阵，再 × 查询”恰好用满 2 层。</p></div>
''', "如果乘法之后不 rescale，缩放因子会变成 Δ 的平方、立方，很快超过模数 q，解密就会溢出。rescale 把缩放因子拉回 Δ，代价是模数变小，噪声余量变少。所以乘法深度由模数链的层数决定，这是设计 CKKS 电路时最重要的预算。", 4)

# ---------------- rotation & key switching
add("ck_rot", head("5 · CKKS", "密文旋转：换元之后要“换钥匙”") + f'''
<div class="row">
<div class="col">
<p class="tx rise" style="--i:2">对密文的两个分量都做 X → X⁵：</p>
<p class="fx rise" style="--i:3">c₀(X⁵) + c₁(X⁵)·s(X⁵) = m(X⁵) + 噪声</p>
<p class="tx rise" style="--i:4">消息确实旋转了，但现在要用 <b>s(X⁵)</b> 才能解密，而 A 只有 s。</p>
<p class="fxb rise" style="--i:5">密钥切换：B 用 A 事先给的“Galois 密钥”（用 s 加密的 s(X⁵) 的若干片段），把 c₁(X⁵)·s(X⁵) 这一项重新表达成 s 下的密文。</p>
</div>
<div class="col">
<div class="card rise" style="--i:6"><h3 class="h">玩具做法</h3><p class="tx">把 c₁(X⁵) 按 2⁴ 进制拆成小数字，每一位乘对应的密钥片段再相加，噪声保持小。玩具里重线性化密钥有 {T["keys"]["relin_key_parts"]} 片，Galois 密钥 {T["keys"]["galois_key_parts"]} 片。</p></div>
<div class="card rise" style="--i:7"><h3 class="h">SEAL 的做法</h3><p class="tx">不按位拆，而是多带一个“特殊素数”做模数提升。思路相同：用公开的辅助密钥换钥匙，并且只带进少量噪声。</p></div>
<div class="cardo rise" style="--i:8"><p class="tx">密文 × 密文也会遇到同样的问题（结果带 s² 项），用“重线性化密钥”换掉，原理一样。</p></div>
</div></div>''', "旋转本身只是对多项式做换元，任何人都能做；麻烦在于换元后的密文对应的密钥也被换元了。密钥切换是 RLWE 方案里最常用的技巧：给计算方一份“用 s 加密的另一把钥匙”，让它在密文域里完成换钥。这些辅助密钥就是后面那个 35 MB 公开上下文的大头。", 4)

# ---------------- rotate and sum
rs = T['rotate_sum']; st = rs['steps']; mk = T['masked']
def slots(vals, cls, start, nd=4):
    return '<div class="chips">' + "".join(f'<p class="{cls}" style="width:200px">{v:.{nd}f}</p>' for v in vals) + '</div>'
add("ck_rotsum", head("5 · CKKS", "旋转求和：log₂(槽数) 次旋转，让每个槽都等于总和") + f'''
<div class="stack">
<p class="sm rise" style="--i:2">① x · y 逐槽乘并 rescale 后</p>{slots(st[0]["decoded"],"chip rise",3)}
<p class="sm fragment">② 旋转 1 位</p><div class="fragment">{slots(st[1]["rotated"],"chip",0)}</div>
<p class="sm fragment">相加</p><div class="fragment">{slots(st[1]["decoded"],"chipb",0)}</div>
<p class="sm fragment">③ 旋转 2 位再相加：每个槽都是 0.985</p><div class="fragment">{slots(st[2]["decoded"],"chipon",0,5)}</div>
</div>
<div class="row">
<div class="card col fragment"><p class="tx">精确内积 0.5·0.45 + 0.3·0.35 + 0.7·0.65 + 0.4·0.5 = {rs["exact_dot"]:.3f}。误差 {min(rs["final_errors"]):.1e} ~ {max(rs["final_errors"]):.1e}，比乘法之后大了两个数量级，主要来自两次密钥切换。</p></div>
<div class="cardb col fragment"><p class="tx">最后一步：乘明文 m、加明文 −m·τ。τ = {mk["tau"]}，m = {mk["m"]}：精确 {mk["exact"]:.4f}，解密 {mk["decoded"][0]:.5f}。A 只需要看正负号。</p></div>
</div>''', "4 个槽只要 2 次旋转；4096 个槽要 12 次。旋转后的数值和精确值差 1e-4 量级，是密钥切换引入的噪声（玩具参数下比较大，真实参数下小得多）。最后一步乘 m 减 m·τ 就是第 2 轮协议的掩码：A 解密后只关心结果是否大于 0。", 4)

# ---------------- real params
cr = W['ckks_real']
rows = [
 ["多项式次数 N", "8", "8192"],
 ["槽数", "4", "4096"],
 ["模数", "2⁷⁸（30/54/78 位三层）", "60+40+40+60 = 200 位"],
 ["缩放 Δ", "2²⁴", "2⁴⁰"],
 ["安全性", ("无（只为看数）","hl"), ("约 128 位","hb")],
 ["密钥切换", "2⁴ 进制分解", "特殊素数（RNS）"],
 ["新鲜密文解密误差", f'{max(abs(v) for v in T["encrypt"]["decode_error"]):.1e}', f'{cr["fresh_decrypt_max_err"]:.1e}'],
]
add("ck_real", head("5 · CKKS", "换成真实参数：TenSEAL 实测") + f'''
<div class="row">
<div class="col2 rise" style="--i:2">{table(["","玩具","TenSEAL 实测"], rows, "tz", ["34%","33%","33%"])}</div>
<div class="col">
<div class="cardb rise" style="--i:3"><h3 class="h">尺寸（本次运行）</h3>
<p class="tx">公开上下文（公钥 + 重线性化 + Galois 密钥）：<b>{cr["public_context_bytes"]:,} 字节</b>，约 35 MB</p>
<p class="tx">查询密文（456 维）：{cr["ct_cluster_bytes"]:,} 字节</p>
<p class="tx">第 2 轮结果密文：{W["legacy"]["Q1"]["ct_score_bytes"]:,} 字节</p></div>
<div class="card rise" style="--i:4"><h3 class="h">Q1 标准化查询前 4 维</h3>
<p class="monos">明文 {lst(cr["plain_first4"],10)}</p>
<p class="monos">解密 {lst(cr["fresh_first4"],10)}</p></div>
</div></div>''', "200 位总模数在 N = 8192 时满足同态加密标准表格里 128 位安全的上限（218 位）。456 维查询放进 4096 个槽里只占一部分。注意真实实现的两处不同：模数是几个 NTT 友好的素数相乘（RNS），密钥切换用特殊素数；原理和玩具版一致。", 4)

# ---------------- check 2
qa = [
 ("在 R_q 里乘以 X，为什么最后一个系数要变号？", "因为在这个环里 X^N = −1，溢出的 X^N 项要换成 −1。"),
 ("解密结果为什么不精确？误差从哪里来？", "c₀ + c₁·s = m + (e·v + e₀ + e₁·s)。噪声和编码取整都会留下，解码时除以 Δ 后约 1e-6。"),
 ("乘法之后为什么必须 rescale？代价是什么？", "缩放因子会变成 Δ²，不降回来就会很快超过模数；rescale 用掉一层模数，所以乘法次数有上限。"),
 ("旋转为什么需要额外的密钥？", "换元 X→X⁵ 后，密文只能用 s(X⁵) 解密；Galois 密钥让 B 把它换回 s 下的密文。"),
]
blocks = "".join(f'<div class="card"><h3 class="h">{i+1}. {e(q)}</h3><p class="tx fragment">答：{e(a)}</p></div>' for i,(q,a) in enumerate(qa))
add("check2", head("自测 · 2", "CKKS 这一段，能自己讲出来吗？") + f'<div class="g2">{blocks}</div>',
"点击依次显示答案。如果这四题都能答出来，就已经掌握了后面协议需要的全部 CKKS 知识：B 能在密文上做加法、乘明文、乘密文、旋转求和，每一步带一点噪声，乘法次数有预算。", 4, "alt")
