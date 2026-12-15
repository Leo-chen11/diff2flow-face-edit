"""User's own layout of the final-model figure, redrawn with the parts the code has and the drawing lacked.
Red = added or corrected from the code; a clean all-black copy is written too.
    python3 scripts/make_arch_userlayout.py docs/final_model_architecture_userlayout [zh|en]"""
import sys

OUT = sys.argv[1]          # output prefix, e.g. docs/final_model_architecture_userlayout
LANG = sys.argv[2] if len(sys.argv) > 2 else 'zh'   # zh or en
EN = {'facenet（凍結）': 'facenet (frozen)', 'VGGFace2 預訓練': 'VGGFace2 weights', 's = c_k + U(−0.2, 0.2)，c_k 每屬性可學': 's = c_k + U(−0.2, 0.2), c_k learned per attr.', '幅度由 Δa 與 w 決定': 'magnitude from Δa and w', 'facenet(y) vs facenet(x̂)，餘弦 < 0.8 才罰（Young 0.68）': 'facenet(y) vs facenet(x̂); hinge below cos 0.8 (Young 0.68)', '‖w_edit − w‖²，第 0–1 / 2–3 / 4–17 層，權重每屬性可學': '‖w_edit − w‖², layers 0–1 / 2–3 / 4–17, weights learned per attr.', '老師讀圖前，y 和 x̂ 先過同一個可微分的輕微擾動（雜訊 0.02），避免編輯只騙過老師；評估另用 ArcFace（IR-SE50），不參與訓練': 'Before the teachers read them, y and x̂ get the same small differentiable perturbation (noise 0.02) so an edit cannot just fool them; the evaluation uses ArcFace (IR-SE50), never trained on', 'w → z ｜ C_src': 'w → z | C_src', 'z → w′ ｜ C_tgt': 'z → w′ | C_tgt', '照片 x': 'Photo x', 'e4e 編碼器（凍結）': 'e4e encoder (frozen)', '離線算好、存檔': 'run offline, stored', '重建圖 x̂ = G(w)': 'Recon. x̂ = G(w)', '條件與損失都看它': 'the face being edited', '（凍結）': '(frozen)', 'e4e 反演碼 w': 'e4e latent w', 'W+：18 × 512': 'W+: 18 × 512', 'ID 投影（MLP）': 'ID projection (MLP)', '512 → 256 → 32，× 0.25': '512 → 256 → 32, × 0.25', '訓練時逐維 dropout 0.2': 'per-dim dropout 0.2 (train)', '屬性估計器 R50': 'Attribute estimator R50', '讀 x̂ → a（5 維）': 'reads x̂ → a (5-d)', 'KD：對齊 r34 讀 x̂ 的值': 'KD: match r34 on x̂', '共 37 維': '37-d in total', 'C_tgt：只改第 k 維': 'C_tgt: only dim k changed', '複製 C_src，a′_k = a_k + s·(t_k − a_k)': 'copy of C_src, a′_k = a_k + s·(t_k − a_k)', 's：0.5–0.9（推論可調）': 's: 0.5–0.9 (free at inference)', '複製': 'copy', '速度場 dof（每一步 ODE 都用）': 'Velocity field dof (every ODE step)', 'v_base 的屬性輸入歸零': 'v_base: attribute inputs set to 0', '→ 編輯量只來自 v_attr': '→ the edit comes only from v_attr', '用於': 'used in', '正向 ODE': 'Forward ODE', '反向 ODE': 'Reverse ODE', '混合': 'Mix', '權重 m': 'weight m', '方向庫': 'Direction bank', '每屬性一個 W+ 方向': 'one W+ direction per attribute', 'Young 只用第 0–10 層': 'Young: layers 0–10 only', 'm：50k→70k 步 1→0；推論 m = 0': 'm: 1→0 over steps 50k→70k; m = 0 at inference', '先驗損失 L_prior：Δ_flow 對齊 Δ_bank': 'prior loss L_prior: Δ_flow toward Δ_bank', 'StyleGAN2': 'StyleGAN2', '編輯圖 y': 'Edited image y', '輸出 1024': 'output 1024²', '損失前縮到 256': '→ 256 for losses', '編輯從 w 出發': 'the edit starts from w', '訓練損失（只在訓練時；推論不用）：編輯圖 y 一律跟重建圖 x̂ 比，不跟照片比': 'Training losses (training only, not used at inference): y is always compared with the reconstruction x̂, never with the photo', 'L_tgt  目標': 'L_tgt  target', 'L_pres 屬性保持': 'L_pres preserve', 'L_id   身分': 'L_id   identity', 'L_loc  區域保持': 'L_loc  locality', 'L_reg  W+ 正則': 'L_reg  W+ reg.', 'L_nll  似然': 'L_nll  likelihood', 'L_kd   蒸餾': 'L_kd   distillation', 'L_prior 方向庫先驗': 'L_prior bank prior', '老師 r34 + ConvNeXt-B（凍結）讀 y 第 k 屬性；加上取小、移除取大': 'r34 + ConvNeXt-B (frozen) read attr. k of y; min if adding, max if removing', '其他 4 個屬性：老師讀 y vs 讀 x̂': 'other 4 attributes: teachers on y vs on x̂', 'ArcFace(y) vs ArcFace(x̂)，餘弦 < 0.8 才罰（Young 0.68）': 'ArcFace(y) vs ArcFace(x̂); hinge below cos 0.8 (Young 0.68)', 'BiSeNet 解析（凍結）：編輯區以外，y 要跟 x̂ 一樣': 'BiSeNet parsing (frozen): outside the edited region, y must equal x̂', '‖w_edit − w‖²，分第 0–1 / 2–3 / 4–17 層三段': '‖w_edit − w‖², layers 0–1 / 2–3 / 4–17 weighted separately', '−log p(w | C_src)，正向 ODE': '−log p(w | C_src), forward ODE', '屬性估計器的 a vs r34 讀 x̂': "estimator's a vs r34's reading of x̂", '可訓練': 'trainable', '凍結': 'frozen', '編輯主路徑': 'edit route', '紅色 = 依程式碼補上或修正': 'red = added or corrected from the code', '紅色粗框 = 原圖寫錯的地方': 'thick red = wrong in the original drawing'}


def tr(s):
    return EN.get(s, s) if LANG == 'en' else s
RED, BLUE = '#d0021b', '#4472c4'
W, H = 1730, 1000
parts = []


def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def box(x, y, w, h, lines, kind='', bold_first=True, fs=15):
    """kind: '' normal, 'frozen' dashed, 'new' red outline (added), 'fix' red thick (corrected)"""
    cls = {'': 'bx', 'frozen': 'fz', 'new': 'nw', 'fix': 'fx', 'newfz': 'nwfz', 'fixfz': 'fxfz'}[kind]
    parts.append(f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="10"/>')
    n = len(lines)
    lh = fs + 5
    y0 = y + h / 2 - (n - 1) * lh / 2 + fs * 0.35
    for i, ln in enumerate(lines):
        red = ln.startswith('!')
        t = tr(ln[1:] if red else ln)
        c = ' class="r"' if red else ''
        wgt = ' font-weight="700"' if (i == 0 and bold_first) else ''
        parts.append(f'<text{c} x="{x + w / 2}" y="{y0 + i * lh:.1f}" text-anchor="middle" font-size="{fs}"{wgt}>{esc(t)}</text>')


def text(x, y, s, red=False, anchor='start', fs=14, bold=False):
    s = tr(s)
    c = ' class="r"' if red else ''
    b = ' font-weight="700"' if bold else ''
    parts.append(f'<text{c} x="{x}" y="{y}" text-anchor="{anchor}" font-size="{fs}"{b}>{esc(s)}</text>')


def arrow(d, kind='thin', red=False, dashed=False):
    cls = {'thin': 'ar', 'route': 'rt'}[kind]
    extra = ' rd' if red else ''
    dash = ' style="stroke-dasharray:6 5"' if dashed else ''
    parts.append(f'<path class="{cls}{extra}" d="{d}"{dash}/>')


# ---------------- left: inputs ----------------
box(20, 30, 180, 60, ['照片 x', 'FFHQ'])
box(20, 350, 180, 64, ['!e4e 編碼器（凍結）', '!離線算好、存檔'], 'newfz')
arrow('M110 90V346', red=True)
box(240, 140, 190, 60, ['重建圖 x̂ = G(w)', '!條件與損失都看它'])
box(240, 245, 190, 60, ['StyleGAN2 G', '（凍結）'], 'frozen')
box(240, 350, 190, 64, ['e4e 反演碼 w', '!W+：18 × 512'])
arrow('M200 382H236', red=True)
arrow('M335 350V309')
arrow('M335 245V204')

# ---------------- conditioner ----------------
box(480, 22, 190, 76, ['!facenet（凍結）', '!InceptionResnetV1', '!VGGFace2 預訓練'], 'fixfz', fs=14)
arrow('M200 60H476')
box(720, 30, 210, 76, ['ID 投影（MLP）', '!512 → 256 → 32，× 0.25', '!訓練時逐維 dropout 0.2'], fs=14)
arrow('M670 60H716')
box(480, 140, 210, 76, ['屬性估計器 R50', '讀 x̂ → a（5 維）', '!KD：對齊 r34 讀 x̂ 的值'], fs=14)
arrow('M430 170H476')
box(480, 262, 330, 58, ['C_src = [ id₃₂ | a₅ ]', '!共 37 維'])
arrow('M585 216V258')
arrow('M825 106V258')
box(480, 470, 330, 76, ['C_tgt：只改第 k 維', '!複製 C_src，a′_k = a_k + s·(t_k − a_k)', '!s = c_k + U(−0.2, 0.2)，c_k 每屬性可學'], fs=14)
# C_src -> C_tgt (crosses the edit route: white halo under the red line)
parts.append('<path d="M520 320V466" stroke="#fff" stroke-width="9" fill="none"/>')
arrow('M520 320V466', red=True)
text(530, 445, '複製', red=True, fs=13)

# ---------------- CNF ----------------
box(960, 22, 300, 120, ['速度場 dof（每一步 ODE 都用）', 'dw/dt = v_attr + v_base', '!v_base 的屬性輸入歸零', '!→ 編輯量只來自 v_attr'], fs=14)
# the two velocity nets, as in the user's drawing
arrow('M1040 142V346', red=True, dashed=True)
arrow('M1200 142V346', red=True, dashed=True)
text(1050, 240, '用於', red=True, fs=13)
box(960, 350, 130, 64, ['正向 ODE', 'w → z ｜ C_src'], fs=14)
parts.append('<circle cx="1118" cy="382" r="18" class="bx"/>')
text(1118, 388, 'z', anchor='middle', fs=16, bold=True)
text(1118, 432, 'N(0, I)', red=True, anchor='middle', fs=13)
box(1146, 350, 130, 64, ['反向 ODE', '!z → w′ ｜ C_tgt'], 'fix', fs=14)
text(1025, 440, 'L_nll', red=True, anchor='middle', fs=14, bold=True)
arrow('M810 291H1025V346')
arrow('M810 508H1211V418')

# ---------------- bank ----------------
box(1310, 350, 110, 64, ['Δ_flow', '!= w′ − w'], fs=14)
box(1455, 350, 110, 64, ['混合', '!權重 m'], fs=14)
box(1385, 158, 255, 96, ['方向庫', '!每屬性一個 W+ 方向', '!幅度由 Δa 與 w 決定', '!Young 只用第 0–10 層'], fs=14)
arrow('M1510 254V346')
text(1290, 452, 'Δ = m·Δ_bank + (1 − m)·Δ_flow', red=True, fs=13)
text(1290, 472, 'm：50k→70k 步 1→0；推論 m = 0', red=True, fs=13)
text(1290, 492, '先驗損失 L_prior：Δ_flow 對齊 Δ_bank', red=True, fs=13)

# ---------------- generation ----------------
box(1595, 350, 125, 64, ['!w_edit', '!= w + Δ'], 'fix', fs=15)
box(1595, 470, 125, 64, ['StyleGAN2', '（凍結）'], 'frozen', fs=14)
box(1595, 590, 125, 76, ['編輯圖 y', '!輸出 1024', '!損失前縮到 256'], fs=14)
arrow('M1657 414V466')
arrow('M1657 534V586')

# ---------------- edit route (thick blue) ----------------
for d in ('M430 382H956', 'M1090 382H1097', 'M1136 382H1143', 'M1276 382H1306', 'M1420 382H1451', 'M1565 382H1591'):
    arrow(d, 'route')
text(700, 372, '編輯從 w 出發', fs=14, bold=True)

# ---------------- losses ----------------
parts.append(f'<rect class="nw" x="20" y="700" width="{W - 40}" height="280" rx="12"/>')
text(40, 730, '訓練損失（只在訓練時；推論不用）：編輯圖 y 一律跟重建圖 x̂ 比，不跟照片比', red=True, fs=16, bold=True)
losses = [
    ('L_tgt  目標', '0.6', '老師 r34 + ConvNeXt-B（凍結）讀 y 第 k 屬性；加上取小、移除取大'),
    ('L_pres 屬性保持', '0.6 × 0.6', '其他 4 個屬性：老師讀 y vs 讀 x̂'),
    ('L_id   身分', '0.35', 'facenet(y) vs facenet(x̂)，餘弦 < 0.8 才罰（Young 0.68）'),
    ('L_loc  區域保持', '0.5', 'BiSeNet 解析（凍結）：編輯區以外，y 要跟 x̂ 一樣'),
    ('L_reg  W+ 正則', '0.1', '‖w_edit − w‖²，第 0–1 / 2–3 / 4–17 層，權重每屬性可學'),
    ('L_nll  似然', '1', '−log p(w | C_src)，正向 ODE'),
    ('L_kd   蒸餾', '1', '屬性估計器的 a vs r34 讀 x̂'),
    ('L_prior 方向庫先驗', '0.1·(1 − m)', 'hinge(0.5 − cos(Δ_flow, Δ_bank))'),
]
for i, (n, wt, d) in enumerate(losses):
    col, row = i % 2, i // 2
    x = 40 + col * 850
    y = 768 + row * 44
    text(x, y, n, red=True, fs=14, bold=True)
    text(x + 165, y, wt, red=True, fs=14)
    text(x + 265, y, d, red=True, fs=14)
text(40, 930, '老師讀圖前，y 和 x̂ 先過同一個可微分的輕微擾動（雜訊 0.02），避免編輯只騙過老師；評估另用 ArcFace（IR-SE50），不參與訓練', red=True, fs=13)
text(40, 962, 'L = L_kd + L_nll + 0.1·L_reg + 0.35·L_id + 0.6·(L_tgt + 0.6·L_pres) + 0.5·L_loc + 0.1·(1 − m)·L_prior',
     red=True, fs=15, bold=True)
arrow('M1657 666V696', red=True)

# ---------------- legend ----------------
lx, ly = 20, 600
parts.append(f'<rect class="bx" x="{lx}" y="{ly}" width="26" height="16" rx="3"/>')
text(lx + 34, ly + 13, '可訓練', fs=13)
parts.append(f'<rect class="fz" x="{lx + 100}" y="{ly}" width="26" height="16" rx="3"/>')
text(lx + 134, ly + 13, '凍結', fs=13)
arrow(f'M{lx + 190} {ly + 8}H{lx + 230}', 'route')
text(lx + 240, ly + 13, '編輯主路徑', fs=13)
text(lx, ly + 42, '紅色 = 依程式碼補上或修正', red=True, fs=13, bold=True)
text(lx, ly + 62, '紅色粗框 = 原圖寫錯的地方', red=True, fs=13)

style = f'''<style>
text{{font-family:"Microsoft JhengHei","PingFang TC","Noto Sans CJK TC","WenQuanYi Zen Hei",Arial,sans-serif;fill:#000}}
.r{{fill:{RED}}}
.bx{{fill:#fff;stroke:#000;stroke-width:1.3}}
.fz{{fill:#fff;stroke:#000;stroke-width:1.3;stroke-dasharray:6 4}}
.nw{{fill:#fff;stroke:{RED};stroke-width:1.6}}
.nwfz{{fill:#fff;stroke:{RED};stroke-width:1.6;stroke-dasharray:6 4}}
.fx{{fill:#fff;stroke:{RED};stroke-width:3.2}}
.fxfz{{fill:#fff;stroke:{RED};stroke-width:3.2;stroke-dasharray:7 4}}
.ar{{stroke:#000;stroke-width:1.4;fill:none;marker-end:url(#a)}}
.ar.rd{{stroke:{RED};marker-end:url(#ar)}}
.rt{{stroke:{BLUE};stroke-width:6;fill:none;marker-end:url(#ab)}}
</style>'''
defs = f'''<defs>
<marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#000"/></marker>
<marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="{RED}"/></marker>
<marker id="ab" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="3" markerHeight="3" orient="auto"><path d="M0,0L10,5L0,10z" fill="{BLUE}"/></marker>
</defs>'''
svg = (f'<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
       f'viewBox="0 0 {W} {H}">{style}{defs}<rect width="{W}" height="{H}" fill="#fff"/>' + ''.join(parts) + '</svg>\n')
open(OUT + '_annotated.svg', 'w', encoding='utf-8').write(svg)
clean = svg.replace(RED, '#000').replace(esc(tr('紅色 = 依程式碼補上或修正')), '').replace(esc(tr('紅色粗框 = 原圖寫錯的地方')), '')
open(OUT + '_clean.svg', 'w', encoding='utf-8').write(clean)
print('wrote', OUT + '_annotated.svg', OUT + '_clean.svg')
