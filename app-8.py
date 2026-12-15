"""🐙 イタコ蛸の口寄せ所（Streamlit 版）

起動: streamlit run app.py

画像（どれも任意。このファイルと同じ場所に置く）
  tako.png             … 画面上部とタコのアイコン
  bubble_tako.png      … タコの吹き出し（手描き）。しっぽは左上の角に描く
  bubble_user.png      … あなたの吹き出し（手描き）。しっぽは右上の角に描く
  bubble_politician.png / bubble_spirit.png … 政治家・通りすがりの霊の吹き出し
  白背景で描いても、外側の白は自動で抜く。
"""

import base64
import logging
import os
import random
import re
import time
from pathlib import Path

import streamlit as st

import itako_core as core
from itako_core import tako

# 1回の来訪で聞ける質問の上限（API 利用料の暴走防止。リロードでリセットされる簡易版）
MAX_QUESTIONS = int(os.environ.get("ITAKO_MAX_QUESTIONS", "30"))
# URL の末尾に ?debug=1 を付けると、どこに時間がかかっているかを各返答の下に出す
DEBUG = st.query_params.get("debug") == "1"
# 手描き吹き出しの、伸ばさずにそのまま使う角の大きさ（画像の幅・高さに対する割合）と太さ
BUBBLE_SLICE = os.environ.get("ITAKO_BUBBLE_SLICE", "30%")
BUBBLE_BORDER = os.environ.get("ITAKO_BUBBLE_BORDER", "22px")
BUBBLE_TEXT = os.environ.get("ITAKO_BUBBLE_TEXT", "#2a2238")  # 手描き吹き出しの中の文字色
END_WORDS = {"終了", "おわり", "終わり", "exit", "quit", "さようなら", "またね"}
KINDS = ("user", "tako", "politician", "spirit")

logger = logging.getLogger("itako")
logging.basicConfig(level=logging.INFO)
HERE = Path(__file__).parent

st.set_page_config(
    page_title="イタコ蛸の口寄せ所", page_icon="🐙", layout="centered",
    initial_sidebar_state="collapsed",
)


# ------------------------------------------------------------
# 画像
# ------------------------------------------------------------
def find_image(stem):
  return next((HERE / f"{stem}.{e}" for e in ("png", "webp", "jpg", "jpeg") if (HERE / f"{stem}.{e}").exists()), None)


@st.cache_data
def prepare_image(path_str, mtime, pad):
  """白い余白を切り落とし、背景が透過していなければ白背景を抜く。

  - すでに透過している画像は、余白を切るだけ
  - 白背景の画像は、四隅からつながっている白い領域だけを背景とみなして抜く
    （着物や吹き出しの内側の白は残す）
  mtime はファイルを差し替えたときにキャッシュを作り直すための引数
  """
  import io

  import numpy as np
  from PIL import Image, ImageDraw, ImageFilter

  img = Image.open(path_str).convert("RGBA")
  if img.getchannel("A").getextrema()[0] >= 250:  # 透過ピクセルがない＝白背景
    marker = img.convert("RGB")
    w, h = marker.size
    for xy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
      ImageDraw.floodfill(marker, xy, (255, 0, 255), thresh=60)
    m = np.asarray(marker)
    bg = (m[..., 0] == 255) & (m[..., 1] == 0) & (m[..., 2] == 255)
    near = np.asarray(Image.fromarray(bg.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(17))) > 0
    band = near & ~bg  # 背景に接する幅8px の帯だけ、白を透明に置き換える
    rgba = np.asarray(img).astype(np.float32)
    rgb = rgba[..., :3]
    a = (255 - rgb).max(axis=2) / 255
    soft_rgb = 255 - (255 - rgb) / np.maximum(a, 1e-3)[..., None]
    rgb[band] = soft_rgb[band]
    alpha = np.full(bg.shape, 255.0)
    alpha[band] = a[band] * 255
    alpha[bg] = 0
    rgba[..., :3] = np.clip(rgb, 0, 255)
    rgba[..., 3] = alpha
    img = Image.fromarray(rgba.astype(np.uint8), "RGBA")

  bbox = img.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox()
  if bbox:
    img = img.crop((
        max(0, bbox[0] - pad), max(0, bbox[1] - pad),
        min(img.width, bbox[2] + pad), min(img.height, bbox[3] + pad),
    ))
  buf = io.BytesIO()
  img.save(buf, format="PNG")
  return buf.getvalue()


def load_image(stem, pad):
  path = find_image(stem)
  if not path:
    return None
  try:
    return prepare_image(str(path), path.stat().st_mtime, pad)
  except Exception:  # noqa: BLE001  画像処理に失敗しても元画像で表示する
    return path.read_bytes()


TAKO_IMAGE = load_image("tako", pad=16)
BUBBLE_IMAGES = {k: load_image(f"bubble_{k}", pad=0) for k in KINDS}
AVATARS = {
    "user": "🧑",
    "politician": "🎙️",
    "spirit": "👻",
    "tako": TAKO_IMAGE if TAKO_IMAGE else "🐙",
}


# ------------------------------------------------------------
# 初期化
# ------------------------------------------------------------
def get_secret(key, default=""):
  try:
    return st.secrets.get(key) or os.environ.get(key, default)
  except Exception:  # secrets.toml が無いとき
    return os.environ.get(key, default)


@st.cache_resource(show_spinner="🐙「霊界通信機（Embeddingモデル）を起動中だタコ…」")
def get_itako():
  api_key = get_secret("GEMINI_API_KEY")
  if not api_key:
    st.error("GEMINI_API_KEY が設定されていないタコ。Streamlit の Secrets に登録してね。")
    st.stop()

  def model_list(key):
    value = get_secret(key)
    return [m.strip() for m in value.split(",") if m.strip()] if value else None

  t0 = time.time()
  obj = core.Itako(
      api_key, get_secret("ITAKO_DATA_DIR", "./kokkai_data"),
      chat_models=model_list("GEMINI_CHAT_MODELS"), fast_models=model_list("GEMINI_FAST_MODELS"),
  )
  obj.startup_sec = time.time() - t0
  logger.info("起動（Embeddingモデル読み込みなど） %.1f秒", obj.startup_sec)
  return obj


WELCOME = tako(
    "イタコ蛸の口寄せ所へようこそタコ〜！オラは国会会議録の霊波を受信できるイタコ蛸タコ。"
    "話してみたい政治家の名前を、フルネームの漢字で下に書くタコ。"
)
ASK_NEXT = tako("次は誰を呼ぶタコ？フルネームの漢字で書くタコ〜")

if "phase" not in st.session_state:
  st.session_state.update(
      phase="summon",   # summon: 名前待ち / talk: 対話中
      speaker="", profile=None,
      messages=[{"kind": "tako", "text": WELCOME}],
      history=[],       # モデルに渡す会話（本人とのやりとりのみ）
      last_turn=None,   # 審神者用
      questions=0,
  )

itako = get_itako()
S = st.session_state


# ------------------------------------------------------------
# 吹き出し
# ------------------------------------------------------------
def bubble_css():
  colors = {  # (背景, ふち)
      "tako": ("#3a2a55", "#b47cff66"),
      "user": ("#57407e", "#d9c2ff55"),
      "politician": ("#1f2b40", "#8fb8ff55"),
      "spirit": ("#1f3a33", "#9fe6c855"),
  }
  css = [
      '[data-testid="stSidebarCollapsedControl"] { display: none; }',
      ".itako-title { text-align: center; margin: 0.2rem 0 0; }",
      ".itako-sub { text-align: center; opacity: 0.7; font-size: 0.85rem; margin-bottom: 1.5rem; }",
      # チャット欄の行：背景を消し、吹き出しは中身の幅だけにする
      '[data-testid="stChatMessage"] { background: transparent !important; align-items: flex-start; padding: 0.35rem 0; }',
      '[data-testid="stChatMessage"]:has([class*="st-key-bubble_"]) [data-testid="stChatMessageContent"]'
      " { flex: 0 1 auto; max-width: 86%; min-width: 0; }",
      # あなたの発言は右側
      '[data-testid="stChatMessage"]:has([class*="st-key-bubble_user"]) { flex-direction: row-reverse; }',
      '[data-testid="stChatMessage"]:has([class*="st-key-bubble_user"]) [data-testid="stChatMessageContent"]'
      " { margin-left: auto; }",
      '[class*="st-key-bubble_"] { position: relative; padding: 0.75rem 1rem; border-radius: 18px; }',
      '[class*="st-key-bubble_"]::before { content: ""; position: absolute; top: 14px;'
      " border-style: solid; }",
  ]
  for kind, (bg, edge) in colors.items():
    sel = f'[class*="st-key-bubble_{kind}"]'
    img = BUBBLE_IMAGES.get(kind)
    if img:
      url = "data:image/png;base64," + base64.b64encode(img).decode()
      css.append(
          f"{sel} {{ background: none; border-radius: 0; padding: 0.1rem 0.3rem;"
          f" border: {BUBBLE_BORDER} solid transparent;"
          f' border-image: url("{url}") {BUBBLE_SLICE} fill / {BUBBLE_BORDER} stretch; }}'
      )
      css.append(f"{sel}::before {{ display: none; }}")
      # 手描きの吹き出しは内側が白いことが多いので、文字を濃い色にする
      css.append(f"{sel}, {sel} :is(p, li, span, strong, em, h1, h2, h3, h4, div) {{ color: {BUBBLE_TEXT} !important; }}")
    else:
      css.append(f"{sel} {{ background: {bg}; border: 1.5px solid {edge}; }}")
      if kind == "user":  # しっぽは右
        css.append(f"{sel}::before {{ right: -9px; border-width: 7px 0 7px 10px;"
                   f" border-color: transparent transparent transparent {bg}; }}")
      else:
        css.append(f"{sel}::before {{ left: -9px; border-width: 7px 10px 7px 0;"
                   f" border-color: transparent {bg} transparent transparent; }}")
  css.append('[class*="st-key-bubble_politician"] { box-shadow: 0 0 18px #8fb8ff22; }')
  css.append('[class*="st-key-bubble_spirit"] { box-shadow: 0 0 18px #9fe6c833; }')
  return "<style>\n" + "\n".join(css) + "\n</style>"


def gauge(level):
  return f"霊力 {'🔮' * level}{'・' * (5 - level)}　（質問に近い発言記録の多さ）"


def unwrap_tako(text):
  """吹き出しの中では 🐙「…」 の囲みは要らないので外す"""
  return re.sub(r"🐙「(.*?)」", r"\1", text, flags=re.S)


def linkify(text, sources):
  """本文中の [5] を、その発言の会議録ページへのリンクにする"""
  def repl(match):
    n = int(match.group(1))
    if 1 <= n <= len(sources) and sources[n - 1]["meta"].get("url"):
      return f"[[{n}]]({sources[n - 1]['meta']['url']})"
    return match.group(0)
  return re.sub(r"\[(\d+)\](?!\()", repl, text)


def render_sources(sources, numbers):
  """[番号] と会議録の対応表。抜粋は開閉式で読める"""
  numbers = [n for n in numbers if 1 <= n <= len(sources)]
  if not numbers:
    return
  lines = []
  for n in numbers:
    m = sources[n - 1]["meta"]
    lines.append(f"**[{n}]** {m['date']} {m['house']} {m['meeting']}（{m['role']}） [会議録を開く]({m['url']})")
  st.caption("📜 根拠にした発言記録  \n" + "  \n".join(lines))
  with st.expander("発言の抜粋を読む"):
    for n in numbers:
      s = sources[n - 1]
      st.markdown(f"**[{n}]** {s['meta']['date']} {s['meta']['meeting']}")
      st.caption(s["doc"])


def render_message(m, idx):
  kind = m["kind"]
  with st.chat_message(kind, avatar=AVATARS[kind]), st.container(key=f"bubble_{kind}_{idx}"):
    sources = m.get("sources") or []
    if kind == "politician":
      st.caption(f"🎙️ {m['speaker']}　{gauge(m['level'])}")
      if m["level"] == 0:
        st.caption(tako("むむ…この話題の霊波はかなり弱いタコ。ここからは本人の価値観からの推測が多めになるタコ。"))
    elif kind == "spirit":
      st.caption(f"👻 {m['speaker']}（混線）")
    text = unwrap_tako(m["text"]) if kind == "tako" else m["text"]
    st.markdown(linkify(text, sources))
    if kind == "politician" and not m["cited"] and "[カルテ]" not in m["text"]:
      st.caption(tako("今の返答、記録からの引用がひとつもないタコ。推測混じりかもしれないから、『審神者』で確かめるのがおすすめタコ。"))
    render_sources(sources, m.get("cited") or [])
    if DEBUG and m.get("timing"):
      st.caption("⏱ " + m["timing"])


def post(kind, text, **extra):
  """発言を履歴に足し、今の描画位置にもすぐ出す（rerun 後も同じ番号で描かれる）"""
  S.messages.append({"kind": kind, "text": text, **extra})
  render_message(S.messages[-1], len(S.messages) - 1)


def add_tako(text, **extra):
  """履歴に足すだけ（直後の rerun で描かれる）"""
  S.messages.append({"kind": "tako", "text": text, **extra})


def format_timing(turn, total):
  parts = [f"{k} {v:.1f}秒" for k, v in turn.timings.items()]
  parts.append(f"全体 {total:.1f}秒")
  parts.append(f"モデル {turn.model or '-'}")
  if turn.notes:
    parts.append("再試行 " + ", ".join(turn.notes))
  sim = getattr(itako, "last_top_sim", None)
  if sim is not None:
    parts.append(f"最大類似度 {sim:.2f}（しきい値 {core.MIN_SIM}）")
  return " / ".join(parts)


def oops(prefix, e):
  """ユーザーには読みやすい文を出し、詳しい内容はログ（Manage app）に残す"""
  logger.exception("Gemini 呼び出しで失敗")
  return tako(prefix + core.friendly_error(e))


def back_to_summon(message):
  S.update(phase="summon", speaker="", profile=None, history=[], last_turn=None)
  add_tako(message)


@st.dialog("📜 魂のカルテ", width="large")
def show_profile():
  st.markdown(core.profile_to_markdown(S.speaker, S.profile))
  st.caption(
      f"国会での発言 {S.profile.get('_built_from', '?')} チャンクから、タコが吸盤で読み解いたカルテです。本人の公式見解ではありません。"
  )


# ------------------------------------------------------------
# ヘッダー：タコをど真ん中に
# ------------------------------------------------------------
st.markdown(bubble_css(), unsafe_allow_html=True)
_, mid, _ = st.columns([1, 2, 1])
with mid:
  if TAKO_IMAGE:
    st.image(TAKO_IMAGE, width="stretch")
  else:
    st.markdown("<div style='text-align:center;font-size:7rem;line-height:1'>🐙</div>", unsafe_allow_html=True)
st.markdown("<h1 class='itako-title'>イタコ蛸の口寄せ所</h1>", unsafe_allow_html=True)
status_line = f"🕯️ ただいま <b>{S.speaker}</b> さんが降りてきているタコ" if S.speaker else "国会会議録から、政治家の霊を呼び出すタコ"
st.markdown(
    f"<p class='itako-sub'>{status_line}<br>会議録から再現した「霊」との対話です。本人の発言そのものではありません。</p>",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# これまでの会話
# ------------------------------------------------------------
for i, m in enumerate(S.messages):
  render_message(m, i)
live = st.container()  # 今回の処理を、タコの儀式メニューより上に表示するための枠


# ------------------------------------------------------------
# 儀式メニュー（対話中だけ、入力欄のすぐ上に出す）
# ------------------------------------------------------------
action = None
if S.phase == "talk":
  with st.popover("🐙 タコに頼む（おすすめの問い・審神者・お別れ）"):
    st.markdown("**タコおすすめの踏み込んだ問い**")
    for i, q in enumerate(core.DEEP_QUESTIONS):
      if st.button(q, key=f"q{i}", width="stretch"):
        action = ("ask", q)
    st.divider()
    if st.button("🔍 審神者：今の返答は本物？", disabled=not S.last_turn, width="stretch"):
      action = ("saniwa",)
    if st.button("📜 魂のカルテを読む", width="stretch"):
      show_profile()
    if st.button("🕯️ お別れの儀（ふりかえり）", disabled=not S.history, width="stretch"):
      action = ("farewell",)
    if st.button("🔄 別の人を呼ぶ", width="stretch"):
      action = ("switch",)
    st.caption(f"1回の来訪で聞けるのは {MAX_QUESTIONS} 問まで（残り {MAX_QUESTIONS - S.questions} 問）タコ")

if S.phase == "summon":
  placeholder, disabled = "呼びたい政治家のフルネーム（例：山田太郎）", False
elif S.questions >= MAX_QUESTIONS:
  placeholder, disabled = "今日の霊力を使い果たしたタコ…", True
else:
  placeholder, disabled = f"{S.speaker}さんに聞いてみる（「おわり」でお別れ）", False

prompt = st.chat_input(placeholder, disabled=disabled)
if prompt and core.find_ng_word(prompt):
  action = ("ng", prompt, core.find_ng_word(prompt))
elif prompt and S.phase == "summon":
  action = ("summon", prompt)
elif prompt:
  action = ("farewell",) if prompt.strip().lower() in END_WORDS else ("ask", prompt)


# ------------------------------------------------------------
# 口寄せ
# ------------------------------------------------------------
def clean_name(text):
  """「枝野幸男さん呼んで」のような書き方から名前だけ取り出す"""
  text = core.normalize_name(text)
  text = re.sub(r"(を|の)?(呼んで|よんで|お願い|おねがい|召喚|口寄せ).*$", "", text)
  text = re.sub(r"(さん|氏|議員|先生|総理|大臣|代表)$", "", text)
  return text


def summon(raw):
  speaker = clean_name(raw)
  t_start = time.time()
  with live:
    post("user", raw)
    stories = st.container()   # タコの身の上話が順に積み上がる
    status = st.empty()        # その下に進捗バー
    with stories:
      if not speaker:
        post("tako", tako("名前が読み取れなかったタコ〜。フルネームの漢字だけ書いてみてタコ。"))
        return

      if itako.is_registered(speaker):
        post("tako", tako(f"ぬぬぬ…『{speaker}』の魂は霊界DBに登録済みタコ！すぐ降ろすタコ〜！"))
      else:
        post("tako", tako(f"『{speaker}』はまだ霊界DBにいないタコ。永田町の会議録から巻物をたぐり寄せるタコ〜！待ってる間、オラの身の上話でも聞くタコ。"))
        bar = status.progress(0.0, text="📜 巻物をたぐり寄せ中…")
        story_i, saved, total = 0, 0, 0
        try:
          for fetched, total, saved in itako.register(speaker):
            if story_i < len(core.TAKO_STORIES):
              post("tako", tako(core.TAKO_STORIES[story_i]))
              story_i += 1
            bar.progress(fetched / total, text=f"📜 巻物 {fetched} / {total} 本（記憶の欠片 {saved} 個）")
        except Exception as e:  # noqa: BLE001
          status.empty()
          logger.exception("会議録の取得で失敗")
          post("tako", tako("ぎゃっ！永田町との通信が途切れたタコ…。もう一回名前を書いてみてタコ。"))
          return
        status.empty()
        if saved == 0:
          post("tako", tako(f"むむっ…『{speaker}』の国会発言が見つからなかったタコ。漢字が合ってるか確かめて、もう一回書くタコ〜！"))
          return
        post("tako", tako(f"ふぅ、巻物 {total} 本ぜんぶ読み終えたタコ！記憶の欠片 {saved} 個、吸盤にしっかり貼りついたタコ。"))

      profile = itako.load_profile(speaker)
      if profile is None:
        post("tako", tako("最後に、記録をぜんぶ眺めて『魂のカルテ』を書いてるタコ。この人が何を大事にしてる人なのか、吸盤で読み解いてるタコ…"))
        with status.container(), st.spinner("📜 魂のカルテを執筆中…"):
          try:
            t_prof = time.time()
            profile = itako.build_profile(speaker)
            itako.register_timings = {**getattr(itako, "register_timings", {}), "カルテ作成": time.time() - t_prof}
          except Exception as e:  # noqa: BLE001
            post("tako", oops("カルテ作りで墨を吐いちゃったタコ。", e))
            return

  timings = {**getattr(itako, "register_timings", {}), "口寄せ全体": time.time() - t_start}
  timing = " / ".join(f"{k} {v:.1f}秒" for k, v in timings.items())
  timing += f" / 起動 {getattr(itako, 'startup_sec', 0):.1f}秒（初回のみ）"
  itako.register_timings = {}
  logger.info("口寄せ %s %s", speaker, timing)
  S.update(phase="talk", speaker=speaker, profile=profile, history=[], last_turn=None)
  add_tako(
      tako(
          f"降霊完了タコ！🕯️ {speaker}さんが降りてきたタコ。"
          "この人は国会の記録から再現した霊で、本人そのものじゃないタコ。"
          "政策の賛否だけじゃなく『なぜそう考えるのか』を聞くと面白いタコよ〜。"
          "困ったら下の『🐙 タコに頼む』を押すタコ。"
      ),
      timing=timing,
  )


# ------------------------------------------------------------
# 禁句：霊力が乱れて、ランダムに誰かが降りてくる
# ------------------------------------------------------------
def ng_disturb(raw, word):
  with live:
    post("user", raw)
    post("tako", tako(f"ぎゃーっ！？い、今『{word}』って言ったタコ！？それはオラの前では禁句タコ…！れ、霊力が…乱れ…る……"))
    others = [p for p in itako.summoned_speakers() if p != S.speaker]
    if others and random.random() < 0.7:
      new = random.choice(others)
      profile = itako.load_profile(new)
      post("tako", tako(
          f"……あれ？降りてきたのは{new}さんタコ！？呼んでないのに混線しちゃったタコ〜。"
          "せっかくだから、このまま話してみるタコ？（戻したいときは『🐙 タコに頼む』→『別の人を呼ぶ』タコ）"
      ))
      S.update(phase="talk", speaker=new, profile=profile, history=[], last_turn=None)
      return
    name, line = random.choice(core.STRAY_SPIRITS)
    post("spirit", line, speaker=name)
    if S.speaker:
      post("tako", tako(f"ふぅ…{name}にはなんとかお帰りいただいたタコ。{S.speaker}さんはまだいるタコ、続きをどうぞタコ。"))
    else:
      post("tako", tako(f"ふぅ…{name}にはなんとかお帰りいただいたタコ。気を取り直して、呼びたい政治家の名前を書くタコ。"))


# ------------------------------------------------------------
# 対話・儀式
# ------------------------------------------------------------
def ask(question):
  user_msg = {"kind": "user", "text": question}
  idx = len(S.messages)
  with live:
    render_message(user_msg, idx)
    with st.chat_message("politician", avatar=AVATARS["politician"]), st.container(key=f"bubble_politician_{idx + 1}"):
      t0 = time.time()
      try:
        with st.spinner("🐙 霊波を受信中タコ…"):
          turn = itako.prepare_turn(S.speaker, S.profile, question, S.history)
        st.caption(f"🎙️ {S.speaker}　{gauge(turn.level)}")
        st.write_stream(itako.stream_reply(turn, on_retry=lambda msg: st.toast(msg, icon="🐙")))
      except Exception as e:  # noqa: BLE001
        st.markdown(oops("ぎゃっ！", e))
        st.stop()  # 失敗した質問は履歴に残さない
  # 番号は stream_reply の最後に 1, 2, 3… と振り直されている。直後の rerun でリンク付きで描き直す
  timing = format_timing(turn, time.time() - t0)
  logger.info("返答 %s", timing)
  S.questions += 1
  S.messages += [user_msg, {
      "kind": "politician", "speaker": S.speaker, "text": turn.answer, "level": turn.level,
      "sources": turn.sources, "cited": turn.cited, "timing": timing,
  }]
  S.history += [{"role": "user", "text": question}, {"role": "model", "text": turn.answer}]
  S.last_turn = {"question": question, "answer": turn.answer, "sources": turn.sources}


def saniwa():
  t = S.last_turn
  with live, st.spinner("🔍 審神者タコが霊波を見極め中…"):
    try:
      verdict = itako.saniwa(S.speaker, t["question"], t["answer"], t["sources"])
    except Exception as e:  # noqa: BLE001
      add_tako(oops("見極めの途中で墨を吐いちゃったタコ。", e))
      return
  # 審神者は返答で引用されなかった記録にも触れるので、言及された番号を拾って対応表を出す。
  # 番号は返答と同じ並び（sources は返答の引用順に並べ替え済み）なので振り直さない
  numbers = core.cited_numbers(verdict, len(t["sources"])) or list(range(1, len(t["sources"]) + 1))
  verdict = core.CITE_PATTERN.sub(
      lambda m: "".join(f"[{x}]" for x in core._cite_tokens(m.group(1))), verdict
  )
  add_tako("**🔍 審神者タコの見極め**\n\n" + verdict, sources=t["sources"], cited=sorted(numbers))


def farewell():
  speaker = S.speaker
  if S.history:
    with live, st.spinner("🕯️ お別れの儀をとりおこない中…"):
      try:
        add_tako("**🕯️ お別れの儀**\n\n" + itako.farewell(speaker, S.history))
      except Exception as e:  # noqa: BLE001
        add_tako(oops("儀式の途中で墨を吐いちゃったタコ。", e))
  back_to_summon(tako(f"{speaker}さんは霊界へ戻っていったタコ。") + "\n\n" + ASK_NEXT)


if action:
  kind = action[0]
  if kind == "ng":
    ng_disturb(action[1], action[2])
  elif kind == "summon":
    summon(action[1])
  elif kind == "ask":
    ask(action[1])
  elif kind == "saniwa" and S.last_turn:
    saniwa()
  elif kind == "farewell":
    farewell()
  elif kind == "switch":
    back_to_summon(tako(f"{S.speaker}さんには一旦お帰りいただいたタコ。") + "\n\n" + ASK_NEXT)
  st.rerun()
