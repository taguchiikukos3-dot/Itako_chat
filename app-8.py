"""🐙 イタコ蛸の口寄せ所（Streamlit 版）

起動: streamlit run app.py
タコの画像: このファイルと同じ場所に tako.png（または .jpg / .webp）を置く
"""

import logging
import os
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
logger = logging.getLogger("itako")
logging.basicConfig(level=logging.INFO)
END_WORDS = {"終了", "おわり", "終わり", "exit", "quit", "さようなら", "またね"}

HERE = Path(__file__).parent
TAKO_PATH = next(
    (HERE / f"tako.{ext}" for ext in ("png", "jpg", "jpeg", "webp") if (HERE / f"tako.{ext}").exists()),
    None,
)

st.set_page_config(
    page_title="イタコ蛸の口寄せ所", page_icon="🐙", layout="centered",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def prepare_tako_image(path_str, mtime):
  """タコ画像の白い余白を切り落とし、背景が透過していなければ白背景を抜く。

  - すでに透過している画像は、余白を切るだけ
  - 白背景の画像は、四隅からつながっている白い領域だけを背景とみなして抜く
    （着物の白など、絵の内側の白は残す）
  - 背景との境目は「白を透明に置き換える」処理で、ふわっとした輪郭を保つ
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

    # 背景に接する幅8px の帯だけ、白を透明に置き換える
    near = np.asarray(Image.fromarray(bg.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(17))) > 0
    band = near & ~bg
    rgba = np.asarray(img).astype(np.float32)
    rgb = rgba[..., :3]
    a = (255 - rgb).max(axis=2) / 255  # 白からどれだけ離れているか
    soft_rgb = 255 - (255 - rgb) / np.maximum(a, 1e-3)[..., None]
    rgb[band] = soft_rgb[band]
    alpha = np.full(bg.shape, 255.0)
    alpha[band] = a[band] * 255
    alpha[bg] = 0
    rgba[..., :3] = np.clip(rgb, 0, 255)
    rgba[..., 3] = alpha
    img = Image.fromarray(rgba.astype(np.uint8), "RGBA")

  # 余白を切り落とす（タコを大きく見せる）
  bbox = img.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox()
  if bbox:
    pad = 16
    img = img.crop((
        max(0, bbox[0] - pad), max(0, bbox[1] - pad),
        min(img.width, bbox[2] + pad), min(img.height, bbox[3] + pad),
    ))
  buf = io.BytesIO()
  img.save(buf, format="PNG")
  return buf.getvalue()


TAKO_IMAGE = None
if TAKO_PATH:
  try:
    TAKO_IMAGE = prepare_tako_image(str(TAKO_PATH), TAKO_PATH.stat().st_mtime)
  except Exception:  # noqa: BLE001  画像処理に失敗しても元画像で表示する
    TAKO_IMAGE = TAKO_PATH.read_bytes()

AVATARS = {
    "user": "🧑",
    "politician": "🎙️",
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
  t0 = time.time()
  def model_list(key):
    value = get_secret(key)
    return [m.strip() for m in value.split(",") if m.strip()] if value else None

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


def back_to_summon(message):
  S.update(phase="summon", speaker="", profile=None, history=[], last_turn=None)
  add_tako(message)


# ------------------------------------------------------------
# 表示部品
# ------------------------------------------------------------
def gauge(level):
  return f"霊力 {'🔮' * level}{'・' * (5 - level)}　（質問に近い発言記録の多さ）"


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


def render_message(m):
  with st.chat_message(m["kind"], avatar=AVATARS[m["kind"]]):
    sources = m.get("sources") or []
    if m["kind"] == "politician":
      st.caption(f"🎙️ {m['speaker']}　{gauge(m['level'])}")
      if m["level"] == 0:
        st.caption(tako("むむ…この話題の霊波はかなり弱いタコ。ここからは本人の価値観からの推測が多めになるタコ。"))
    if m.get("log"):
      with st.expander("🕯️ 口寄せのようす"):
        st.markdown("\n\n".join(m["log"]))
    st.markdown(linkify(m["text"], sources))
    if m["kind"] == "politician" and not m["cited"] and "[カルテ]" not in m["text"]:
      st.caption(tako("今の返答、記録からの引用がひとつもないタコ。推測混じりかもしれないから、『審神者』で確かめるのがおすすめタコ。"))
    render_sources(sources, m.get("cited") or [])
    if DEBUG and m.get("timing"):
      st.caption("⏱ " + m["timing"])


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


def add_tako(text, **extra):
  S.messages.append({"kind": "tako", "text": text, **extra})


@st.dialog("📜 魂のカルテ", width="large")
def show_profile():
  st.markdown(core.profile_to_markdown(S.speaker, S.profile))
  st.caption(
      f"国会での発言 {S.profile.get('_built_from', '?')} チャンクから、タコが吸盤で読み解いたカルテです。本人の公式見解ではありません。"
  )


# ------------------------------------------------------------
# ヘッダー：タコをど真ん中に
# ------------------------------------------------------------
st.markdown(
    """
<style>
  [data-testid="stSidebarCollapsedControl"] { display: none; }
  .itako-title { text-align: center; margin: 0.2rem 0 0; }
  .itako-sub { text-align: center; opacity: 0.7; font-size: 0.85rem; margin-bottom: 1.5rem; }
</style>
""",
    unsafe_allow_html=True,
)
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
for m in S.messages:
  render_message(m)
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
if prompt and S.phase == "summon":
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
  S.messages.append({"kind": "user", "text": raw})
  speaker = clean_name(raw)
  with live:
    render_message(S.messages[-1])
    with st.chat_message("tako", avatar=AVATARS["tako"]):
      if not speaker:
        add_tako(tako("名前が読み取れなかったタコ〜。フルネームの漢字だけ書いてみてタコ。"))
        return
      log = []
      t_start = time.time()

      def say(text):
        log.append(text)
        st.markdown(text)

      if itako.is_registered(speaker):
        say(tako(f"ぬぬぬ…『{speaker}』の魂は霊界DBに登録済みタコ！すぐ降ろすタコ〜！"))
      else:
        say(tako(f"『{speaker}』はまだ霊界DBにいないタコ。永田町の会議録から巻物をたぐり寄せるタコ〜！待ってる間、オラの身の上話でも聞くタコ。"))
        bar = st.progress(0.0, text="📜 巻物をたぐり寄せ中…")
        story_i, saved = 0, 0
        try:
          for fetched, total, saved in itako.register(speaker):
            if story_i < len(core.TAKO_STORIES):
              say(tako(core.TAKO_STORIES[story_i]))
              story_i += 1
            bar.progress(fetched / total, text=f"📜 巻物 {fetched} / {total} 本（記憶の欠片 {saved} 個）")
        except Exception as e:  # noqa: BLE001
          add_tako(tako(f"ぎゃっ！通信エラーで霊力が途切れたタコ…（{e}）もう一回名前を書いてみてタコ。"), log=log)
          return
        if saved == 0:
          add_tako(tako(f"むむっ…『{speaker}』の国会発言が見つからなかったタコ。漢字が合ってるか確かめて、もう一回書くタコ〜！"), log=log)
          return

      profile = itako.load_profile(speaker)
      if profile is None:
        with st.spinner("📜 魂のカルテを執筆中…"):
          say(tako("最後に、記録をぜんぶ眺めて『魂のカルテ』を書いてるタコ。この人が何を大事にしてる人なのか、吸盤で読み解いてるタコ…"))
          try:
            t_prof = time.time()
            profile = itako.build_profile(speaker)
            itako.register_timings = {**getattr(itako, "register_timings", {}), "カルテ作成": time.time() - t_prof}
          except Exception as e:  # noqa: BLE001
            add_tako(oops("カルテ作りで墨を吐いちゃったタコ。", e), log=log)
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
      log=log,
      timing=timing,
  )


# ------------------------------------------------------------
# 対話・儀式
# ------------------------------------------------------------
def ask(question):
  user_msg = {"kind": "user", "text": question}
  with live:
    render_message(user_msg)
    with st.chat_message("politician", avatar=AVATARS["politician"]):
      t0 = time.time()
      try:
        with st.spinner("🐙 霊波を受信中タコ…"):
          turn = itako.prepare_turn(S.speaker, S.profile, question, S.history)
        st.caption(f"🎙️ {S.speaker}　{gauge(turn.level)}")
        st.write_stream(itako.stream_reply(turn, on_retry=lambda msg: st.toast(msg, icon="🐙")))
      except Exception as e:  # noqa: BLE001
        st.markdown(oops("ぎゃっ！", e))
        st.stop()  # 失敗した質問は履歴に残さない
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
  # 審神者は返答で引用されなかった記録にも触れるので、言及された番号を拾って対応表を出す
  numbers = core.cited_numbers(verdict, len(t["sources"])) or list(range(1, len(t["sources"]) + 1))
  add_tako("**🔍 審神者タコの見極め**\n\n" + verdict, sources=t["sources"], cited=numbers)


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
  if kind == "summon":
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
