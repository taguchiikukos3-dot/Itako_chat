"""🐙 イタコ蛸の口寄せ所（Streamlit 版）

起動: streamlit run app.py
"""

import os
import re

import streamlit as st

import itako_core as core
from itako_core import tako

# 1セッションで聞ける質問の上限（API 利用料の暴走防止。リロードでリセットされる簡易版）
MAX_QUESTIONS = int(os.environ.get("ITAKO_MAX_QUESTIONS", "30"))
AVATARS = {"user": "🧑", "politician": "🎙️", "tako": "🐙"}

st.set_page_config(page_title="イタコ蛸の口寄せ所", page_icon="🐙", layout="centered")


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
    st.error("GEMINI_API_KEY が設定されていないタコ。.streamlit/secrets.toml に書いてね。")
    st.stop()
  return core.Itako(api_key, get_secret("ITAKO_DATA_DIR", "./kokkai_data"))


def reset_session(speaker="", profile=None, messages=None):
  st.session_state.update(
      speaker=speaker,
      profile=profile,
      messages=messages or [],  # 画面表示用
      history=[],               # モデルに渡す会話（本人とのやりとりのみ）
      last_turn=None,           # 審神者用
      ended=False,
  )


if "speaker" not in st.session_state:
  reset_session()
  st.session_state.questions = 0

itako = get_itako()
S = st.session_state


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


def render_sources(sources, numbers, title="📜 根拠にした発言記録"):
  """[番号] と会議録の対応表。抜粋は開閉式で読める"""
  if not numbers:
    return
  lines = []
  for n in numbers:
    m = sources[n - 1]["meta"]
    lines.append(f"**[{n}]** {m['date']} {m['house']} {m['meeting']}（{m['role']}） [会議録を開く]({m['url']})")
  st.markdown(f"<small>{title}</small>", unsafe_allow_html=True)
  st.caption("  \n".join(lines))
  with st.expander("発言の抜粋を読む"):
    for n in numbers:
      s = sources[n - 1]
      st.markdown(f"**[{n}]** {s['meta']['date']} {s['meta']['meeting']}")
      st.caption(s["doc"])


def render_message(m):
  with st.chat_message(m["kind"], avatar=AVATARS[m["kind"]]):
    sources = m.get("sources") or []
    if m["kind"] == "politician":
      st.caption(gauge(m["level"]))
      if m["level"] == 0:
        st.caption(tako("むむ…この話題の霊波はかなり弱いタコ。ここからは本人の価値観からの推測が多めになるタコ。"))
    st.markdown(linkify(m["text"], sources))
    if m["kind"] == "politician" and not m["cited"] and "[カルテ]" not in m["text"]:
      st.caption(tako("今の返答、記録からの引用がひとつもないタコ。推測混じりかもしれないから、『審神者』で確かめるのがおすすめタコ。"))
    render_sources(sources, m.get("cited") or [])


def add_tako(text, sources=None, cited=None):
  S.messages.append({"kind": "tako", "text": text, "sources": sources or [], "cited": cited or []})


# ------------------------------------------------------------
# サイドバー（クリックの受け付けだけ。重い処理は本文側でやる）
# ------------------------------------------------------------
with st.sidebar:
  st.markdown("### 🕯️ 口寄せ")
  with st.form("summon", clear_on_submit=False):
    name_input = st.text_input("呼び出す政治家（フルネーム）", placeholder="例：山田太郎")
    summon_clicked = st.form_submit_button("口寄せする", type="primary", width="stretch")

  active = bool(S.speaker) and not S.ended
  st.markdown("### 🐙 タコおすすめの問い")
  quick_q = None
  for q in core.DEEP_QUESTIONS:
    if st.button(q, disabled=not active, width="stretch"):
      quick_q = q

  st.markdown("### 🔮 儀式")
  saniwa_clicked = st.button(
      "🔍 審神者：今の返答は本物？", disabled=not (active and S.last_turn), width="stretch"
  )
  farewell_clicked = st.button(
      "🕯️ お別れの儀（ふりかえり）", disabled=not (active and S.history), width="stretch"
  )
  st.caption(f"この口寄せ所で聞けるのは1回の来訪で {MAX_QUESTIONS} 問までタコ（残り {MAX_QUESTIONS - S.questions} 問）")


# ------------------------------------------------------------
# ヘッダー
# ------------------------------------------------------------
st.title("🐙 イタコ蛸の口寄せ所")
st.caption("国会会議録から再現した「霊」との対話です。本人の発言そのものではありません。")

tab_chat, tab_profile = st.tabs(["💬 対話の間", "📜 魂のカルテ"])


# ------------------------------------------------------------
# 口寄せ処理
# ------------------------------------------------------------
def summon(name):
  speaker = core.normalize_name(name)
  if not speaker:
    st.warning(tako("名前が入ってないタコ〜！フルネームの漢字で頼むタコ。"))
    return

  with st.status(f"🕯️ {speaker} を口寄せ中タコ…", expanded=True) as status:
    if itako.is_registered(speaker):
      st.write(tako(f"ぬぬぬ…『{speaker}』の魂は霊界DBに登録済みタコ！すぐ降ろすタコ〜！"))
    else:
      st.write(tako(f"『{speaker}』はまだ霊界DBにいないタコ。永田町の会議録から巻物をたぐり寄せるタコ〜！"))
      bar = st.progress(0.0, text="📜 巻物をたぐり寄せ中…")
      story_i, saved = 0, 0
      try:
        for fetched, total, saved in itako.register(speaker):
          if story_i < len(core.TAKO_STORIES):
            st.write(tako(core.TAKO_STORIES[story_i]))
            story_i += 1
          bar.progress(fetched / total, text=f"📜 巻物 {fetched} / {total} 本（記憶の欠片 {saved} 個）")
      except Exception as e:  # noqa: BLE001
        status.update(label="通信エラー", state="error")
        st.write(tako(f"ぎゃっ！通信エラーで霊力が途切れたタコ…（{e}）"))
        return
      if saved == 0:
        status.update(label="見つからなかったタコ", state="error")
        st.write(tako(f"むむっ…『{speaker}』の国会発言が見つからなかったタコ。漢字が合ってるか確かめるタコ〜！"))
        return

    profile = itako.load_profile(speaker)
    if profile is None:
      st.write(tako("最後に、記録をぜんぶ眺めて『魂のカルテ』を書いてるタコ。この人が何を大事にしてる人なのか、吸盤で読み解いてるタコ…"))
      try:
        profile = itako.build_profile(speaker)
      except Exception as e:  # noqa: BLE001
        status.update(label="カルテ作りに失敗", state="error")
        st.write(tako(f"カルテ作りで墨を吐いちゃったタコ…（{e}）もう一回呼んでみてタコ。"))
        return
    status.update(label=f"降霊完了タコ！ {speaker}さんが降りてきたタコ", state="complete", expanded=False)

  reset_session(speaker, profile, [{
      "kind": "tako",
      "text": tako(
          f"{speaker}さんを口寄せしたタコ。この人は国会の記録から再現した霊タコ。"
          "本人そのものじゃないから、気になったら『審神者』で確かめるタコ。"
          "政策の賛否だけじゃなく『なぜそう考えるのか』を聞くと面白いタコよ〜"
      ),
  }])
  st.rerun()


with tab_chat:
  if summon_clicked:
    summon(name_input)

  if saniwa_clicked and S.last_turn:
    with st.spinner("🔍 審神者タコが霊波を見極め中…"):
      try:
        t = S.last_turn
        verdict = itako.saniwa(S.speaker, t["question"], t["answer"], t["sources"])
        # 審神者は返答で引用されなかった記録にも触れるので、言及された番号を拾って対応表を出す
        numbers = core.cited_numbers(verdict, len(t["sources"])) or list(range(1, len(t["sources"]) + 1))
        add_tako("**🔍 審神者タコの見極め**\n\n" + verdict, t["sources"], numbers)
      except Exception as e:  # noqa: BLE001
        add_tako(tako(f"見極めの途中で墨を吐いちゃったタコ…（{e}）"))

  if farewell_clicked and S.history:
    with st.spinner("🕯️ お別れの儀をとりおこない中…"):
      try:
        add_tako("**🕯️ お別れの儀**\n\n" + itako.farewell(S.speaker, S.history))
        add_tako(tako(f"{S.speaker}さんは霊界へ戻っていったタコ。またいつでも呼ぶタコ〜！"))
        S.ended = True
      except Exception as e:  # noqa: BLE001
        add_tako(tako(f"儀式の途中で墨を吐いちゃったタコ…（{e}）"))

  if not S.speaker:
    st.markdown(
        """
```
    ＿＿＿
   ／   ＼
  ｜ ◉ ◉ ｜  ＜ イタコ蛸の口寄せ所へようこそタコ〜！
   ＼ ＿＿ ／   ＜ 左のメニューから、呼びたい政治家の名前を入れるタコ
  ／｜ ｜ ｜＼
```
"""
    )

  for m in S.messages:
    render_message(m)


with tab_profile:
  st.markdown(core.profile_to_markdown(S.speaker, S.profile))
  if S.profile:
    st.caption(
        f"国会での発言 {S.profile.get('_built_from', '?')} チャンクから、タコが吸盤で読み解いたカルテです。本人の公式見解ではありません。"
    )


# ------------------------------------------------------------
# 対話
# ------------------------------------------------------------
if not S.speaker:
  placeholder, disabled = "まずは左で政治家を口寄せするタコ", True
elif S.ended:
  placeholder, disabled = "霊界へ戻ったタコ。また口寄せしてね", True
elif S.questions >= MAX_QUESTIONS:
  placeholder, disabled = "今日の霊力を使い果たしたタコ…", True
else:
  placeholder, disabled = f"{S.speaker}さんに聞いてみる", False

prompt = st.chat_input(placeholder, disabled=disabled) or (quick_q if not disabled else None)

if prompt:
  S.questions += 1
  user_msg = {"kind": "user", "text": prompt}
  S.messages.append(user_msg)
  with tab_chat:
    render_message(user_msg)
    with st.chat_message("politician", avatar=AVATARS["politician"]):
      try:
        with st.spinner("🐙 霊波を受信中タコ…"):
          turn = itako.prepare_turn(S.speaker, S.profile, prompt, S.history)
        st.caption(gauge(turn.level))
        if turn.level == 0:
          st.caption(tako("むむ…この話題の霊波はかなり弱いタコ。ここからは本人の価値観からの推測が多めになるタコ。"))
        st.write_stream(itako.stream_reply(turn))
        # 出典リンク付きの表示は、直後の st.rerun() で render_message が描き直す
      except Exception as e:  # noqa: BLE001
        st.markdown(tako(f"ぎゃっ！霊波が途切れたタコ…（{e}）"))
        S.messages.pop()  # 失敗した質問は履歴に残さない
        S.questions -= 1
        st.stop()

  S.messages.append({
      "kind": "politician", "text": turn.answer, "level": turn.level,
      "sources": turn.sources, "cited": turn.cited,
  })
  S.history += [{"role": "user", "text": prompt}, {"role": "model", "text": turn.answer}]
  S.last_turn = {"question": prompt, "answer": turn.answer, "sources": turn.sources}
  st.rerun()  # サイドバーのボタン状態（審神者など）を更新する
