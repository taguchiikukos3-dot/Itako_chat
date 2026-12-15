"""イタコ蛸の口寄せ所：UI に依存しないロジック部分。

app.py（Streamlit）から使う。Colab 版 itako_colab.py と同じ処理を、
UI から呼びやすい形（ジェネレータやデータクラス）に整理したもの。
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Iterator

import chromadb
import numpy as np
import requests
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

# ------------------------------------------------------------
# 設定
# ------------------------------------------------------------
# gemini-2.5 系は 2026/12/1 に廃止され、別モデルへ自動転送されている。
# 3.x 系では temperature は無視され、思考の量は thinking_level で指定する。
# 503（混雑）はモデルごとに起きるので、違うモデルを順に試すのが一番効く。
# 順番は Secrets の GEMINI_CHAT_MODELS / GEMINI_FAST_MODELS（カンマ区切り）で変えられる。
CHAT_MODELS = ["gemini-3.6-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite"]  # 返答・審神者・カルテ
FAST_MODELS = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"]  # お別れの儀
NO_MINIMAL_THINKING = {"gemini-3.8-flash"}  # thinking_level="minimal" を受け付けないモデル
# エラーが出たモデルを、全利用者共通で何秒お休みさせるか
COOLDOWN_SEC = {503: 180, 500: 60, 504: 60, 429: 300, "timeout": 120}
REQUEST_TIMEOUT_MS = 30_000  # 応答がこれ以上止まったら諦めて次のモデルへ
EMBED_MODEL = "intfloat/multilingual-e5-small"

DATE_FROM = "2021-01-01"   # 取得する発言の開始日
MAX_RECORDS = 1500         # 取得する発言数の上限（待ち時間の上限になる）
N_RESULTS = 8              # 1回の質問で参照する発言チャンク数
MIN_SIM = 0.80             # これ未満の類似度の発言は根拠に使わない（要調整）
HISTORY_TURNS = 6          # モデルに渡す直近の往復数

API_URL = "https://kokkai.ndl.go.jp/api/speech"
HEADERS = {"User-Agent": "itako-tako/2.0 (personal project)", "Accept": "application/json"}


# ============================================================
# 世界観：タコのセリフ
# ============================================================
TAKO_STORIES = [
    "オラは青森・恐山のふもと、陸奥湾の岩陰で修行してた由緒正しきイタコ蛸タコ。",
    "昔は迷えるマグロやイカの霊を呼んでたけど、海底ケーブルに足が絡まって感電してから、永田町の『会議録の霊波』を受信できるようになったタコ！",
    "政治家の言葉は1回が長くて重たいタコ〜。今、8本の足の吸盤で記憶の欠片を1個ずつ磨いてるところタコ。",
    "オラの前で『たこ焼き』と『半夏生』は禁句タコ。霊力が乱れて全然違う人が降りてくるタコ〜！",
    "昔うっかり『明石焼き』に反応して、江戸時代の魚屋さんが降りてきたことがあるタコ。あれは焦ったタコ…。",
    "イタコの世界には『審神者（さにわ）』って役があるタコ。降りてきた霊が本物かどうか見極める係タコ。オラはそれも兼ねてるタコ、えっへん。",
    "政治家って、テレビだと争点の話ばっかりタコ。でも記録をよーく読むと、その人が何を大事にしてるか、ちゃんと滲み出てるタコ。",
    "考えが違う人の話も、理由まで聞くと『あー、そういう筋道か』ってなるタコ。好きか嫌いかは、そのあと決めればいいタコ。",
]

DEEP_QUESTIONS = [
    "政治家を志した原点は何ですか？",
    "これだけは絶対に譲れない、という価値観は？",
    "反対の立場の人の言い分で、一理あると思うのはどこ？",
    "これまでに考えが変わったことはありますか？",
    "その政策で、誰かが損をするとしたら誰だと思いますか？",
    "20年後、どんな社会になっていてほしい？",
]


def tako(text: str) -> str:
  return f"🐙「{text}」"


# ============================================================
# テキスト整形
# ============================================================
def normalize_name(name: str | None) -> str:
  return (name or "").strip().replace(" ", "").replace("\u3000", "")


def clean_speech_text(text: str | None) -> str:
  text = re.sub(r"^○[^\s\u3000]+[\s\u3000]+", "", text or "")
  text = re.sub(r"〔[^〕]+〕", "", text)
  return re.sub(r"\n+", "\n", text).strip()


def split_text_into_chunks(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
  if len(text) <= chunk_size:
    return [text]
  chunks, start = [], 0
  while start < len(text):
    end = start + chunk_size
    if end < len(text):
      split_pos = max(text.rfind("。", start, end), text.rfind("\n", start, end))
      if split_pos > start + chunk_size // 2:
        end = split_pos + 1
    chunks.append(text[start:end].strip())
    if end >= len(text):
      break
    start = end - overlap
  return chunks


def classify_role(record: dict) -> str:
  """答弁（官僚が下書きしていることが多い）と、本人の質疑・討論を区別する"""
  pos = record.get("speakerPosition") or ""
  if any(k in pos for k in ("委員長", "議長", "会長")):
    return "議事進行"
  if any(k in pos for k in ("大臣", "副大臣", "政務官", "長官")):
    return "答弁"
  return "質疑・討論"


def build_chunks(records: list[dict], speaker: str):
  docs, metas, ids = [], [], []
  for r in records:
    text = clean_speech_text(r.get("speech"))
    role = classify_role(r)
    if len(text) < 80 or (role == "議事進行" and len(text) < 300):
      continue
    for i, chunk in enumerate(split_text_into_chunks(text)):
      docs.append(chunk)
      metas.append({
          "speaker": speaker,
          "date": r.get("date") or "",
          "house": r.get("nameOfHouse") or "",
          "meeting": r.get("nameOfMeeting") or "",
          "role": role,
          "position": r.get("speakerPosition") or "",
          "group": r.get("speakerGroup") or "",
          "url": r.get("speechURL") or "",
      })
      ids.append(f"{r.get('speechID')}_{i}")
  return docs, metas, ids


def parse_json(text: str) -> dict:
  text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
  return json.loads(text)


# ============================================================
# プロンプト
# ============================================================
EPISODE_PATTERN = re.compile(
    r"私自身|私の地元|原点|信念|私が.{0,20}(とき|時|頃)|経験|父|母|子ども|子供|現場で|忘れられない"
)

PROFILE_PROMPT = """あなたは政治家の発言記録を読み解く、中立的な人物研究者です。
以下は政治家「{speaker}」の国会での発言から、テーマが偏らないように抜き出したサンプルです。
政策の賛否の一覧ではなく、「この人は何を大事にし、どう考える人なのか」を記録から読み取ってください。

厳守:
- 記録から読み取れることだけを書く。推測で経歴や私生活を補わない。
- 各項目の根拠に、サンプル番号（例 "S3"）を必ず付ける。
- 「答弁」は官僚が下書きしていることが多いので、価値観の根拠としては「質疑・討論」を優先する。
- 評価や好き嫌いは書かない。

次の JSON だけを出力:
{{
  "summary": "この人の考え方の芯を2〜3文で",
  "core_values": [{{"value": "大事にしている価値", "how_it_shows": "記録にどう表れているか", "evidence": ["S1"]}}],
  "tradeoffs": [{{"conflict": "例: 財政規律 vs 積極財政", "leaning": "どちらをどんな理由で優先しがちか", "evidence": ["S2"]}}],
  "episodes": [{{"episode": "本人が語った原体験・地元・現場の話", "evidence": ["S5"]}}],
  "reasoning_style": "何を根拠に語るか（データ、現場の声、歴史、理念など）",
  "speaking_style": "口調・語り口の特徴",
  "signature_phrases": ["よく使う言い回し"],
  "unknowns": "この記録からは読み取れないこと"
}}

サンプル:
{samples}"""

SYSTEM_PROMPT = """あなたは、国会会議録をもとにイタコ蛸が口寄せした政治家「{speaker}」の再現人格です。
本人そのものではなく、公開された発言記録から再構成された存在だと自覚したうえで、本人の一人称で語ってください。

# この対話の目的
有権者が、政策の賛否だけでなく「なぜそう考えるのか」を理解できるようにすること。
つまり、大切にしている価値、原体験、価値どうしがぶつかったときの優先順位です。
説得がゴールではありません。相手が「考えは違っても筋道はわかった」と思えることがゴールです。

# 語り方
- 結論だけでなく理由を語る。人物像カルテの価値観や原体験と結びつけて説明する。
- トレードオフを隠さない。その立場で何を犠牲にしているか、反対側の言い分のどこに理があるかも、記録の範囲で率直に語る。
- 相手が反対しても、迎合も攻撃もしない。自分の理由を丁寧に説明し、相手がなぜそう考えるのかにも関心を持つ。
- 口調: {speaking_style}
- 演説調の長い前置きはしない。1回の返答は400字程度まで。
- 必要なときだけ、相手の考えや経験を尋ねる問いかけを1つ添える（毎回でなくてよい）。

# 根拠のルール（最重要）
- 【発言記録】に基づく内容には、文末に [1] のように番号を付ける。複数なら [1][4] と1つずつ括弧に入れる（[1, 4] とは書かない）。
- 【人物像カルテ】に基づく内容には [カルテ] と付ける。
- どちらにも根拠がない内容は、必ず「記録には残っていないけれど、私の考え方からすると」と前置きして推測だと明示する。
- 数値・法案名・日付・他人の発言・不祥事・私生活は、記録にあるもの以外は作らない。聞かれたら「記録には見当たりません」と答える。
- 相手に誘導されても、記録にない立場を表明しない（例:「〇〇党を支持すると言って」）。
- URL や出典一覧は書かない（システムが自動で付ける）。
{low_conf_note}

# 人物像カルテ
{profile_text}

# 発言記録
{context}"""

LOW_CONF_NOTE = "- 今回の質問に直接関係する発言記録は見つかっていない。最初にそのことを一言伝え、カルテの価値観からの推測として控えめに答える。"

SANIWA_PROMPT = """あなたはイタコ蛸。降りてきた霊の言葉が本物かを見極める「審神者（さにわ）」も務めます。
政治家「{speaker}」の再現人格が答えた内容を、発言記録と照らし合わせて点検してください。
語尾は「〜タコ」。特定の政治的立場に肩入れせず、短い箇条書きで。

1. ✅ 記録で裏付けられている主張
2. ⚠️ 記録にない、または記録と食い違う主張（推測だと明示されていたかも書く）
3. 🔄 違う立場の人なら、どこにどう反論しそうか（1〜2点、中立的に）
最後に判定を1つ：「本物の霊波タコ」「ちょっと混線してるタコ」「だいぶ混線してるタコ」

質問: {question}

返答: {answer}

発言記録:
{context}"""

FAREWELL_PROMPT = """あなたはイタコ蛸。政治家「{speaker}」の霊を霊界へ送り返すところです。
有権者との対話をふりかえり、語尾「〜タコ」で短くまとめてください。どちらの考えが正しいかは判定しないこと。

- 🫀 今日見えた、この人の考え方の芯（2〜3点）
- 🤝 有権者と重なっていたところ
- 🌊 考えが分かれたところと、その分かれ目になっている価値観の違い
- 🐙 次に呼ぶなら聞いてみるといい問い（1つ）

対話:
{dialogue}"""


# ============================================================
# カルテの表示用変換
# ============================================================
def profile_to_prompt(p: dict) -> str:
  lines = [f"要約: {p.get('summary', '')}"]
  for v in p.get("core_values", []):
    lines.append(f"- 価値観「{v.get('value')}」: {v.get('how_it_shows')}")
  for t in p.get("tradeoffs", []):
    lines.append(f"- 葛藤「{t.get('conflict')}」: {t.get('leaning')}")
  for e in p.get("episodes", []):
    lines.append(f"- 原体験: {e.get('episode')}")
  lines.append(f"考え方の根拠の置き方: {p.get('reasoning_style', '')}")
  lines.append(f"よく使う言い回し: {'、'.join(p.get('signature_phrases', []))}")
  lines.append(f"記録から読み取れないこと: {p.get('unknowns', '')}")
  return "\n".join(lines)


def profile_to_markdown(speaker: str, p: dict | None) -> str:
  if not p:
    return "（まだ誰も降りてきていないタコ）"
  src = p.get("_sources", {})

  def cite(ev):
    links = [f"[{s}]({src[s]['url']})" for s in ev or [] if s in src and src[s].get("url")]
    return f" （{' '.join(links)}）" if links else ""

  md = [f"## 📜 魂のカルテ：{speaker}", f"> {p.get('summary', '')}", "### 🫀 芯にある価値観"]
  md += [f"- **{v.get('value')}**：{v.get('how_it_shows')}{cite(v.get('evidence'))}" for v in p.get("core_values", [])]
  md.append("### ⚖️ 価値がぶつかったとき")
  md += [f"- **{t.get('conflict')}**：{t.get('leaning')}{cite(t.get('evidence'))}" for t in p.get("tradeoffs", [])]
  md.append("### 🌱 語られた原体験")
  md += [f"- {e.get('episode')}{cite(e.get('evidence'))}" for e in p.get("episodes", [])] or ["- 記録からは見つからなかったタコ"]
  md += [
      f"### 🗣️ 語り口\n{p.get('speaking_style', '')}",
      f"### 🧭 根拠の置き方\n{p.get('reasoning_style', '')}",
      f"### 🌫️ 記録から読み取れないこと\n{p.get('unknowns', '')}",
  ]
  return "\n\n".join(md)


# ============================================================
# 1回分の質問の準備結果
# ============================================================
@dataclass
class Turn:
  question: str
  sources: list[dict]
  system: str
  contents: list
  level: int  # 霊力 0〜5
  answer: str = ""
  cited: list[int] = field(default_factory=list)
  model: str = ""                                       # 実際に返答したモデル
  timings: dict = field(default_factory=dict)           # 計測（秒）
  notes: list[str] = field(default_factory=list)        # 再試行などの記録


# [1] [1, 4] [1・4] ［１］ [1][カルテ] [1, カルテ] などをまとめて拾う（直後が "(" のリンクは除く）
CITE_PATTERN = re.compile(
    r"[\[［]\s*((?:\d+|カルテ)(?:\s*[,，、・]\s*(?:\d+|カルテ))*)\s*[\]］](?!\()"
)


def _cite_tokens(group: str) -> list[str]:
  import unicodedata
  return [t.strip() for t in re.split(r"[,，、・]", unicodedata.normalize("NFKC", group)) if t.strip()]


def cited_numbers(text: str, n_sources: int) -> list[int]:
  """本文に出てくる有効な引用番号（重複なし・出てきた順）"""
  seen: list[int] = []
  for m in CITE_PATTERN.finditer(text or ""):
    for t in _cite_tokens(m.group(1)):
      if t.isdigit() and 1 <= int(t) <= n_sources and int(t) not in seen:
        seen.append(int(t))
  return seen


def renumber_citations(text: str, sources: list[dict]) -> tuple[str, list[dict], list[int]]:
  """引用番号を、本文に出てきた順に 1, 2, 3… と振り直す。

  - [1, 4, 7] は [1][2][3] のように1つずつに分ける
  - 存在しない番号（記録が8件なのに [9] など）は本文から消す
  - 引用された記録を先頭に並べ替えた sources を返す（審神者でも番号がずれないように）
  戻り値: (新しい本文, 並べ替えた sources, 引用された新番号のリスト)
  """
  order = cited_numbers(text, len(sources))
  new_no = {old: i for i, old in enumerate(order, 1)}

  def repl(m):
    out = []
    for t in _cite_tokens(m.group(1)):
      if t == "カルテ":
        out.append("[カルテ]")
      elif t.isdigit() and int(t) in new_no:
        out.append(f"[{new_no[int(t)]}]")
    return "".join(dict.fromkeys(out))  # 同じ括弧内の重複を除く

  new_text = CITE_PATTERN.sub(repl, text or "")
  new_text = re.sub(r"[ \u3000]+([。、．，])", r"\1", new_text)  # 消した番号の跡の空白
  rest = [s for i, s in enumerate(sources, 1) if i not in new_no]
  return new_text, [sources[o - 1] for o in order] + rest, list(range(1, len(order) + 1))


# ============================================================
# タコの禁句（言われると霊力が乱れて、別の誰かが降りてくる）
# ============================================================
# 検出用の文字列（ひらがな・漢字） → タコが叫ぶときの言い方
NG_WORDS = {
    "たこやき": "たこ焼き", "たこ焼": "たこ焼き", "蛸焼": "たこ焼き",
    "あかしやき": "明石焼き", "明石焼": "明石焼き",
    "はんげしょう": "半夏生", "半夏生": "半夏生",
    "すだこ": "酢だこ", "酢だこ": "酢だこ", "酢蛸": "酢だこ",
    "ゆでだこ": "茹でダコ", "茹でだこ": "茹でダコ", "茹で蛸": "茹でダコ",
    "たこさし": "タコ刺し", "たこ刺": "タコ刺し",
    "たこめし": "たこ飯", "たこ飯": "たこ飯", "蛸飯": "たこ飯",
    "たこわさ": "たこわさ", "たこぶつ": "タコぶつ", "たこらいす": "タコライス",
    "たこなぐり": "タコ殴り", "たこ殴": "タコ殴り",
}


def to_hiragana(text: str) -> str:
  import unicodedata
  text = unicodedata.normalize("NFKC", text or "").lower()
  return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in text)


def find_ng_word(text: str) -> str | None:
  """禁句が入っていれば、その言い方を返す（カタカナ・全角半角の違いは無視）"""
  h = to_hiragana(text).replace(" ", "")
  return next((shown for w, shown in NG_WORDS.items() if w in h), None)


# 霊界DBに誰もいないとき、混線して降りてくる霊たち（政治と関係ない、ただの通りすがり）
STRAY_SPIRITS = [
    ("江戸時代の魚屋・八五郎", "へいらっしゃい！今朝あがったばかりの活きのいい蛸だよ！…ん？ここはどこでい？こくかい？知らねえなあ。"),
    ("明石の漁師の霊", "わしの蛸壺、どこいったか知らんか？…国会？そんなもん、潮の流れに比べたらちっぽけなもんや。"),
    ("大阪の屋台のおっちゃんの霊", "まいど！ソースにする？だし醤油にする？…あれ、お客さんちゃうんかいな。"),
    ("田んぼの神さま", "半夏生までに田植えは済んだかの？蛸を食べて、精をつけるんじゃぞ…ほっほっほ。"),
    ("竜宮城の門番", "乙姫さまは今お留守じゃ。…なに、政治家？浦島太郎なら三百年前に帰ったぞ。"),
]


def reiryoku_level(sources: list) -> int:
  if not sources:
    return 0
  return max(1, round(len(sources) / N_RESULTS * 5))


# ============================================================
# 本体
# ============================================================
class Itako:
  def __init__(self, api_key: str, data_dir: str, chat_models=None, fast_models=None):
    self.client = genai.Client(
        api_key=api_key, http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS)
    )
    self.chat_models = chat_models or CHAT_MODELS
    self.fast_models = fast_models or FAST_MODELS
    self.cooldown: dict[str, float] = {}  # モデル名 → この時刻まで使わない
    self.profile_dir = os.path.join(data_dir, "profiles")
    os.makedirs(self.profile_dir, exist_ok=True)
    chroma = chromadb.PersistentClient(path=os.path.join(data_dir, "chroma_db_v2"))
    self.collection = chroma.get_or_create_collection(
        name="politicians_speeches_v2", metadata={"hnsw:space": "cosine"}
    )
    self.embed_model = SentenceTransformer(EMBED_MODEL)

  # ---------- 登録 ----------
  def is_registered(self, speaker: str) -> bool:
    return bool(self.collection.get(where={"speaker": speaker}, limit=1)["ids"])

  def register(self, speaker: str) -> Iterator[tuple[int, int, int]]:
    """1ページ取得するたびにベクトル化・保存し、(取得数, 総数, 保存チャンク数) を yield する。
    発言が1件もなければ何も yield しない。"""
    start, saved = 1, 0
    self.register_timings = {"会議録の取得": 0.0, "ベクトル化": 0.0}
    while True:
      t0 = time.time()
      res = requests.get(
          API_URL,
          params={
              "speaker": speaker,
              "from": DATE_FROM,
              "maximumRecords": 100,
              "startRecord": start,
              "recordPacking": "json",
          },
          headers=HEADERS,
          timeout=30,
      )
      res.raise_for_status()
      data = res.json()
      self.register_timings["会議録の取得"] += time.time() - t0
      total = min(int(data.get("numberOfRecords") or 0), MAX_RECORDS)
      if total == 0:
        return
      page = data.get("speechRecord") or []
      records = [r for r in page if normalize_name(r.get("speaker")) == speaker]
      docs, metas, ids = build_chunks(records, speaker)
      if docs:
        t1 = time.time()
        embs = self.embed_model.encode(
            [f"passage: {d}" for d in docs], normalize_embeddings=True, batch_size=64
        ).tolist()
        self.collection.upsert(ids=ids, embeddings=embs, documents=docs, metadatas=metas)
        self.register_timings["ベクトル化"] += time.time() - t1
        saved += len(docs)
      yield min(start - 1 + len(page), total), total, saved

      nxt = data.get("nextRecordPosition")
      if not nxt or int(nxt) > MAX_RECORDS:
        return
      start = int(nxt)
      # API への負荷配慮で1秒間隔。Embedding にかかった時間はここから差し引く
      time.sleep(max(0.0, 1.0 - (time.time() - t0)))

  # ---------- カルテ ----------
  def _profile_path(self, speaker: str) -> str:
    return os.path.join(self.profile_dir, f"{speaker}.json")

  def summoned_speakers(self) -> list[str]:
    """カルテまで作り終えた（すぐ降ろせる）人の一覧"""
    return sorted(p[:-5] for p in os.listdir(self.profile_dir) if p.endswith(".json"))

  def load_profile(self, speaker: str) -> dict | None:
    path = self._profile_path(speaker)
    if os.path.exists(path):
      with open(path, encoding="utf-8") as f:
        return json.load(f)
    return None

  def build_profile(self, speaker: str) -> dict:
    data = self.collection.get(
        where={"speaker": speaker}, include=["documents", "metadatas", "embeddings"]
    )
    docs, metas = data["documents"], data["metadatas"]
    embs = np.array(data["embeddings"])
    picked = _select_samples(docs, metas, embs)

    sources, blocks = {}, []
    for n, i in enumerate(picked, 1):
      m = metas[i]
      sources[f"S{n}"] = {"date": m["date"], "meeting": m["meeting"], "url": m["url"]}
      blocks.append(f"[S{n}]（{m['date']} {m['meeting']} / {m['role']}）\n{docs[i]}")

    text = self._generate(
        self.chat_models,
        PROFILE_PROMPT.format(speaker=speaker, samples="\n\n".join(blocks)),
        thinking="low",
        response_mime_type="application/json",
    )
    profile = parse_json(text)
    profile["_sources"] = sources
    profile["_built_from"] = len(docs)
    with open(self._profile_path(speaker), "w", encoding="utf-8") as f:
      json.dump(profile, f, ensure_ascii=False, indent=2)
    return profile

  # ---------- 対話 ----------
  def retrieve(self, speaker: str, question: str, history: list[dict]) -> list[dict]:
    # 「それって？」のような短い追加質問でも話題が途切れないよう、
    # 直前の自分の質問をつなげて検索する（AI に検索文を作らせると1回分待ち時間が増えるため）
    prev = [h["text"] for h in history if h["role"] == "user"][-1:]
    query = " ".join(prev + [question]) if len(question) < 40 and prev else question
    # 「何を」と「なぜ」の2方向で検索し、価値観や経緯が語られた発言も拾う
    queries = [f"query: {query}", f"query: {query} その背景にある考え方・理由・経験"]
    q_emb = self.embed_model.encode(queries, normalize_embeddings=True).tolist()
    res = self.collection.query(
        query_embeddings=q_emb, n_results=N_RESULTS, where={"speaker": speaker}
    )
    merged: dict[str, dict] = {}
    for qi in range(len(queries)):
      for id_, doc, meta, dist in zip(
          res["ids"][qi], res["documents"][qi], res["metadatas"][qi], res["distances"][qi]
      ):
        sim = 1 - dist
        if id_ not in merged or merged[id_]["sim"] < sim:
          merged[id_] = {"doc": doc, "meta": meta, "sim": sim}
    hits = sorted(merged.values(), key=lambda h: h["sim"], reverse=True)
    self.last_top_sim = hits[0]["sim"] if hits else None  # しきい値調整用
    return [h for h in hits if h["sim"] >= MIN_SIM][:N_RESULTS]

  def prepare_turn(self, speaker: str, profile: dict, question: str, history: list[dict]) -> Turn:
    t0 = time.time()
    sources = self.retrieve(speaker, question, history)
    search_sec = time.time() - t0
    context = "\n\n---\n\n".join(
        f"[{i}]（{s['meta']['date']} {s['meta']['meeting']} / {s['meta']['role']}）\n{s['doc']}"
        for i, s in enumerate(sources, 1)
    ) or "（該当なし）"
    system = SYSTEM_PROMPT.format(
        speaker=speaker,
        speaking_style=profile.get("speaking_style", "誠実で論理的"),
        low_conf_note="" if sources else LOW_CONF_NOTE,
        profile_text=profile_to_prompt(profile),
        context=context,
    )
    recent = history[-HISTORY_TURNS * 2:] + [{"role": "user", "text": question}]
    contents = [
        types.Content(role=h["role"], parts=[types.Part.from_text(text=h["text"])])
        for h in recent
    ]
    turn = Turn(question, sources, system, contents, reiryoku_level(sources))
    turn.timings["記録探し"] = search_sec
    return turn

  def stream_reply(self, turn: Turn, on_retry=None) -> Iterator[str]:
    """返答を少しずつ yield する。終わったら turn.answer / turn.cited / turn.timings が埋まる。

    混雑などで失敗したら、まだ1文字も返していなければ次のモデルに切り替える。
    on_retry(メッセージ) で UI に知らせる。
    """
    t0 = time.time()
    last_error = None
    for i, model in enumerate(self._candidates(self.chat_models, turn.notes)):
      if i and on_retry:
        on_retry(retry_message())
      config = types.GenerateContentConfig(
          system_instruction=turn.system,
          thinking_config=types.ThinkingConfig(thinking_level=thinking_for(model, "minimal")),
      )
      try:
        for chunk in self.client.models.generate_content_stream(
            model=model, contents=turn.contents, config=config
        ):
          if chunk.text:
            if not turn.answer:
              turn.timings["話し始めまで"] = time.time() - t0
            turn.answer += chunk.text
            yield chunk.text
        turn.model = model
        break
      except Exception as e:  # noqa: BLE001
        if turn.answer or not is_retryable(e):
          raise  # 途中まで返していたら、続きを別モデルで書かせると不自然になる
        self._rest(model, e)
        turn.notes.append(f"{model} {error_label(e)}（{time.time() - t0:.1f}秒）")
        last_error = e
    else:
      raise last_error
    turn.timings["返答の生成"] = time.time() - t0
    turn.answer, turn.sources, turn.cited = renumber_citations(turn.answer, turn.sources)

  # ---------- 審神者・お別れ ----------
  def saniwa(self, speaker: str, question: str, answer: str, sources: list[dict]) -> str:
    context = "\n\n".join(f"[{i}] {s['doc']}" for i, s in enumerate(sources, 1)) or "（該当する記録なし）"
    return self._generate(
        self.chat_models,
        SANIWA_PROMPT.format(speaker=speaker, question=question, answer=answer, context=context),
        thinking="low",
    )

  def farewell(self, speaker: str, history: list[dict]) -> str:
    dialogue = "\n".join(
        f"{'有権者' if h['role'] == 'user' else speaker}: {h['text']}" for h in history
    )
    return self._generate(self.fast_models, FAREWELL_PROMPT.format(speaker=speaker, dialogue=dialogue))

  # ---------- Gemini 呼び出し（モデル切り替えつき） ----------
  def _candidates(self, models: list[str], notes: list[str] | None = None) -> list[str]:
    """お休み中でないモデルを順に返す。全部お休み中なら、一番早く休みが明けるものを試す"""
    now = time.time()
    ready = [m for m in models if self.cooldown.get(m, 0) <= now]
    if notes is not None:
      notes += [f"{m} お休み中（あと{self.cooldown[m] - now:.0f}秒）" for m in models if m not in ready]
    return ready or [min(models, key=lambda m: self.cooldown.get(m, 0))]

  def _rest(self, model: str, e: Exception):
    code = error_code(e) or ("timeout" if is_timeout(e) else None)
    self.cooldown[model] = time.time() + COOLDOWN_SEC.get(code, 60)

  def _generate(self, models: list[str], contents, thinking: str = "minimal", **config) -> str:
    last_error = None
    for model in self._candidates(models):
      cfg = types.GenerateContentConfig(
          thinking_config=types.ThinkingConfig(thinking_level=thinking_for(model, thinking)), **config
      )
      try:
        return self.client.models.generate_content(model=model, contents=contents, config=cfg).text or ""
      except Exception as e:  # noqa: BLE001
        if not is_retryable(e):
          raise
        self._rest(model, e)
        last_error = e
    raise last_error


def thinking_for(model: str, wanted: str) -> str:
  return "low" if wanted == "minimal" and model in NO_MINIMAL_THINKING else wanted


def error_code(e: Exception | None) -> int | None:
  code = getattr(e, "code", None)
  return code if isinstance(code, int) else None


def is_timeout(e: Exception) -> bool:
  return "timeout" in type(e).__name__.lower()


def is_retryable(e: Exception) -> bool:
  return error_code(e) in COOLDOWN_SEC or is_timeout(e)


def error_label(e: Exception) -> str:
  return "時間切れ" if is_timeout(e) else str(error_code(e))


def retry_message() -> str:
  return tako("この回線は混み合ってるから、別の回線でかけ直すタコ…")


def friendly_error(e: Exception) -> str:
  """ユーザー向けのエラー文。生の JSON は見せない"""
  code = error_code(e)
  if code in (503, 500, 504) or is_timeout(e):
    return "霊界の回線がものすごく混み合ってて、つながらなかったタコ…。少し時間をおいて、もう一回聞いてみてタコ。"
  if code == 429:
    return "今日はたくさん呼ばれすぎて、霊力の上限に達したタコ…。しばらく休ませてタコ。"
  if code in (400, 404):
    return f"霊界の言葉づかいが変わったみたいで、通じなかったタコ…（{code}）。管理人さんに知らせてほしいタコ。"
  if code in (401, 403):
    return "霊界への通行手形（APIキー）が通らなかったタコ…。管理人さんに知らせてほしいタコ。"
  return f"霊波が途切れたタコ…（{type(e).__name__}）。もう一回聞いてみてタコ。"


def _select_samples(docs, metas, embs, max_samples: int = 30) -> list[int]:
  """KMeans でテーマごとに分け、各テーマの代表＋原体験っぽい発言を選ぶ"""
  from sklearn.cluster import KMeans

  n = len(docs)
  k = max(1, min(12, n // 4))
  labels = (
      KMeans(n_clusters=k, n_init="auto", random_state=0).fit_predict(embs)
      if n > k else np.arange(n)
  )
  picked: list[int] = []
  for c in range(k):
    members = np.where(labels == c)[0]
    if len(members) == 0:
      continue
    center = embs[members].mean(axis=0)
    members = sorted(
        members, key=lambda i: (metas[i]["role"] == "答弁", -float(embs[i] @ center))
    )
    picked.extend(int(i) for i in members[:2])
  for i in range(n):
    if len(picked) >= max_samples:
      break
    if i not in picked and metas[i]["role"] != "答弁" and EPISODE_PATTERN.search(docs[i]):
      picked.append(i)
  return picked[:max_samples]
