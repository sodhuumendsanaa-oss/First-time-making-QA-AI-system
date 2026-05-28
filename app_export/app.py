import os
import cv2
import numpy as np
import random
import nltk
from flask import Flask, render_template, request, redirect, url_for, flash, session
import easyocr
from transformers import T5ForConditionalGeneration, T5Tokenizer, AutoTokenizer, AutoModelForSeq2SeqLM
from nltk.tokenize import sent_tokenize
import deepl
from dotenv import load_dotenv

# =========================
# 環境変数の読み込み
# =========================
load_dotenv()
nltk.download('punkt_tab')
# =========================
# 翻訳 (DeepL API)
# =========================
DEEPL_API_KEY = os.environ.get("DEEPL_API_KEY", "")
deepl_translator = deepl.Translator(DEEPL_API_KEY) if DEEPL_API_KEY else None

def translate_text(text, src, dest):
    if not deepl_translator:
        print("[WARNING] DeepL API key is not set. Please set DEEPL_API_KEY environment variable.")
        return text
        
    try:
        # src is ignored here as DeepL auto-detects, or we can pass it if we want.
        target_lang = "EN-US" if dest == "en" else "JA" if dest == "ja" else dest.upper()
        result = deepl_translator.translate_text(text, target_lang=target_lang)
        return result.text
    except Exception as e:
        print(f"[ERROR] DeepL translation error: {e}")
        return text

# =========================
# 初期設定
# =========================
nltk.download('punkt', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

app = Flask(__name__)
app.secret_key = "dev-secret-key"

# =========================
# ユーザー管理（簡易）
# =========================
users = {}

def load_users():
    if os.path.exists('users.txt'):
        with open('users.txt', 'r', encoding='utf-8') as f:
            for line in f:
                if ',' in line:
                    u, p = line.strip().split(',')
                    users[u] = p

def save_user(username, password):
    with open('users.txt', 'a', encoding='utf-8') as f:
        f.write(f"{username},{password}\n")

load_users()

# =========================
# モデルロード（起動時1回）
# =========================
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "mende")

import traceback

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)
    model.eval()
    print("[OK] Model loaded successfully")
except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")
    traceback.print_exc()
    tokenizer, model = None, None

# =========================
# OCR
# =========================
reader = easyocr.Reader(['ja', 'en'])

# =========================
# 質問生成
# =========================
def generate_question(context):
    if model is None:
        return "モデル未ロード"

    try:
        # ⚠️ ここは学習時のprefixに合わせること
        input_text = f"generate question: {context}"

        input_ids = tokenizer.encode(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        outputs = model.generate(
            input_ids,
            max_length=64,
            num_beams=4,
            no_repeat_ngram_size=2,
            early_stopping=True
        )

        return tokenizer.decode(outputs[0], skip_special_tokens=True)

    except Exception as e:
        print(f"[ERROR] Generation error: {e}")
        return "生成失敗"

# =========================
# 回答抽出 (Self-QA)
# =========================
def answer_question(question, context):
    if model is None:
        return context

    try:
        input_text = f"question: {question} context: {context}"
        input_ids = tokenizer.encode(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        outputs = model.generate(
            input_ids,
            max_length=32,
            num_beams=4,
            early_stopping=True
        )

        ans = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # 抽出できなければ元の文を返す
        return ans if ans.strip() else context

    except Exception as e:
        print(f"[ERROR] QA error: {e}")
        return context

# =========================
# 選択肢生成
# =========================
def get_noun_distractors(context, correct_ans, num=3):
    try:
        words = nltk.word_tokenize(context)
        tagged = nltk.pos_tag(words)
        # Nouns
        nouns = [word for word, pos in tagged if pos.startswith('NN') and word.lower() not in correct_ans.lower()]
        cands = list(set([n for n in nouns if len(n) > 2]))
    except:
        cands = []
        
    if len(cands) < num:
        cands += ["Other", "Unknown", "None"] * num
        
    return random.sample(cands, num)

# =========================
# Routes
# =========================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        u = request.form['username']
        p = request.form['password']

        if u in users:
            flash("既に存在します")
        else:
            users[u] = p
            save_user(u, p)
            flash("登録完了")
            return redirect('/login')

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        u = request.form['username']
        p = request.form['password']

        if users.get(u) == p:
            session['username'] = u
            return redirect('/access')

        flash("ログイン失敗")

    return render_template('login.html')

@app.route('/access')
def access():
    if 'username' not in session:
        return redirect('/login')
    return render_template('access.html')

@app.route('/process', methods=['POST'])
def process():
    if 'username' not in session:
        return redirect('/login')

    try:
        file = request.files.get('avatar')
        raw_text = request.form.get('raw_text')
        
        jp_text = ""

        if file and file.filename != '':
            # 画像読み込み
            img_bytes = np.frombuffer(file.read(), np.uint8)
            img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

            if img is None:
                flash("画像読み込み失敗")
                return redirect('/access')

            # OCR
            results = reader.readtext(img, detail=0, paragraph=True)
            jp_text = " ".join(results)
            
        elif raw_text and raw_text.strip():
            jp_text = raw_text.strip()
            
        else:
            flash("画像またはテキストを入力してください")
            return redirect('/access')

        if not jp_text.strip():
            flash("テキストを抽出できませんでした")
            return redirect('/access')

        # 翻訳
        en_text = translate_text(jp_text, 'ja', 'en')
        sentences = sent_tokenize(en_text)

        qa_list = []

        for sent in sentences[:5]:
            q = generate_question(sent)

            if not q.strip():
                continue

            # 2. モデル自身に答えを抽出させる
            ans = answer_question(q, sent)

            # 3. テキスト全体からダミーの名詞を抽出
            distractors = get_noun_distractors(en_text, ans)

            jp_q = translate_text(q, 'en', 'ja')
            jp_ans = translate_text(ans, 'en', 'ja')

            options = [translate_text(d, 'en', 'ja') for d in distractors]
            options.append(jp_ans)
            random.shuffle(options)

            qa_list.append({
                'question': jp_q,
                'options': options,
                'answer': jp_ans
            })

        return render_template('access.html',
                               questions=qa_list,
                               original_text=jp_text)

    except Exception as e:
        print(f"[ERROR] Process error: {e}")
        flash("処理エラー")
        return redirect('/access')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect('/')

# =========================
# 起動
# =========================
if __name__ == '__main__':
    app.run(debug=True)