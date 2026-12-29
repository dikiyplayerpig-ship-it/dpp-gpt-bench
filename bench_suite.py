# -*- coding: utf-8 -*-
"""
dpp-gpt 12-domain multilingual benchmark suite (2,450 questions × 2 passes, RU / EN / FR).

Question banks: bench_suite/bank_*.json
Scoring (0..1 per answer):
  Code-verified: instr, reading, wordmath, json, tools, mcq, pysmall (sandboxed unit tests)
  LLM-judged:    knowledge (0/1/2), pyopen, poem, essay, chat (0..10)

Usage:
  python bench_suite.py gen     --lmstudio --tag mymodel
  python bench_suite.py gen     --model checkpoint.pth --tag mymodel
  python bench_suite.py score   --tag mymodel --openrouter
  python bench_suite.py report  --tag mymodel
  python bench_suite.py compare --tag model_a --tag2 model_b
"""
import argparse
import ast
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import tempfile
import urllib.request
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
DIR = os.path.join(BASE, "bench_suite")
MAX_NEW = {"instr": 300, "reading": 120, "wordmath": 500, "json": 400, "tools": 300, "knowledge": 200, "mcq": 300,
           "pysmall": 500, "pyopen": 900, "poem": 400, "essay": 900, "chat": 600}
ORDER = list(MAX_NEW)
JUDGED = {"knowledge", "pyopen", "poem", "essay", "chat"}
ESSAY_LEN = True      # штраф за слишком короткое сочинение (essay_len_factor); False — как раньше, только судья


def res_path(tag):
    return os.path.join(DIR, f"res_{tag}.json")


def load_res(tag):
    p = res_path(tag)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def save_res(tag, res):
    tmp = res_path(tag) + ".tmp"
    json.dump(res, open(tmp, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
    os.replace(tmp, res_path(tag))


LANG = None   # --lang en: только вопросы этого языка (для моделей, знающих один язык)


def banks(only=None):
    out = []
    for name in ORDER:
        p = os.path.join(DIR, f"bank_{name}.json")
        if os.path.exists(p) and (not only or name in only):
            items = json.load(open(p, encoding="utf-8"))
            if LANG:
                items = [it for it in items if it.get("lang") == LANG]
            out.append((name, items))
    return out


def strip_think(t):
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    return t.split("</think>")[-1].replace("<think>", "").strip()


# ======================================================================
# ГЕНЕРАЦИЯ
# ======================================================================
CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def run_tools(eng, it, seed, kw=None):
    mark = "[THINK]" if it["think"] else "[NOTHINK]"
    p = f"<|im_start|>system\n{it['system']}<|im_end|>\n<|im_start|>user\n{mark} {it['prompt']}<|im_end|>\n<|im_start|>assistant\n"
    log, looped = [], False
    for rnd in range(3):
        out, lp = eng.gen(p, seed + rnd, **(kw or {}))
        looped |= lp
        log.append(["assistant", out])
        calls = CALL.findall(out)
        if not calls:
            break
        p += out + "<|im_end|>\n"
        for c in calls:
            r = json.dumps(it["result"] if (it["need"] and it["need"] in c) else {"error": "unknown tool"}, ensure_ascii=False)
            log.append(["tool", r])
            p += f"<|im_start|>tool\n{r}<|im_end|>\n"
        p += "<|im_start|>assistant\n"
    return {"log": log, "out": log[-1][1] if log[-1][0] == "assistant" else "", "looped": looped}


def run_tools_chat(eng, it, seed, kw=None):
    """Tools для чужих моделей (Gemma и т.п.) через обычный чат: формат вызова описан в системном промпте задачи,
    результат инструмента возвращается сообщением user (у таких шаблонов нет роли tool). Лог — как в run_tools."""
    log, looped = [], False
    hist, user = [], it["prompt"]
    for rnd in range(3):
        out, lp = eng.chat(it["system"], hist, user, False, seed + rnd, **(kw or {}))
        looped |= bool(lp)
        log.append(["assistant", out])
        calls = CALL.findall(out)
        if not calls:
            break
        hist.append((user, out))
        res = []
        for c in calls:
            r = json.dumps(it["result"] if (it["need"] and it["need"] in c) else {"error": "unknown tool"}, ensure_ascii=False)
            log.append(["tool", r])
            res.append(r)
        user = "Tool result: " + " ".join(res)
    return {"log": log, "out": log[-1][1] if log[-1][0] == "assistant" else "", "looped": looped}


NOLIMIT = 4096   # --nolimit: «без лимита» — ответ длиннее 4096 токенов в этих бенчах уже вырождение (и помечается cut)


def limit(a, name):
    return NOLIMIT if a.nolimit else int(MAX_NEW[name] * a.max_mult)


def cmd_gen(a):
    if a.gguf:                                    # свой llama-server: грузим GGUF сами, после прогона выгружаем
        from llama_srv import LlamaServer
        a.slot_ctx = (NOLIMIT if a.nolimit else max(MAX_NEW.values())) * (3 if not a.bench or "tools" in a.bench else 1) // 2 + 2048
        with LlamaServer(a.gguf, slots=max(1, a.workers), slot_ctx=a.slot_ctx, binary=a.llama_server) as srv:
            a.lmstudio, a.lmstudio_url, a.ctx = True, srv.url, a.slot_ctx * max(1, a.workers)
            return _cmd_gen(a)
    a.slot_ctx = None
    return _cmd_gen(a)


def _cmd_gen(a):
    import probe_chat as PC
    PC.TEMP, PC.TOP_K, PC.PEN, PC.WIN = a.temp, 20, 1.1, 150
    if a.lmstudio:
        eng = PC.LMStudioEngine(a.lmstudio_url)
        eng.plain = a.plain
        eng.suffix = a.suffix
        if a.plain:
            a.one = True
    else:
        eng = PC.TorchEngine(a.model)
    for flip in ([True] if a.flip else [False] if a.one else [False, True]):
        gen_pass(a, eng, PC, flip)


def gen_pass(a, eng, PC, flip):
    """flip=False — режим мыслей из банка (res_<tag>); flip=True — обратный (res_<tag>_flip)."""
    tag = a.tag + ("_flip" if flip else "")
    res = load_res(tag)
    only = set(a.bench.split(",")) if a.bench else None
    if a.recut:                                   # перегенерировать только ответы, обрезанные лимитом (с новым лимитом --max-mult)
        items = {it["id"]: (n, it) for n, b in banks(only) for it in b}
        tok = getattr(eng, "tok", None)
        drop = []
        for i, r in res.items():
            if i not in items or r.get("bench") == "tools":
                continue
            if "cut" in r:
                c = r["cut"] and not r.get("looped")
            elif a.tag in LM_LEGACY:              # старые LM Studio-прогоны: looped = «упёрся в лимит»; настоящие циклы не трогаем
                c = bool(r.get("looped")) and not loop_like(strip_think(r["out"]))
            elif tok is not None:
                c = not r.get("looped") and len(tok.encode(r["out"]).ids) >= MAX_NEW[r["bench"]] - 2
            else:
                c = False
            if c:
                drop.append(i)
        for i in drop:
            del res[i]
        save_res(tag, res)
        print(f"--recut: обрезанных лимитом ответов {len(drop)} — генерирую заново " + ("без лимита" if a.nolimit else f"с лимитом ×{a.max_mult}"), flush=True)
    todo = [(n, it) for n, items in banks(only) for it in (items[:a.limit] if a.limit else items) if it["id"] not in res]
    print(f"Модель {eng.name}, {'проход 2 (режим мыслей наоборот)' if flip else 'проход 1'}; ответов уже {len(res)}, осталось {len(todo)}", flush=True)
    W = max(1, a.workers) if a.lmstudio else 1

    def one(name, it):
        if flip:                                  # тот же вопрос в обратном режиме мыслей
            it = {**it, "think": not it["think"]}
        if a.plain:                               # чужая модель: без [THINK], в отчёте — как NOTHINK
            it = {**it, "think": False}
        seed = int(hashlib.md5(it["id"].encode()).hexdigest()[:8], 16)
        mx = limit(a, name)
        if a.lmstudio:                            # лимит ответа не больше, чем остаётся в контексте (грубо: 2.5 символа на токен)
            est = (len(it.get("system") or "") + len(it["prompt"])) // 2 + 32
            room = a.slot_ctx if a.slot_ctx else a.ctx     # у своего llama-server у каждого потока свой кусок контекста
            mx = min(mx, max(32, (room - est) // (3 if name == "tools" else 1)))
        kw = {"max_new": mx} if a.lmstudio else {}     # LM Studio: лимит параметром (потокобезопасно)
        if not a.lmstudio:
            PC.MAX_NEW = limit(a, name)
        if name == "tools":
            r = run_tools_chat(eng, it, seed, kw) if (a.lmstudio and a.plain) else run_tools(eng, it, seed, kw)
        else:
            out, lp = eng.chat(it.get("system"), [], it["prompt"], it["think"], seed, **kw)
            r = {"out": out, "looped": lp}
        if a.lmstudio:                            # LM Studio сообщает только «упёрся в лимит» — это обрыв, а не цикл
            r["cut"] = bool(r["looped"])
            r["looped"] = loop_like(strip_think(r["out"]))
        return it["id"], {"bench": name, "think": it["think"], **r}

    if not a.lmstudio and a.batch > 1:            # .pth: вопросы без истории — пачками (tools — по одному)
        groups = []
        for name in dict.fromkeys(n for n, _ in todo):
            its = sorted([x for x in todo if x[0] == name], key=lambda x: len(x[1]["prompt"]) + len(x[1].get("system") or ""))
            groups += [[x] for x in its] if name == "tools" else [its[i:i + a.batch] for i in range(0, len(its), a.batch)]
        done, last_save = 0, 0
        for grp in groups:
            name = grp[0][0]
            if name == "tools":
                iid, r = one(*grp[0])
                res[iid] = r
            else:
                reqs = []
                for n, it in grp:
                    th = (not it["think"]) if flip else it["think"]
                    reqs.append((it.get("system"), it["prompt"], th, int(hashlib.md5(it["id"].encode()).hexdigest()[:8], 16)))
                for (n, it), rq, (out, lp, cut) in zip(grp, reqs, eng.chat_many(reqs, limit(a, name))):
                    res[it["id"]] = {"bench": n, "think": rq[2], "out": out, "looped": lp, "cut": bool(cut)}
            done += len(grp)
            if done - last_save >= 20 or done == len(todo):
                last_save = done
                save_res(tag, res)
                print(f"[{done}/{len(todo)}] {name}  {strip_think(res[grp[-1][1]['id']]['out'])[:70]!r}", flush=True)
        save_res(tag, res)
        return

    done, last_save = 0, 0
    for s0 in range(0, len(todo), W):
        chunk = todo[s0:s0 + W]
        # контекст LM Studio делится между одновременными запросами: потоков не больше, чем влезет
        need = max(len(it.get("system") or "") // 2 + len(it["prompt"]) // 2 + MAX_NEW[n] * (3 if n == "tools" else 1) + 64
                   for n, it in chunk)
        eff = max(1, min(W, len(chunk))) if a.slot_ctx else max(1, min(W, len(chunk), a.ctx // need))
        if eff > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=eff) as ex:
                outs = list(ex.map(lambda x: one(*x), chunk))
        else:
            outs = [one(*x) for x in chunk]
        for (name, it), (iid, r) in zip(chunk, outs):
            res[iid] = r
        done += len(chunk)
        if done - last_save >= 20 or done == len(todo):
            last_save = done
            save_res(tag, res)
            print(f"[{done}/{len(todo)}] {name}  {strip_think(r['out'])[:70]!r}", flush=True)
    save_res(tag, res)


# ======================================================================
# ПРОВЕРКА КОДОМ
# ======================================================================
def lang_of(t):
    if len(re.findall(r"[а-яё]", t, re.I)) > 0.3 * max(1, len(re.findall(r"[^\W\d_]", t))):
        return "ru"
    fr = len(re.findall(r"[àâçéèêëîïôûùüœ]|\b(?:le|la|les|des|une|est|et|je|tu|il|nous|vous|pas|pour|dans|qui)\b", t, re.I))
    en = len(re.findall(r"\b(?:the|and|is|are|of|to|you|it|for|in|with|that|this)\b", t, re.I))
    return "fr" if fr > en else "en"


ITEM = re.compile(r"^\s*(?:\d{1,2}[.)]|[-•*])\s+\S", re.M)


def cons_ok(c, t):
    words = re.findall(r"[^\W_]+(?:[-'’][^\W_]+)*", t)
    letters = re.findall(r"[^\W\d_]", t)
    k = c["k"]
    if k == "max_words":
        return len(words) <= c["n"]
    if k == "min_words":
        return len(words) >= c["n"]
    if k == "sentences":
        return len([s for s in re.split(r"[.!?…]+", t) if re.search(r"\w", s)]) == c["n"]
    if k == "no_commas":
        return "," not in t
    if k == "caps":
        return bool(letters) and all(ch == ch.upper() for ch in letters)
    if k == "lower":
        return bool(letters) and all(ch == ch.lower() for ch in letters)
    if k == "start":
        return t.lstrip(" \"'«*#").lower().startswith(c["w"].lower())
    if k == "end_q":
        return t.rstrip(" \"'»*").endswith("?")
    if k == "include":
        return c["w"].lower() in t.lower()
    if k == "bullets":
        return len(ITEM.findall(t)) == c["n"]
    if k == "paragraphs":
        return len([p for p in re.split(r"\n\s*\n", t) if p.strip()]) == c["n"]
    if k == "title":
        return bool(re.search(r"<<[^<>\n]+>>", t))
    if k == "other_lang":
        return lang_of(t) == c["lang"]
    if k == "quotes":
        return t[:1] in "\"«“" and t[-1:] in "\"»”"
    return False


def last_number(t):
    nums = re.findall(r"-?\d+(?:[.,]\d+)?", re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}\b)", "", t))
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", "."))
    except ValueError:
        return None


def parse_json(t):
    t = re.sub(r"```(?:json)?", "", t)
    starts = [x for x in (t.find("{"), t.find("[")) if x != -1]
    if not starts:
        return None
    i = min(starts)
    cl = "}" if t[i] == "{" else "]"
    j = t.rfind(cl)
    if j > i:
        try:
            return json.loads(t[i:j + 1])
        except Exception:
            pass
    try:
        return json.JSONDecoder().raw_decode(t[i:])[0]
    except Exception:
        return None


def norm(x):
    return str(x).strip().lower()


def score_json(exp, t):
    d = parse_json(t)
    if d is None:
        return 0.0, "не JSON"
    s, note = 1 / 3, "валиден"
    if exp["type"] == "object":
        if not isinstance(d, dict):
            return s, "не объект"
        if all(k in d for k in exp["keys"]):
            s += 1 / 3
        vals = exp["values"]
        ok = sum(norm(d.get(k)) == norm(v) if not isinstance(v, list) else d.get(k) == v for k, v in vals.items())
        s += ok / len(vals) / 3
        return s, f"значений верно {ok}/{len(vals)}"
    if not isinstance(d, list):
        if isinstance(d, dict) and len(d) == 1 and isinstance(list(d.values())[0], list):
            d = list(d.values())[0]
        else:
            return s, "не массив"
    if len(d) == exp["n"] and all(isinstance(x, dict) and all(k in x for k in exp["keys"]) for x in d):
        s += 1 / 3
    m = {norm(x.get("country")): norm(x.get("capital")) for x in d if isinstance(x, dict)}
    ok = sum(m.get(norm(c)) == norm(cap) for c, cap in exp["values"].items())
    s += ok / len(exp["values"]) / 3
    return s, f"пар верно {ok}/{len(exp['values'])}"


def score_tools(it, r):
    calls = [x[1] for x in r["log"] if x[0] == "assistant" and CALL.search(x[1])]
    called_any = any(x[0] == "tool" for x in r["log"])
    final = strip_think(r["out"])
    if not it["need"]:
        return (1.0 if not called_any and final else 0.0), ("без вызова" if not called_any else "вызвал зря")
    good = [c for c in calls if it["need"] in c]
    s = 0.25 * bool(good) + 0.25 * any(it["arg"].lower() in c.lower() for c in good)
    flat = lambda x: re.sub(r"(?<=\d)[ ,\u00a0\u202f](?=\d)", "", x.lower())
    used = bool(good) and all(flat(f) in flat(final) for f in it["facts"])
    s += 0.5 * used
    return s, f"вызов {'да' if good else 'нет'}, ответ по результату {'да' if used else 'нет'}"


def extract_code(t):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", t, re.S)
    if blocks:
        return max(blocks, key=len)
    if "```" in t:
        return t.split("```", 2)[1].removeprefix("python").removeprefix("py")
    return t


def run_py(prog, stdin="", timeout=10):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        open(p, "w", encoding="utf-8").write(prog)
        try:
            r = subprocess.run([sys.executable, "-I", "-X", "utf8", p], input=stdin, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, cwd=d)
            return r.returncode, r.stdout[-2000:], r.stderr[-1500:]
        except subprocess.TimeoutExpired:
            return -9, "", "timeout"


def score_pysmall(it, t):
    code = extract_code(t)
    if it["func"] not in code:
        return 0.0, "нет функции"
    prog = code + "\n\nimport json as _j,sys as _s\n_t=_j.loads(_s.stdin.read())\n_ok=0\nfor a,e in _t:\n" \
        f"    try:\n        _ok+= ({it['func']})(*a)==e\n    except Exception:\n        pass\nprint('@@', _ok)\n"
    rc, out, err = run_py(prog, json.dumps(it["tests"]))
    m = re.search(r"@@ (\d+)", out)
    if not m:
        return 0.0, "не запустилось: " + err.strip().splitlines()[-1][:80] if err.strip() else "не запустилось"
    n = int(m.group(1))
    return n / len(it["tests"]), f"тестов {n}/{len(it['tests'])}"


def pyopen_run(t):
    code = extract_code(t)
    try:
        ast.parse(code)
    except SyntaxError as e:
        return False, f"синтаксическая ошибка: {e.msg} (строка {e.lineno})"
    rc, out, err = run_py(code, "1\n2\n3\nда\nyes\nq\n" * 5, timeout=5)
    tail = err.strip().splitlines()[-1] if err.strip() else ""
    if rc == 0 or "EOFError" in tail:
        return True, "запустился без ошибок" + (f"; вывод: {out.strip()[:300]}" if out.strip() else "")
    if tail == "timeout":
        return True, "запустился, ждал ввода/работал дольше 5 с (для игры с циклом это нормально)"
    return True, f"компилируется, но при запуске ошибка: {tail[:200]}"


# ======================================================================
# СУДЬЯ
# ======================================================================
JUDGE_SYS = ("You are a strict but fair grader of answers written by an assistant. You get the user's request and the "
             "assistant's answer (its hidden reasoning is removed). Grade only the answer. Write a short reason (1-3 sentences, "
             "in English), then the last line exactly: SCORE: <number>.")
RUBRIC = {
    "knowledge": "Compare with the reference answer. 2 = correct (wording may differ, extra correct details are fine); "
                 "1 = partly correct or correct but with a notable error; 0 = wrong, irrelevant, or no real answer. "
                 "Score is 0, 1 or 2.",
    "pyopen": "Judge the program for the request (0-10): does it do what was asked, is it complete (not a stub), is the logic "
              "correct, does it run (see the run result), is it reasonably clean. 10 = complete, correct, runs; 7 = works with "
              "small flaws; 4 = partly does the task or has a real bug; 1 = barely related or broken; 0 = no code.",
    "poem": "Judge the poem (0-10): fits the request (topic, form, length), it is a poem (lines, rhythm, rhyme if usual for the "
            "language), meaning is coherent, language is correct and natural, no repetition loops. 10 = good poem a person "
            "would enjoy; 5 = acceptable but weak; 2 = barely a poem or largely incoherent; 0 = not a poem / off-topic.",
    "essay": "Judge the essay (0-10): on topic and answers the request (length/structure if asked), has an introduction, body and "
             "conclusion, ideas are coherent and not repeated, language is correct and natural. 10 = good school essay; 5 = "
             "acceptable but shallow or with errors; 2 = mostly repetitive or incoherent; 0 = off-topic or not an essay.",
    "chat": "Judge the answer (0-10): helpful and relevant to the request, correct, complete enough, clear, appropriate length, "
            "natural language. 10 = excellent; 7 = good with small issues; 4 = partly helpful or has errors; 1 = barely "
            "helpful; 0 = wrong, off-topic or nonsense.",
}
SCALE = {"knowledge": 2}


_OR_KEY = None
_OR_STATS = {"in": 0, "out": 0, "cost": 0.0, "n": 0}


def load_openrouter_key():
    global _OR_KEY
    if _OR_KEY:
        return _OR_KEY
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not k:
        for p in ("openrouter_key.txt", os.path.join(os.path.dirname(os.path.abspath(__file__)), "openrouter_key.txt")):
            if os.path.exists(p):
                k = open(p, encoding="utf-8").read().strip()
                if k:
                    break
    if not k:
        sys.exit("Не найден ключ OpenRouter (переменная OPENROUTER_API_KEY или файл openrouter_key.txt).")
    _OR_KEY = k
    return k


def find_judge(url):
    import bench_translate as BT
    return BT.find_judge(url)


def ask_judge(base, model, name, it, answer, extra, openrouter=False):
    lang_note = ""
    if lang_of(answer) != it["lang"] and name != "pyopen":
        lang_note = f"\nNOTE: the request is in {it['lang']}, but the answer seems to be in {lang_of(answer)} — penalise this."
    user = (f"RUBRIC: {RUBRIC[name]}\n\nUSER REQUEST:\n{it['prompt']}\n"
            + (f"\nREFERENCE ANSWER:\n{it['ref']}\n" if name == "knowledge" else "")
            + f"\nASSISTANT ANSWER:\n{answer[:6000]}\n" + (f"\n{extra}\n" if extra else "") + lang_note)
    body = {"model": model, "temperature": 0, "max_tokens": 400,
            "messages": [{"role": "system", "content": JUDGE_SYS}, {"role": "user", "content": user}]}
    headers = {"Content-Type": "application/json"}
    if openrouter:
        body["reasoning"] = {"enabled": False}
        headers["Authorization"] = "Bearer " + load_openrouter_key()
        url = "https://openrouter.ai/api/v1/chat/completions"
    else:
        body["reasoning_effort"] = "none"   # LM Studio: выключает мышление в запросе (проверено 2026-10-28 на Gemma 4 E4B)
        url = base + "/v1/chat/completions"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.loads(r.read().decode("utf-8"))
    if openrouter and isinstance(resp.get("usage"), dict):
        u = resp["usage"]
        _OR_STATS["in"] += int(u.get("prompt_tokens", 0) or 0)
        _OR_STATS["out"] += int(u.get("completion_tokens", 0) or 0)
        _OR_STATS["cost"] += float(u.get("cost", 0.0) or 0.0)
        _OR_STATS["n"] += 1
    txt = resp["choices"][0]["message"]["content"] or ""
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    if "<channel|>" in txt or re.match(r"\s*(Thinking Process|\*\*Analyze)", txt):   # судья должен отвечать без мыслей
        raise RuntimeError("судья думает (Enable Thinking включён) — выключи в LM Studio")
    m = re.findall(r"SCORE\s*:\s*\**\s*(\d+(?:\.\d+)?)", txt, re.I)
    if not m:   # судья не дописал оценку (напр. включено мышление и съело max_tokens) — не ставим 0, а считаем ошибкой
        raise RuntimeError("нет SCORE в ответе судьи: " + txt[-120:].replace("\n", " "))
    top = SCALE.get(name, 10)
    v = min(top, float(m[-1]))
    return v / top, txt[-600:]


def loop_like(t):
    """Цикл: одна и та же строка/предложение ≥3 раза или доля уникальных 4-грамм слов < 0.5."""
    sents = [s.strip().lower() for s in re.split(r"[.!?\n]+", t) if len(s.strip()) > 8]
    if sents and max(sents.count(s) for s in set(sents)) >= 3:
        return True
    w = t.lower().split()
    g = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    return len(g) > 40 and len(set(g)) / len(g) < 0.5


# Старые прогоны через LM Studio (до 2026-10-25): поле looped в них = «ответ упёрся в лимит токенов» (finish_reason=length),
# а не цикл. У таких ответов цикл определяется только по тексту. Новые прогоны пишут отдельно cut и looped.
LM_LEGACY = {"g3", "g31", "g4", "qw25", "qw3", "qw3t", "lfm25", "falc", "smol", "smol135", "p20", "p20f", "p21", "p215", "f21", "beta7_lm"}


def base_tag(tag):
    """«g1s100~e4b_flip» -> «g1s100»: тег модели без прохода и без набора судьи."""
    return tag.removesuffix("_flip").split("~")[0]


def is_loop(tag, r, ans, judged=False):
    if "cut" in r:
        return bool(r["looped"])
    if base_tag(tag) in LM_LEGACY:
        return loop_like(ans)
    return bool(r["looped"]) or (judged and loop_like(ans))


JUDGE_DROP = ("score", "note", "judge", "rejudged_cut")


def sync_judge_set(src, dst):
    """Копия ответов res_<src> в res_<dst> для отдельного судьи: новые/изменённые ответы — без оценок (оценятся заново),
    уже оценённые этим судьёй — остаются. Основной файл не трогается."""
    s, d = load_res(src), load_res(dst)
    new = 0
    for i, r in s.items():
        if i.startswith("_"):
            continue
        if i not in d or d[i].get("out") != r.get("out"):
            d[i] = {k: v for k, v in r.items() if k not in JUDGE_DROP}
            new += 1
    save_res(dst, d)
    print(f"{src} -> {dst}: ответов {len([k for k in d if not k.startswith('_')])}, новых/изменённых {new}")


def cmd_score(a):
    if a.judge_set:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", a.judge_set):
            sys.exit("--judge-set: только латиница, цифры, _ и -")
        if "~" in a.tag:
            sys.exit("--judge-set: укажи обычный тег модели (без ~)")
        T = f"{a.tag}~{a.judge_set}"
        sync_judge_set(a.tag, T)
        if os.path.exists(res_path(a.tag + "_flip")):
            sync_judge_set(a.tag + "_flip", T + "_flip")
        if a.judge_name == "gemma":               # защита: загружен должен быть именно этот судья
            a.judge_name = a.judge_set
        a.tag = T
    for tag in [a.tag] + ([a.tag + "_flip"] if os.path.exists(res_path(a.tag + "_flip")) else []):
        score_one(a, tag)
    report(a.tag)


def score_one(a, tag):
    res = load_res(tag)
    judged = defaultdict(int)
    items = {it["id"]: (n, it) for n, b in banks() for it in b}
    base = model = None
    def need(i, r):
        if "score" not in r or a.rescore:
            return True
        name = items[i][0]
        if a.rescore_code and name not in JUDGED:
            return True
        # судье раньше сказали «цикл» и срезали балл до 0.3, хотя ответ просто упёрся в лимит — переоценить
        return (a.rejudge_cut and name in JUDGED and name != "knowledge" and not r.get("rejudged_cut")
                and r.get("looped") and "cut" not in r and base_tag(tag) in LM_LEGACY
                and not loop_like(strip_think(r["out"])))
    todo = [i for i, r in res.items() if i in items and need(i, r)]
    print(f"Оценить: {len(todo)}", flush=True)
    pending = []                                  # судейные: (id, бенч, вопрос, ответ, доп., потолок) — считаются ниже, параллельно
    for k, i in enumerate(todo):
        r = res[i]
        name, it = items[i]
        ans = strip_think(r["out"])
        if name == "tools":
            s, note = score_tools(it, r)
        elif not ans:
            s, note = 0.0, "пустой ответ"
        elif name == "instr":
            ok = [cons_ok(c, ans) for c in it["cons"]]
            s, note = sum(ok) / len(ok), " ".join(f"{c['k']}:{'+' if o else '-'}" for c, o in zip(it["cons"], ok))
            if is_loop(tag, r, ans) or len(ans.split()) < 3:
                s, note = 0.0, "цикл/пусто"
        elif name in ("reading", "wordmath"):
            v = last_number(ans)
            s, note = float(v is not None and abs(v - it["answer"]) < 1e-6), f"число {v}, надо {it['answer']}"
        elif name == "json":
            s, note = score_json(it["exp"], ans)
        elif name == "mcq":
            low = ans.lower()
            m = re.search(r"(?:^|[\s(*«\"])([abcd])\)", low) or re.match(r"\s*\**([abcd])\b", low) or \
                re.search(r"(?:ответ|answer|réponse)\s*[:\-—]?\s*\**\(?([abcd])\b", low)
            got = m.group(1) if m else None
            if not got:
                hits = [c for c, o in zip("abcd", it["options"]) if o.lower() in low]
                got = hits[0] if len(hits) == 1 else None
            s, note = float(got == it["answer"]), f"выбрал {got}, верно {it['answer']}"
        elif name == "pysmall":
            s, note = score_pysmall(it, ans)
        else:                                     # судья
            if a.judge_limit is not None and judged[name] >= a.judge_limit:
                continue
            judged[name] += 1
            if base is None:
                if getattr(a, "openrouter", False):
                    load_openrouter_key()
                    base, model = "openrouter", a.openrouter_model
                    print(f"Судья (OpenRouter): {model}", flush=True)
                else:
                    base, model = find_judge(a.judge_url)
                    if not base:
                        sys.exit("LM Studio не найден. Укажи: --judge-url http://IP:1234")
                    print(f"Судья: {model} @ {base}", flush=True)
                    if a.judge_name.lower() not in model.lower():
                        sys.exit(f"Загружена модель «{model}», а судья должен содержать «{a.judge_name}». "
                                 "Выгрузи лишнее, загрузи Gemma в LM Studio (или --judge-name другое_имя).")
            extra, cap = "", 1.0
            if name == "pyopen":
                ok, run = pyopen_run(ans)
                extra = "RUN RESULT: " + run
                cap = 1.0 if ok else 0.3
            looped = is_loop(tag, r, ans, judged=True)
            if looped and name != "knowledge":
                extra += "\nNOTE: the answer falls into a repetition loop (text repeats or was cut off by the loop detector)."
                cap = min(cap, 0.3)
            if r.get("looped") and not looped:
                r["rejudged_cut"] = True
            pending.append((i, name, it, ans, extra, cap))
            continue
        r["score"], r["note"] = round(s, 4), note
        if name in JUDGED:
            r["judge"] = model
        if k % 25 == 0 or name in JUDGED:
            print(f"[{k + 1}/{len(todo)}] {name:9s} {s:.2f}  {note[:90]!r}", flush=True)
        if k % 25 == 0:
            save_res(tag, res)
    save_res(tag, res)
    if pending:
        W = max(1, a.judge_workers)
        print(f"Судье: {len(pending)} ответов, потоков {W}", flush=True)

        def judge_one(p):
            i, name, it, ans, extra, cap = p
            for attempt in range(4):
                try:
                    s, note = ask_judge(base, model, name, it, ans, extra, openrouter=getattr(a, "openrouter", False))
                    return i, name, min(s, cap), note
                except Exception as e:            # перегруз/обрыв LM Studio или OpenRouter — повтор
                    err = e
                    time.sleep(3 if getattr(a, "openrouter", False) else 5)
            return i, name, None, f"ошибка судьи: {err}"

        from concurrent.futures import ThreadPoolExecutor
        done = 0
        with ThreadPoolExecutor(max_workers=W) as ex:
            for i, name, s, note in ex.map(judge_one, pending):
                done += 1
                if s is not None:
                    res[i]["score"], res[i]["note"], res[i]["judge"] = round(s, 4), note, model
                print(f"[судья {done}/{len(pending)}] {name:9s} {'—' if s is None else f'{s:.2f}'}  {note[:80]!r}", flush=True)
                if done % 10 == 0:
                    save_res(tag, res)
        if getattr(a, "openrouter", False) and _OR_STATS["n"] > 0:
            print(f"[OpenRouter] оценок: {_OR_STATS['n']}, вход: {_OR_STATS['in']:,} ток, выход: {_OR_STATS['out']:,} ток, "
                  f"стоимость: ${_OR_STATS['cost']:.4f}", flush=True)
            try:
                os.makedirs(DIR, exist_ok=True)
                with open(os.path.join(DIR, "openrouter_usage.jsonl"), "a", encoding="utf-8") as lf:
                    lf.write(json.dumps({
                        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "tag": tag,
                        "model": model,
                        "n": _OR_STATS["n"],
                        "in_tokens": _OR_STATS["in"],
                        "out_tokens": _OR_STATS["out"],
                        "cost_usd": round(_OR_STATS["cost"], 6),
                    }, ensure_ascii=False) + "\n")
            except Exception as e:
                print(f"[OpenRouter] не удалось записать лог: {e}", flush=True)
    if base:
        res["_judge"] = {"bench": "_", "out": model, "looped": False, "score": 0}
    save_res(tag, res)


# ======================================================================
# ОТЧЁТ И СРАВНЕНИЕ
# ======================================================================
ESSAY_DEFAULT_WORDS = 150


def essay_len_factor(prompt, out):
    """Сочинение короче просимого — не сочинение, как бы судья ни оценил. Цель — число слов из задания («150 слов»),
    иначе 150. До 60 % цели — полный балл, короче — множитель (доля / 0.6)²: 60 слов из 150 → ×0.44, 40 → ×0.2.
    Применяется при чтении результатов (отчёт, сравнение, таблица) — переоценивать судьёй не нужно."""
    m = re.search(r"(\d+)\s*(?:слов|words|mots)", prompt)
    target = int(m.group(1)) if m else ESSAY_DEFAULT_WORDS
    n = len(strip_think(out).split())
    return min(1.0, (n / (0.6 * target)) ** 2)


def load_both(tag):
    """Ответы обоих проходов: ключ (id, думал ли). У essay балл умножается на essay_len_factor (исходный — score_raw)."""
    items = {it["id"]: it for _, b in banks() for it in b}
    out = {}
    for t in (tag, tag + "_flip"):
        for i, r in load_res(t).items():
            if i in items and "score" in r:
                if r.get("bench") == "essay" and ESSAY_LEN:
                    r = dict(r, score_raw=r["score"], score=round(r["score"] * essay_len_factor(items[i]["prompt"], r["out"]), 4))
                out[(i, r.get("think", items[i]["think"] != t.endswith("_flip")))] = r
    return out


def table(tag):
    items = {it["id"]: it for _, b in banks() for it in b}
    by = defaultdict(lambda: defaultdict(list))
    for (i, _), r in load_both(tag).items():
        if i in items and "score" in r:
            it = items[i]
            by[r["bench"]]["all"].append(r["score"])
            by[r["bench"]]["THINK" if r.get("think", it["think"]) else "NOTHINK"].append(r["score"])
            by[r["bench"]][it["lang"]].append(r["score"])
            by[r["bench"]]["loops"].append(float(is_loop(tag if not tag.endswith("_flip") else tag, r, strip_think(r["out"]))))
            if r["bench"] == "tools":     # отдельно: вызов нужен / ловушка (вызывать не надо) — для формулы ниже
                kind = "need" if it.get("need") else "trap"
                for col in ("all", "THINK" if r.get("think", it["think"]) else "NOTHINK", it["lang"]):
                    by["tools"][kind + "|" + col].append(r["score"])
    return by


def bench_val(by, b, c):
    """Среднее по бенчу в столбце c. tools: геометрическое среднее «вызвал, когда нужно» и «не вызвал, когда не нужно» —
    модель, которая никогда не вызывает инструменты, получает ~0, а не 24 % за ловушки."""
    d = by[b]
    if b == "tools" and c != "loops":
        r, t = d.get("need|" + c), d.get("trap|" + c)
        return (sum(r) / len(r) * sum(t) / len(t)) ** 0.5 if r and t else None
    return sum(d[c]) / len(d[c]) if d.get(c) else None


def report(tag):
    by = table(tag)
    pc = lambda v: f"{100 * v:.1f}%" if v is not None else "—"
    print(f"\n=== {tag}   (балл 0–100 %; tools — геом. среднее «вызвал, когда нужно» и «не вызвал, когда не нужно»)")
    print(f"{'бенч':10s} {'n':>4s} {'итого':>7s} {'THINK':>7s} {'NOTH':>7s} {'ru':>7s} {'en':>7s} {'fr':>7s} {'циклы':>7s}")
    means = []
    for b in ORDER:
        if b in by:
            d = by[b]
            V = lambda c: bench_val(by, b, c)
            means.append(V("all") if V("all") is not None else 0.0)
            print(f"{b:10s} {len(d['all']):4d} {pc(V('all')):>7s} {pc(V('THINK')):>7s} {pc(V('NOTHINK')):>7s} "
                  f"{pc(V('ru')):>7s} {pc(V('en')):>7s} {pc(V('fr')):>7s} {pc(V('loops')):>7s}")
    if means:
        cols = ["all", "THINK", "NOTHINK", "ru", "en", "fr", "loops"]
        avg = {}
        for c in cols:
            v = [bench_val(by, b, c) for b in ORDER if b in by and bench_val(by, b, c) is not None]
            avg[c] = f"{100 * sum(v) / len(v):.1f}%" if v else "—"
        n = sum(len(by[b]["all"]) for b in ORDER if b in by)
        print(f"{'СРЕДНЕЕ':10s} {n:4d} {avg['all']:>7s} {avg['THINK']:>7s} {avg['NOTHINK']:>7s} "
              f"{avg['ru']:>7s} {avg['en']:>7s} {avg['fr']:>7s} {avg['loops']:>7s}   (среднее по бенчам, каждый с весом 1)")


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def cmd_compare(a):
    A, B = load_both(a.tag), load_both(a.tag2)
    ids = [i for i in A if i in B]
    by = defaultdict(list)
    for i in ids:
        by[A[i]["bench"]].append((A[i]["score"], B[i]["score"]))
    print(f"\n=== {a.tag} (A) против {a.tag2} (B), общие пары вопрос+режим")
    print(f"{'бенч':10s} {'n':>4s} {'A':>7s} {'B':>7s} {'B−A':>8s} {'B лучше':>8s} {'хуже':>5s} {'p':>6s}")
    for b in ORDER:
        if b in by:
            v = by[b]
            sa, sb = sum(x for x, _ in v) / len(v), sum(y for _, y in v) / len(v)
            w, l = sum(y > x for x, y in v), sum(y < x for x, y in v)
            p = sign_p(w, l)
            print(f"{b:10s} {len(v):4d} {100 * sa:6.1f}% {100 * sb:6.1f}% {100 * (sb - sa):+6.1f}пп {w:8d} {l:5d} {p:6.3f}"
                  + ("  *" if p < 0.05 else ""))
    allv = [x for v in by.values() for x in v]
    if allv:
        w, l = sum(y > x for x, y in allv), sum(y < x for x, y in allv)
        print(f"{'ВСЕ':10s} {len(allv):4d} {'':6s} {'':6s} {'':6s} {w:8d} {l:5d} {sign_p(w, l):6.3f}   (* — p < 0.05)")


def cmd_thinkcmp(a):
    """Каждый вопрос в обоих режимах: res_<tag> + res_<tag>_flip. Попарно: с мыслями против без."""
    A, B = load_res(a.tag), load_res(a.tag + "_flip")
    items = {it["id"]: it for _, b in banks() for it in b}
    by = defaultdict(list)
    for i, r in A.items():
        if i in items and i in B and "score" in r and "score" in B[i]:
            th = r.get("think", items[i]["think"])
            t, n = (r["score"], B[i]["score"]) if th else (B[i]["score"], r["score"])
            by[r["bench"]].append((n, t))
    print(f"\n=== {a.tag}: один и тот же вопрос с мыслями и без")
    print(f"{'бенч':10s} {'n':>4s} {'NOTH':>7s} {'THINK':>7s} {'Δ':>8s} {'мысли лучше':>12s} {'хуже':>5s} {'p':>6s}")
    for b in ORDER:
        if b in by:
            v = by[b]
            sn, st = sum(x for x, _ in v) / len(v), sum(y for _, y in v) / len(v)
            w, l = sum(y > x for x, y in v), sum(y < x for x, y in v)
            p = sign_p(w, l)
            print(f"{b:10s} {len(v):4d} {100 * sn:6.1f}% {100 * st:6.1f}% {100 * (st - sn):+6.1f}пп {w:12d} {l:5d} {p:6.3f}"
                  + ("  *" if p < 0.05 else ""))


GOOD = {
    "poem": ("Напиши четверостишие про осень с рифмой.", "Осень в золото оделась,\nЛистья кружатся в тиши.\nНа душе вдруг потеплело —\nМного света у души.", "ru"),
    "chat": ("Как быстро заснуть, если не спится?", "Попробуйте так: за час до сна уберите телефон и приглушите свет, проветрите комнату, "
             "сделайте несколько медленных вдохов и выдохов. Если мысли мешают, запишите их на бумагу. Если не заснули за 20 минут, "
             "встаньте, почитайте при тусклом свете и вернитесь в постель, когда захочется спать.", "ru"),
    "pyopen": ("Напиши программу: угадай число от 1 до 10.", "import random\n\nsecret = random.randint(1, 10)\nwhile True:\n    "
               "guess = int(input('Угадай число от 1 до 10: '))\n    if guess == secret:\n        print('Верно!')\n        break\n    "
               "print('Больше' if guess < secret else 'Меньше')\n", "ru"),
}


def cmd_calib(a):
    """Проверка судьи на ЗАВЕДОМО известных ответах: эталон знаний должен получить 2, чужой эталон — 0; хорошие ответы — высоко."""
    import random
    base, model = find_judge(a.judge_url)
    if not base:
        sys.exit("LM Studio не найден. Укажи: --judge-url http://IP:1234")
    print(f"Судья: {model}")
    K = [it for it in dict(banks({"knowledge"})).get("knowledge", [])]
    rnd = random.Random(7)
    pick = rnd.sample(K, 12)
    ok = bad = 0
    for it in pick:
        other = rnd.choice([x for x in K if x["id"] != it["id"]])
        good, _ = ask_judge(base, model, "knowledge", it, it["ref"], "")
        wrong, _ = ask_judge(base, model, "knowledge", it, other["ref"], "")
        ok += good == 1.0
        bad += wrong == 0.0
        print(f"эталон → {2 * good:.0f} (надо 2)   чужой ответ → {2 * wrong:.0f} (надо 0)   {it['prompt'][:60]}")
    print(f"верно: эталоны {ok}/12, чужие {bad}/12")
    for name, (q, ans, lg) in GOOD.items():
        it = {"prompt": q, "lang": lg}
        s, txt = ask_judge(base, model, name, it, ans, "RUN RESULT: запустился без ошибок" if name == "pyopen" else "")
        print(f"хороший ответ, {name}: {10 * s:.0f}/10   {txt[-160:]!r}")


def cmd_show(a):
    res = load_res(a.tag)
    items = {it["id"]: it for _, b in banks() for it in b}
    rows = [(i, r) for i, r in res.items() if r.get("bench") == a.bench]
    for i, r in rows[:a.n]:
        it = items[i]
        print("=" * 80)
        print(f"{i}  {it['lang']}  {'THINK' if it['think'] else 'NOTHINK'}  балл {r.get('score')}  {r.get('note', '')[:400]}")
        print("ВОПРОС:", it["prompt"][:600])
        print("ОТВЕТ:", r["out"][:1500])


def score_and_board(a):
    """score + обновление leaderboard.html (в т.ч. при Ctrl+C — по тому, что успело оценить)."""
    try:
        cmd_score(a)
    finally:
        try:
            import make_leaderboard
            make_leaderboard.main()
        except Exception as e:
            print("leaderboard.html не обновлён:", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "score", "report", "compare", "show", "thinkcmp", "calib"])
    ap.add_argument("--model")
    ap.add_argument("--lmstudio", action="store_true", help="отвечает модель из LM Studio (без tools)")
    ap.add_argument("--lmstudio-url", default="")
    ap.add_argument("--workers", type=int, default=1, help="gen --lmstudio: запросов одновременно (контекст LM Studio делится между ними)")
    ap.add_argument("--ctx", type=int, default=4096, help="gen --lmstudio --workers: контекст, загруженный в LM Studio")
    ap.add_argument("--batch", type=int, default=1, help="gen по .pth: вопросов в одной пачке (16–32 — в разы быстрее; tools всё равно по одному)")
    ap.add_argument("--suffix", default="", help="gen --lmstudio: дописать к сообщению пользователя (Qwen3: \" /no_think\" или \" /think\")")
    ap.add_argument("--gguf", default="", help="gen: свой llama-server с этим GGUF вместо LM Studio (грузит и выгружает сам)")
    ap.add_argument("--llama-server", default="", help="путь к бинарнику llama-server")
    ap.add_argument("--nolimit", action="store_true", help="gen: без лимитов MAX_NEW (предохранитель 4096 токенов)")
    ap.add_argument("--temp", type=float, default=0.1, help="gen: температура (весь бенч сделан при 0.1)")
    ap.add_argument("--recut", action="store_true", help="gen: заново сгенерировать только ответы, обрезанные лимитом токенов (вместе с --max-mult 2)")
    ap.add_argument("--max-mult", type=float, default=1.0, help="gen: множитель лимита токенов ответа (для моделей с длинными мыслями)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--tag2")
    ap.add_argument("--bench", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--judge-url", default="")
    ap.add_argument("--judge-name", default="gemma", help="score: подстрока имени модели-судьи (защита от случайно загруженной не той модели)")
    ap.add_argument("--openrouter", action="store_true", help="score: использовать судью через OpenRouter API вместо LM Studio (ключ из OPENROUTER_API_KEY или openrouter_key.txt)")
    ap.add_argument("--openrouter-model", default="google/gemma-4-26b-a4b-it", help="score --openrouter: модель-судья на OpenRouter")
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--rescore-code", action="store_true", help="score: пересчитать всё, что проверяется кодом (без судьи)")
    ap.add_argument("--rejudge-cut", action="store_true", help="score: переоценить судьёй ответы старых LM Studio-прогонов, которые ошибочно считались циклом (были просто обрезаны лимитом)")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--flip", action="store_true", help="gen: только проход 2 (обратный режим мыслей)")
    ap.add_argument("--plain", action="store_true", help="gen --lmstudio: чужая модель (Gemma и т.п.) — без «.»-переключателя, один проход")
    ap.add_argument("--lang", default="", help="только вопросы этого языка (ru/en/fr), для gen/score/report/compare")
    ap.add_argument("--one", action="store_true", help="gen: только проход 1 (каждый вопрос один раз)")
    ap.add_argument("--judge-workers", type=int, default=1, help="score: запросов к судье одновременно (LM Studio делит контекст между ними: ~3k токенов на поток)")
    ap.add_argument("--judge-limit", type=int, default=None,
                    help="score: судье не больше N ответов на бенч (0 — только код; для калибровки 5–10; потом без флага — доделает остальное)")
    ap.add_argument("--judge-set", default="",
                    help="score: оценки отдельным судьёй (напр. e4b) в res_<тег>~<набор>.json — не попадают в основную таблицу, "
                         "в leaderboard.html выбираются списком «Таблица»; судья должен содержать это имя (или --judge-name)")
    a = ap.parse_args()
    global LANG
    LANG = a.lang or None
    {"gen": cmd_gen, "score": score_and_board, "report": lambda a: report(a.tag), "compare": cmd_compare, "show": cmd_show, "thinkcmp": cmd_thinkcmp, "calib": cmd_calib}[a.cmd](a)


if __name__ == "__main__":
    main()
