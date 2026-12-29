"""
dpp-gpt arithmetic & equations benchmark (2,200 tasks, RU / EN / FR).

Covers 25 task types across 7 magnitude scales (up to 10^40) and 4 difficulty levels.
Uses the fixed question bank `bench_math_tasks.json` (pass `--regen` to generate a fresh bank).

Usage:
  python bench_math.py --lmstudio --plain --out bench_math_mymodel.json
  python bench_math.py --model checkpoint.pth --arch pro225 --out report.json
  python bench_math.py --cat add,mul --n 20 --think
  python bench_math.py --list
"""

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import OrderedDict, defaultdict
from fractions import Fraction

import torch
import torch.nn as nn
from torch.nn import functional as F
from tokenizers import Tokenizer

BASE = os.path.dirname(os.path.abspath(__file__))

# ==========================================
# ПАРАМЕТРЫ МОДЕЛИ — должны совпадать с ai4.py
# ==========================================
n_embd = 1024
n_head = 16
n_kv_head = 4
n_layer = 20
ffn_dim = None
block_size = 8192
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

BRAIN_FILE = "brain_gpt.pth"
TOKENIZER_FILE = "my_tokenizer.json"
TASKS_FILE = "bench_math_tasks.json"
BANK_PER_COMBO = 40   # сколько задач на пару «тип + разрядность» лежит в банке (~2100 задач;
                      # при 12 было 636 — разница меньше ~5 п.п. тонула в шуме)

# ==========================================
# 1. ЗАДАЧИ
# ==========================================

# Разрядность: сколько десятичных знаков в операндах.
MAGS = OrderedDict([
    ("1e4",  (1, 4)),
    ("1e6",  (5, 6)),
    ("1e8",  (7, 8)),
    ("1e9",  (9, 9)),
    ("1e12", (10, 12)),
    ("1e20", (13, 20)),
    ("1e40", (21, 40)),
])
MAG_LABEL = {
    "1e4":  "до 10 тысяч",
    "1e6":  "до миллиона",
    "1e8":  "до 100 миллионов",
    "1e9":  "до миллиарда",
    "1e12": "до триллиона",
    "1e20": "до 10^20",
    "1e40": "до 10^40",
    "-":    "мелкие",
}

# Уровни сложности. Числами, чтобы скос разрядов мог поднять на ступень.
LEVELS = {1: "простое", 2: "среднее", 3: "сложное", 4: "суперсложное"}
LEVEL_KEY = {"easy": 1, "medium": 2, "hard": 3, "extreme": 4,
             "простое": 1, "среднее": 2, "сложное": 3, "суперсложное": 4}

# Какие разрядности имеют смысл для какого типа. Умножение столбиком
# 40-значных чисел дало бы ответ в десятки тысяч токенов — в датасете таких
# нет, и спрашивать их бессмысленно.
CATS = OrderedDict([
    ("add",    ("сложение",            ["1e4", "1e6", "1e8", "1e9", "1e12", "1e20", "1e40"])),
    ("sub",    ("вычитание",           ["1e4", "1e6", "1e8", "1e9", "1e12", "1e20", "1e40"])),
    ("subneg", ("вычитание в минус",   ["1e4", "1e6", "1e9", "1e20"])),
    ("mul",    ("умножение",           ["1e4", "1e6", "1e8"])),
    ("div",    ("деление с остатком",  ["1e4", "1e6", "1e9"])),
    ("chain",  ("цепочка действий",    ["1e4", "1e6"])),
    ("eq1",    ("уравнение x+a=b",     ["1e4", "1e6", "1e9", "1e12", "1e20", "1e40"])),
    ("eqmul",  ("уравнение ax=b",      ["1e4", "1e6"])),
    ("linear", ("уравнение ax+b=c",    ["1e4", "1e6"])),
    ("distrib", ("раскрытие a(x+b)=c", ["1e4"])),
    ("sqdiff", ("(x-a)(x+a)=b",        ["1e4"])),
    ("subst",  ("подстановка x=N",     ["1e4", "1e6"])),
    ("subst2", ("подстановка двух",    ["1e4"])),
    ("sys",    ("система x+y, x-y",    ["1e4", "1e6"])),
    ("paren",  ("скобки (a+b)*c",      ["1e4", "1e6"])),
    ("pow",    ("степень (-a)^n",      ["-"])),
    ("frac",   ("дроби",               ["-"])),
    ("dec",    ("десятичные",          ["-"])),
    # Ниже — то, что лежит в math_06_logic. Формулировки взяты оттуда же:
    # спрашивать в форме, которой в обучении не было, значит мерить не модель,
    # а несовпадение шаблонов.
    ("cmp",    ("что больше/меньше",   ["-"])),
    ("range",  ("попадание в интервал", ["-"])),
    ("seq",    ("ряд с шагом",         ["-"])),
    ("rep",    ("повтори N раз",       ["-"])),
    ("cond",   ("если x>y то ... иначе", ["-"])),
    # Добавлены 2026-09-30: тоже из math_06_logic, формулировки оттуда же.
    ("logic",  ("логика переменных",   ["-"])),
    ("multi",  ("несколько примеров",  ["-"])),
])

PHRASE = {
    "ru": ["Вычисли: {e}", "Найди значение: {e}", "Посчитай: {e}", "{e}",
           "Найдите значение: {e}"],
    "en": ["Compute: {e}", "Find the value: {e}", "Calculate: {e}", "{e}",
           "Find the result of: {e}"],
    "fr": ["Calcule : {e}", "Trouve la valeur : {e}", "Évalue : {e}", "{e}"],
}
PHRASE_EQ = {
    "ru": ["Реши уравнение: {e}", "Найди значение: {e}", "{e}"],
    "en": ["Solve: {e}", "Solve the equation: {e}", "{e}"],
    "fr": ["Résoudre l'équation : {e}", "Calcule : {e}", "{e}"],
}
VARS = "xyzkidmnpqrstuvw"

# Эти типы уже содержат готовый вопрос — оборачивать их в «Вычисли: » нельзя.
BARE = {"cmp", "range", "seq", "rep", "cond", "logic", "multi"}

# Формулировки «логики переменных» — дословно из math_06_logic.LANG_DATA.
LOGIC_Q = {
    "ru": {"abc": "{a} больше {b}, но меньше {c}. Какое число {target}?",
           "big": "наибольшее", "small": "наименьшее",
           "assign": "{a} больше {b}, но меньше {c}. Известно, что это числа {vals}. Что чему равно?",
           "expr": "{a} больше {b}, но меньше {c}. Известно, что это выражения {exprs}. Что чему равно?"},
    "en": {"abc": "{a} is greater than {b}, but less than {c}. Which number is the {target}?",
           "big": "largest", "small": "smallest",
           "assign": "{a} is greater than {b}, but less than {c}. Given the numbers are {vals}, what is equal to what?",
           "expr": "{a} is greater than {b}, but less than {c}. Given the expressions are {exprs}, what is equal to what?"},
    "fr": {"abc": "{a} est plus grand que {b}, mais plus petit que {c}. Quel nombre est le {target} ?",
           "big": "plus grand", "small": "plus petit",
           "assign": "{a} est plus grand que {b}, mais plus petit que {c}. Sachant que ce sont les nombres {vals}, qu'est-ce qui est égal à quoi ?",
           "expr": "{a} est plus grand que {b}, mais plus petit que {c}. Sachant que ce sont les expressions {exprs}, qu'est-ce qui est égal à quoi ?"},
}
# Формулировки «нескольких примеров» — из gen_pretrain_echo.MULTI_ASK / LETTERS.
MULTI_ASK = {
    "ru": ["Реши примеры:", "Посчитай:", "Вычисли:", "Реши:", "Найди значения выражений:", "Сосчитай каждый пример:", ""],
    "en": ["Solve:", "Calculate:", "Work these out:", "Compute each:", "Find the values:", "Solve the examples:", ""],
    "fr": ["Résous :", "Calcule :", "Calculez :", "Trouve les valeurs :", "Résous les exemples :", "Calcule chaque exemple :", ""],
}
LETTERS = {"ru": "абвгдежз", "en": "abcdefgh", "fr": "abcdefgh"}


def num(rng, mag, lo_shift=0):
    """Случайное число в разрядности mag. lo_shift сужает вниз — так
    получается пара с большим скосом по величине.

    Ноль не возвращаем никогда: «x - 0 = 0» вырождается в задачу без
    вычислений, а скос при нуле считать не от чего."""
    lo, hi = MAGS[mag]
    d = rng.randint(max(1, lo - lo_shift), max(1, hi - lo_shift))
    if d == 1:
        return rng.randint(1, 9)
    return rng.randint(10 ** (d - 1), 10 ** d - 1)


def digits(n):
    return len(str(abs(int(n))))


def make_task(rng, cat, mag, lang, skewed):
    """Возвращает (выражение, эталон, тип сверки, оба операнда)."""
    shift = rng.randint(6, 12) if skewed else 0

    if cat in ("add", "sub", "subneg"):
        a = num(rng, mag)
        b = num(rng, mag, shift)
        if cat == "add":
            return f"{a} + {b}", str(a + b), "int", (a, b)
        if cat == "subneg":
            a, b = min(a, b), max(a, b)
            return f"{a} - {b}", str(a - b), "int", (a, b)
        a, b = max(a, b), min(a, b)
        return f"{a} - {b}", str(a - b), "int", (a, b)

    if cat == "mul":
        a = num(rng, mag)
        b = num(rng, mag, shift)
        return f"{a} * {b}", str(a * b), "int", (a, b)

    if cat == "div":
        b = rng.randint(2, 999)
        a = num(rng, mag)
        if a < b:
            a, b = b, a if a > 1 else 2
        return f"{a} / {b}", f"{a // b}|{a % b}", "divmod", (a, b)

    if cat == "chain":
        n_ops = 3 if mag == "1e4" else 5
        parts = [str(num(rng, mag))]
        acc = int(parts[0])
        for _ in range(n_ops - 1):
            op = rng.choice("++-")
            v = num(rng, mag)
            parts += [op, str(v)]
            acc = acc + v if op == "+" else acc - v
        return " ".join(parts), str(acc), "int", (acc, 0)

    if cat == "eq1":
        v = rng.choice(VARS)
        a = num(rng, mag)
        x = num(rng, mag, shift)
        if rng.random() < 0.5:
            return f"{v} + {a} = {x + a}", str(x), "int", (a, x)
        return f"{v} - {a} = {x - a}", str(x), "int", (a, x)

    if cat == "eqmul":
        v = rng.choice(VARS)
        k = rng.randint(2, 99)
        x = num(rng, mag)
        return f"{k}{v} = {k * x}", str(x), "int", (k, x)

    if cat == "subst":
        v = rng.choice(VARS)
        a = num(rng, mag)
        val = num(rng, mag)
        tmpl = {"ru": "{v}+{a}, при условии что {v}={val}",
                "en": "{v}+{a}, given that {v}={val}",
                "fr": "{v}+{a}, étant donné que {v}={val}"}[lang]
        return (tmpl.format(v=v, a=a, val=val), str(val + a), "int", (a, val))

    if cat == "linear":
        v = rng.choice(VARS)
        k = rng.randint(2, 99)
        b = num(rng, mag)
        x = num(rng, mag)
        return f"{k}{v} + {b} = {k * x + b}", str(x), "int", (b, x)

    if cat == "distrib":
        v = rng.choice(VARS)
        k = rng.randint(2, 19)
        b = rng.randint(2, 99)
        x = rng.randint(2, 99)
        return f"{k}({v} + {b}) = {k * (x + b)}", str(x), "int", (b, x)

    if cat == "sqdiff":
        v = rng.choice(VARS)
        a = rng.randint(2, 40)
        x = rng.randint(a + 1, 99)
        return f"({v} - {a})({v} + {a}) = {x * x - a * a}", str(x), "int", (a, x)

    if cat == "subst2":
        v1, v2 = rng.sample(VARS, 2)
        a, b = num(rng, mag), num(rng, mag)
        p, q = rng.randint(2, 99), rng.randint(2, 99)
        tmpl = {"ru": "{a} + {v1} + {b} + {v2}, где {v1} = {p} и {v2} = {q}",
                "en": "{a} + {v1} + {b} + {v2}, where {v1} = {p} and {v2} = {q}",
                "fr": "{a} + {v1} + {b} + {v2}, où {v1} = {p} et {v2} = {q}"}[lang]
        return (tmpl.format(a=a, b=b, v1=v1, v2=v2, p=p, q=q),
                str(a + b + p + q), "int", (a, b))

    if cat == "sys":
        x, y = num(rng, mag), num(rng, mag)
        if x < y:
            x, y = y, x
        # Сумма и разность обязаны быть одной чётности, иначе система
        # не имеет целого решения, а в датасете такие не встречаются.
        if (x + y) % 2:
            x += 1
        return (f"x + y = {x + y}, x - y = {x - y}",
                f"{x}|{y}", "pair", (x, y))

    if cat == "paren":
        a, b = num(rng, mag), num(rng, mag)
        c = rng.randint(2, 99)
        if rng.random() < 0.5:
            return f"({a} + {b}) * {c}", str((a + b) * c), "int", (a, b)
        s = (a + b) - (a + b) % c          # делим нацело: в данных остатка нет
        return f"({s - b} + {b}) / {c}", str(s // c), "int", (a, b)

    if cat == "pow":
        base = rng.randint(2, 12)
        e = rng.randint(2, 7)
        neg = rng.random() < 0.6
        val = (-base) ** e if neg else base ** e
        return (f"(-{base})^{e}" if neg else f"{base}^{e}",
                str(val), "int", (base, base))

    if cat == "frac":
        a, b = rng.randint(1, 9), rng.randint(1, 9)
        c, d = rng.randint(1, 9), rng.randint(1, 9)
        r = Fraction(a, b) + Fraction(c, d)
        return (f"{a} / {b} + {c} / {d}",
                f"{r.numerator} / {r.denominator}", "frac", (b, d))

    if cat == "dec":
        a = round(rng.uniform(1, 99), rng.randint(1, 2))
        b = round(rng.uniform(1, 99), rng.randint(1, 2))
        if rng.random() < 0.5:
            return f"{a} + {b}", f"{round(a + b, 2):g}", "dec", (a, b)
        a, b = max(a, b), min(a, b)
        return f"{a} - {b}", f"{round(a - b, 2):g}", "dec", (a, b)

    if cat == "cmp":
        bigger = rng.random() < 0.5
        if rng.random() < 0.5:                      # голое сравнение
            a, b = rng.randint(10, 99999), rng.randint(10, 99999)
            left, right = a, b
            q = {"ru": f"Что {'больше' if bigger else 'меньше'}: {a} или {b}?",
                 "en": f"What is {'larger' if bigger else 'smaller'}: {a} or {b}?",
                 "fr": (f"Qu'est-ce qui est "
                        f"{'plus grand' if bigger else 'plus petit'} : {a} ou {b} ?")}[lang]
        else:                                        # сравнение выражений
            a, c = rng.randint(10, 999), rng.randint(1, 99)
            b, d = rng.randint(10, 999), rng.randint(1, 99)
            left, right = a + c, b - d
            q = {"ru": f"Что {'больше' if bigger else 'меньше'}: {a} + {c} или {b} - {d}?",
                 "en": (f"What is {'larger' if bigger else 'smaller'}: "
                        f"{a} + {c} or {b} - {d}?"),
                 "fr": (f"Qu'est-ce qui est "
                        f"{'plus grand' if bigger else 'plus petit'} : "
                        f"{a} + {c} ou {b} - {d} ?")}[lang]
        want = max(left, right) if bigger else min(left, right)
        return q, str(want), "int", (left, right)

    if cat == "range":
        lo = rng.randint(10, 4000)
        hi = lo + rng.randint(100, 4000)
        inside = rng.random() < 0.5
        x = rng.randint(lo, hi) if inside else rng.choice(
            [rng.randint(1, lo - 1), rng.randint(hi + 1, hi + 2000)])
        q = {"ru": f"Лежит ли число {x} в диапазоне [{lo}, {hi}]?",
             "en": f"Is {x} within the range [{lo}, {hi}]?",
             "fr": f"Le nombre {x} est-il dans l'intervalle [{lo}, {hi}] ?"}[lang]
        yes = {"ru": ("Да", "Нет"), "en": ("Yes", "No"), "fr": ("Oui", "Non")}[lang]
        return q, yes[0] if lo <= x <= hi else yes[1], "text", (x, x)

    if cat == "seq":
        # Только неотрицательные: в датасете отрицательный ряд пишется как
        # «-85 - 83 - 81», где минус второго числа не отличить от тире.
        step = rng.choice([2, 3, 4, 5, 10])
        cnt = rng.randint(4, 7)
        start = rng.randint(0, 900)
        end = start + step * (cnt - 1)
        q = {"ru": f"выпиши числа от {start} до {end} с шагом {step}",
             "en": f"list the numbers from {start} to {end} with step {step}",
             "fr": f"écris les nombres de {start} à {end} par pas de {step}"}[lang]
        return (q, " ".join(str(start + step * i) for i in range(cnt)),
                "seq", (start, end))

    if cat == "rep":
        word = rng.choice(["solar panel", "чистая вода", "le vent du nord",
                           "energy storage", "горная тропа", "papier recyclé",
                           "quiet morning", "тёплый хлеб"])
        k = rng.randint(3, 12)
        q = {"ru": f'Напечатай "{word}" {k} раз',
             "en": f'Repeat "{word}" {k} times',
             "fr": f'Répète "{word}" {k} fois'}[lang]
        return q, f"{word}|{k}", "repeat", (k, k)

    if cat == "cond":
        x, y = rng.randint(1, 999), rng.randint(1, 999)
        gt = rng.random() < 0.5
        cond = (x > y) if gt else (x < y)
        val = (x - y) if cond else (x + y)
        sign = ">" if gt else "<"
        q = {"ru": f"Если x {sign} y то x - y иначе x + y. x = {x}; y = {y}.",
             "en": f"If x {sign} y then x - y else x + y. x = {x}; y = {y}.",
             "fr": f"Si x {sign} y alors x - y sinon x + y. x = {x}; y = {y}."}[lang]
        return q, str(val), "int", (x, y)

    if cat == "logic":
        pool = list("abcxyzpqr")
        if lang == "ru" and rng.random() < 0.5:
            pool = list("абвхузрст")
        v1, v2, v3 = rng.sample(pool, 3)          # порядок: v2 < v1 < v3
        L = LOGIC_Q[lang]
        sub = rng.choice(["abc", "assign", "expr"])
        if sub == "abc":
            big = rng.random() < 0.5
            q = L["abc"].format(a=v1, b=v2, c=v3, target=L["big" if big else "small"])
            return q, v3 if big else v2, "text", (0, 0)
        if sub == "assign":
            vals = sorted(rng.sample(range(1, 100), 3))
            sh = vals[:]
            rng.shuffle(sh)
            q = L["assign"].format(a=v1, b=v2, c=v3, vals=", ".join(map(str, sh)))
            return q, f"{v2}={vals[0]};{v1}={vals[1]};{v3}={vals[2]}", "assign", (0, 0)
        exprs = []
        large = rng.random() < 0.5
        while len(exprs) < 3:
            op = rng.choice("+-")
            n1 = rng.randint(100, 999) if large else rng.randint(10, 50)
            n2 = rng.randint(10, 99) if large else rng.randint(1, 9)
            val = n1 + n2 if op == "+" else n1 - n2
            if val in [e[1] for e in exprs]:
                continue
            exprs.append((f"{n1} {op} {n2}", val))
        sh = exprs[:]
        rng.shuffle(sh)
        q = L["expr"].format(a=v1, b=v2, c=v3, exprs=", ".join(e[0] for e in sh))
        lo, mid, hi = sorted(exprs, key=lambda e: e[1])
        return q, f"{v2}={lo[1]};{v1}={mid[1]};{v3}={hi[1]}", "assign", (0, 0)

    if cat == "multi":
        n = rng.choice([2, 3, 3, 4, 4, 5, 6, 8])
        big = rng.choice([9, 20, 99, 999])
        items, seen = [], set()
        while len(items) < n:
            op = rng.choice(["+", "-", "+", "-", "*", "/"])
            if op in "+-":
                a, b = rng.randint(0, big), rng.randint(0, big)
                res, shown = (a + b if op == "+" else a - b), f"{a} {op} {b}"
            elif op == "*":
                a, b = rng.randint(0, min(big, 99)), rng.randint(0, 9)
                res, shown = a * b, f"{a} {rng.choice(['*', '*', '×', 'x'])} {b}"
            else:
                b, qq = rng.randint(1, 9), rng.randint(0, min(big, 99))
                res, shown = qq, f"{b * qq} {rng.choice(['/', '/', ':', '÷'])} {b}"
            if shown in seen:
                continue
            seen.add(shown)
            items.append((shown, res))
        ask = rng.choice(MULTI_ASK[lang])
        style = rng.choice(["lines", "lines", "comma", "numbered", "lettered"])
        if style == "lines":
            body = "\n".join(x[0] for x in items)
        elif style == "comma":
            body = rng.choice([", ", "; "]).join(x[0] for x in items)
        elif style == "numbered":
            body = "\n".join(f"{i + 1}) {x[0]}" for i, x in enumerate(items))
        else:
            body = "\n".join(f"{LETTERS[lang][i]}) {x[0]}" for i, x in enumerate(items))
        joiner = " " if style == "comma" and ask else "\n"
        q = (ask + joiner + body) if ask else body
        return q, "|".join(str(x[1]) for x in items), "multi", (0, 0)

    raise ValueError(cat)


def difficulty(cat, mag, skew):
    """Уровень 1-4. Скос по величине операндов поднимает на ступень —
    именно он ломает поразрядный разбор: у чисел разное число разрядов,
    и выравнивание приходится держать в голове."""
    if mag == "1e40":
        lvl = 4
    elif mag == "1e20":
        lvl = 3
    elif mag in ("1e9", "1e12"):
        lvl = 3 if cat in ("eq2", "chain", "mul", "div") else 2
    elif mag == "1e8":
        lvl = 2
    else:
        lvl = 1

    if cat in ("sys", "subst2", "sqdiff", "distrib"):
        lvl = max(lvl, 3)
    elif cat in ("chain", "eqmul", "linear", "subst", "frac", "dec", "eq1",
                 "subneg", "cond", "paren", "pow"):
        lvl = max(lvl, 2)
    elif cat in ("cmp", "range", "seq", "rep"):
        lvl = 1
    elif cat == "logic":
        lvl = 2
    elif cat == "multi":
        lvl = 2

    if skew >= 8:
        lvl = min(4, lvl + 1)
    return lvl


def build_tasks(cats, mags, diffs, per, seed, langs, skew_share):
    rng = random.Random(seed)
    tasks = []
    tid = 0
    for cat in cats:
        label, allowed = CATS[cat]
        for mag in allowed:
            if mag not in mags and mag != "-":
                continue
            if mag == "-" and "-" not in mags:
                continue
            for i in range(per):
                lang = langs[i % len(langs)]
                # Фильтр по сложности отсеивает уже сгенерированную задачу,
                # поэтому пробуем несколько раз: иначе «--diff extreme» дал бы
                # не N задач на комбинацию, а сколько повезёт.
                for _ in range(30):
                    skewed = (mag != "-" and MAGS.get(mag, (1, 1))[1] >= 6
                              and rng.random() < skew_share)
                    expr, exp, check, ops = make_task(rng, cat, mag, lang, skewed)
                    skew = abs(digits(ops[0]) - digits(ops[1])) if ops[1] else 0
                    lvl = difficulty(cat, mag, skew)
                    if lvl in diffs:
                        break
                else:
                    continue
                if cat in BARE:
                    prompt = expr
                else:
                    eq = cat in ("eq1", "eqmul", "linear", "distrib",
                                 "sqdiff", "sys")
                    pool = PHRASE_EQ[lang] if eq else PHRASE[lang]
                    prompt = rng.choice(pool).format(e=expr)
                tid += 1
                tasks.append({
                    "id": tid, "cat": cat, "mag": mag, "lang": lang,
                    "level": lvl, "skew": skew, "check": check,
                    "prompt": prompt, "expected": exp,
                    "budget": token_budget(cat, mag, expr),
                })
    rng.shuffle(tasks)
    return tasks


def load_bank(seed, skew_share, regen):
    """Банк задач на диске. Строится один раз по всем типам и разрядностям,
    дальше только читается — иначе «сравнить две версии» превращалось бы в
    сравнение на разных вопросах."""
    path = os.path.join(BASE, TASKS_FILE)
    if os.path.exists(path) and not regen:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("seed") != seed:
            print(f"[!] В банке сид {data.get('seed')}, а запрошен {seed}. "
                  f"Беру банк как есть — иначе версии не сравнить. "
                  f"Нужен другой набор: --regen")
        # Лимит токенов пересчитываем при каждой загрузке: в банке он мог быть
        # записан старой формулой, а задачи от этого не меняются.
        for t in data["tasks"]:
            t["budget"] = token_budget(t["cat"], t["mag"], t["prompt"])
        return data["tasks"]

    if os.path.exists(path):
        os.replace(path, path + ".bak")
        print(f"Старый банк -> {TASKS_FILE}.bak")
    tasks = build_tasks(list(CATS), list(MAGS) + ["-"], {1, 2, 3, 4},
                        BANK_PER_COMBO, seed, ["ru", "en", "fr"], skew_share)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"seed": seed, "skew": skew_share, "per_combo": BANK_PER_COMBO,
                   "tasks": tasks}, f, ensure_ascii=False, indent=1)
    print(f"Банк создан: {len(tasks)} задач -> {TASKS_FILE}")
    return tasks


def select(bank, cats, mags, diffs, langs, per):
    """Подмножество банка под флаги. Порядок внутри банка не трогаем, чтобы
    при одном и том же --n выбирались одни и те же задачи."""
    taken = defaultdict(int)
    out = []
    for t in bank:
        if (t["cat"] not in cats or t["mag"] not in mags
                or t["level"] not in diffs or t["lang"] not in langs):
            continue
        key = (t["cat"], t["mag"])
        if taken[key] >= per:
            continue
        taken[key] += 1
        out.append(t)
    return out


def token_budget(cat, mag, expr):
    """Сколько токенов дать на ответ. Поразрядный разбор 40-значного числа —
    это сорок строк «Цифра i: d» плюс сорок строк разрядов, и урезанная
    генерация считалась бы ошибкой модели, хотя виноват лимит."""
    d = max((len(m) for m in re.findall(r"\d+", expr)), default=2)
    # Лимиты сверены с длиной настоящих ответов в math_01..06 (2026-10-01):
    # степень — p95 1598 ток. (до 2012), повтор — p95 742, подстановка — p95 401.
    # Прежние 360 токенов на степень обрывали верный разбор посередине.
    if cat == "pow":
        m = re.search(r"\(?(-?\d+)\)?\^(\d+)", expr)
        if m:
            res_digits = len(str(abs(int(m.group(1)) ** int(m.group(2)))))
            return min(4000, 400 + 60 * res_digits * int(m.group(2)))
        return 2500
    if cat == "rep":
        return 1500
    if cat in ("subst", "subst2", "paren", "sqdiff", "cond", "cmp", "range", "seq",
               "frac", "dec", "eqmul", "linear", "distrib", "sys"):
        return max(800, min(6000, 300 + 60 * d))
    if cat == "mul":
        return min(8000, 400 + 120 * d * d)
    if cat == "chain":
        return min(6000, 300 + 60 * d * 5)
    if cat == "div":
        return min(6000, 400 + 80 * d)
    if cat == "multi":
        # на каждый пример — блок «Действие k» с разрядами
        return min(6000, 300 + 160 * (expr.count("\n") + expr.count(",") + expr.count(";") + 1))
    if cat == "logic":
        return 700
    return min(6000, 300 + 60 * d)


# ==========================================
# 2. АРХИТЕКТУРА (как в ai4.py) + KV-кэш
# ==========================================

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self._sqrt_dim = math.sqrt(dim)
        self._dim_eps = dim * eps

    def forward(self, x):
        n = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32)
        scale = (self._sqrt_dim * torch.rsqrt(n * n + self._dim_eps)).to(x.dtype)
        return x * scale * self.weight


def precompute_freqs_cis(dim, end, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device)[: dim // 2].float() / dim))
    t = torch.arange(end, device=device)
    freqs = torch.outer(t, freqs).float()
    return torch.cos(freqs), torch.sin(freqs)


def apply_rotary_emb(xq, xk, cos, sin):
    q = xq.float().unflatten(-1, (-1, 2))
    k = xk.float().unflatten(-1, (-1, 2))
    q_r, q_i = q[..., 0], q[..., 1]
    k_r, k_i = k[..., 0], k[..., 1]
    q_out = torch.stack((q_r * cos - q_i * sin, q_r * sin + q_i * cos), dim=-1).flatten(3)
    k_out = torch.stack((k_r * cos - k_i * sin, k_r * sin + k_i * cos), dim=-1).flatten(3)
    return q_out.to(xq.dtype), k_out.to(xk.dtype)


HAS_GQA = "enable_gqa" in (F.scaled_dot_product_attention.__doc__ or "")


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, n_kv_head):
        super().__init__()
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.n_rep = n_head // n_kv_head
        self.head_dim = n_embd // n_head
        self.wq = nn.Linear(n_embd, n_head * self.head_dim, bias=False)
        self.wk = nn.Linear(n_embd, n_kv_head * self.head_dim, bias=False)
        self.wv = nn.Linear(n_embd, n_kv_head * self.head_dim, bias=False)
        self.wo = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x, cos, sin, cache, layer, mask, causal):
        B, T, C = x.shape
        xq = self.wq(x).view(B, T, self.n_head, self.head_dim)
        xk = self.wk(x).view(B, T, self.n_kv_head, self.head_dim)
        xv = self.wv(x).view(B, T, self.n_kv_head, self.head_dim)
        xq, xk = apply_rotary_emb(xq, xk, cos, sin)

        # Кэш заранее выделен на всю длину и заполняется по месту. Раньше на
        # каждый токен делался torch.cat, то есть переписывался весь кэш —
        # квадратичная работа там, где должна быть линейная.
        s = cache.filled
        cache.k[layer][:, :, s:s + T] = xk.transpose(1, 2)
        cache.v[layer][:, :, s:s + T] = xv.transpose(1, 2)
        k = cache.k[layer][:, :, :s + T]
        v = cache.v[layer][:, :, :s + T]

        if T == 1 and self.n_rep > 1:
            # ГЛАВНОЕ МЕСТО ПО СКОРОСТИ. При генерации по токену запрос
            # один, а ключей тысячи. Если позвать SDPA с маской и
            # enable_gqa, он идёт медленным путём и разворачивает K и V
            # повторением до n_head — сотня мегабайт на слой на КАЖДЫЙ
            # токен, двадцать слоёв, тысячи шагов. Отсюда и час вместо
            # минут.
            #
            # Разворачивать не нужно: все n_rep запросов одной группы ходят
            # в одни и те же K и V. Поэтому вместо размножения ключей
            # складываем запросы группы в измерение длины — arithmetика та
            # же, а K и V остаются как есть.
            q = xq.view(B, self.n_kv_head, self.n_rep, self.head_dim)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            out = out.reshape(B, self.n_head, 1, self.head_dim)
        elif HAS_GQA:
            out = F.scaled_dot_product_attention(
                xq.transpose(1, 2), k, v, attn_mask=mask,
                is_causal=causal, enable_gqa=True)
        else:
            out = F.scaled_dot_product_attention(
                xq.transpose(1, 2), k.repeat_interleave(self.n_rep, dim=1),
                v.repeat_interleave(self.n_rep, dim=1),
                attn_mask=mask, is_causal=causal)
        return self.wo(out.transpose(1, 2).contiguous().view(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        if ffn_dim is not None:
            hidden = ffn_dim
        else:
            hidden = int(2 * (4 * n_embd) / 3)
            hidden = 256 * ((hidden + 255) // 256)
        self.w1 = nn.Linear(n_embd, hidden, bias=False)
        self.w3 = nn.Linear(n_embd, hidden, bias=False)
        self.w2 = nn.Linear(hidden, n_embd, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, n_embd, n_head, n_kv_head, layer_idx=0):
        super().__init__()
        self.attention = CausalSelfAttention(n_embd, n_head, n_kv_head)
        if layer_idx in moe_layers:
            from moe_triton import MoEFeedForward
            n_exp, exp_dim, sh_dim, top_k = moe_cfg
            self.feed_forward = MoEFeedForward(
                n_embd=n_embd, n_experts=n_exp, top_k=top_k,
                expert_dim=exp_dim, shared_dim=sh_dim,
            )
        else:
            self.feed_forward = SwiGLU(n_embd)
        self.attention_norm = RMSNorm(n_embd)
        self.ffn_norm = RMSNorm(n_embd)

    def forward(self, x, cos, sin, cache, layer, mask, causal):
        h = x + self.attention(self.attention_norm(x), cos, sin, cache,
                               layer, mask, causal)
        return h + self.feed_forward(self.ffn_norm(h))


class EngramModule(nn.Module):
    def __init__(self, n_embd, table_size=65536, head_dim=64):
        super().__init__()
        self.table_size = table_size
        self.engram_table_2 = nn.Embedding(table_size, head_dim)
        self.engram_table_3 = nn.Embedding(table_size, head_dim)
        mem_dim = head_dim * 2
        self.w_k = nn.Linear(mem_dim, n_embd, bias=False)
        self.w_v = nn.Linear(mem_dim, n_embd, bias=False)
        self.norm_h = RMSNorm(n_embd)
        self.norm_k = RMSNorm(n_embd)
        self.conv = nn.Conv1d(n_embd, n_embd, kernel_size=3, padding=2, groups=n_embd, bias=False)
        self.scale = (n_embd ** -0.5)

    def forward(self, x, idx):
        B, T = idx.shape
        x0 = idx.to(torch.int64)
        x1 = F.pad(x0[:, :-1], (1, 0), value=0)
        x2 = F.pad(x0[:, :-2], (2, 0), value=0)
        h2 = ((x1 * 1315423911) ^ (x0 * 2654435761)) & (self.table_size - 1)
        h3 = ((x2 * 2246822519) ^ (x1 * 1315423911) ^ (x0 * 2654435761)) & (self.table_size - 1)
        mem = torch.cat([self.engram_table_2(h2), self.engram_table_3(h3)], dim=-1)
        k = self.w_k(mem)
        v = self.w_v(mem)
        gate = torch.sigmoid((self.norm_h(x).float() * self.norm_k(k).float()).sum(dim=-1, keepdim=True) * self.scale).to(x.dtype)
        gated = v * gate
        c = self.conv(gated.transpose(1, 2))[:, :, :T].transpose(1, 2)
        return x + gated + F.silu(c)

    def forward_cached(self, x, x0, x1, x2, conv_state, valid_mask=None):
        B, T, C = x.shape
        h2 = ((x1 * 1315423911) ^ (x0 * 2654435761)) & (self.table_size - 1)
        h3 = ((x2 * 2246822519) ^ (x1 * 1315423911) ^ (x0 * 2654435761)) & (self.table_size - 1)
        mem = torch.cat([self.engram_table_2(h2), self.engram_table_3(h3)], dim=-1)
        k = self.w_k(mem)
        v = self.w_v(mem)
        gate = torch.sigmoid((self.norm_h(x).float() * self.norm_k(k).float()).sum(dim=-1, keepdim=True) * self.scale).to(x.dtype)
        gated = v * gate
        if valid_mask is not None:
            gated = gated * valid_mask.unsqueeze(-1).to(gated.dtype)
        g_t = gated.transpose(1, 2)
        if conv_state is None:
            conv_state = torch.zeros((B, C, 2), device=x.device, dtype=x.dtype)
        g_pad = torch.cat([conv_state, g_t], dim=2)
        c = F.conv1d(g_pad, self.conv.weight, groups=C).transpose(1, 2)
        new_state = g_pad[:, :, -2:].detach()
        return x + gated + F.silu(c), new_state


engram_layers = ()
moe_layers = ()
moe_cfg = (32, 256, 256, 2)
loop_repeats = 1


class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.ModuleList(
            [Block(n_embd, n_head, n_kv_head, i) for i in range(n_layer)])
        if loop_repeats > 1:
            self.loop_emb = nn.Parameter(torch.zeros(loop_repeats, 1, 1, n_embd))
            self.loop_gate = nn.Parameter(torch.tensor(0.1))
        if engram_layers:
            self.engrams = nn.ModuleDict({str(i): EngramModule(n_embd) for i in engram_layers})
        else:
            self.engrams = nn.ModuleDict()
        self.ln_f = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding_table.weight
        cos, sin = precompute_freqs_cis(n_embd // n_head, block_size)
        self.register_buffer("freqs_cos", cos, persistent=False)
        self.register_buffer("freqs_sin", sin, persistent=False)

    def forward(self, idx, cache, pos, mask, causal=False):
        """pos — номера позиций для RoPE, свои у каждой строки пакета.

        Пакет дополняется слева, поэтому у коротких запросов настоящий текст
        начинается не с нуля. Если брать позиции просто по индексу, RoPE у
        них окажется сдвинут, и та же задача в пакете считалась бы иначе, чем
        по одной. Отсюда позиции таблицей, а не срезом."""
        B, T = idx.shape
        x = self.token_embedding_table(idx)
        cos = self.freqs_cos[pos].unsqueeze(2)
        sin = self.freqs_sin[pos].unsqueeze(2)
        if hasattr(self, "loop_emb") and loop_repeats > 1:
            x = self.blocks[0](x, cos, sin, cache, 0, mask, causal)
            h_prelude = x
            p_idx = 1
            for k in range(loop_repeats):
                if k > 0:
                    x = x + self.loop_gate * h_prelude
                x = x + self.loop_emb[k]
                for i in range(1, len(self.blocks) - 1):
                    x = self.blocks[i](x, cos, sin, cache, p_idx, mask, causal)
                    p_idx += 1
            x = self.blocks[-1](x, cos, sin, cache, p_idx, mask, causal)
            cache.filled += T
            return self.lm_head(self.ln_f(x[:, -1:, :]))
        use_engram = len(self.engrams) > 0
        valid_mask = None
        if use_engram:
            x0 = idx.to(torch.int64)
            if T > 1 and mask is not None:
                valid_mask = mask[:, 0, -1, :T].bool()
                x0 = x0 * valid_mask.to(torch.int64)
            prev = cache.prev_tokens
            if prev is None:
                prev = torch.zeros((B, 2), device=idx.device, dtype=torch.int64)
            full_toks = torch.cat([prev, x0], dim=1)
            x1 = full_toks[:, 1:1 + T]
            x2 = full_toks[:, 0:T]
            cache.prev_tokens = full_toks[:, -2:].detach()
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, cache, i, mask, causal)
            if use_engram and str(i) in self.engrams:
                x, st = self.engrams[str(i)].forward_cached(x, x0, x1, x2, cache.engram_conv.get(i), valid_mask)
                cache.engram_conv[i] = st
        cache.filled += T
        return self.lm_head(self.ln_f(x[:, -1:, :]))


class KVCache:
    """Выделяется один раз на пакет, на всю возможную длину."""

    def __init__(self, batch, max_len, dev, dt):
        hd = n_embd // n_head
        shape = (batch, n_kv_head, max_len, hd)
        n_slots = (1 + (n_layer - 2) * loop_repeats + 1) if loop_repeats > 1 else n_layer
        self.k = [torch.zeros(shape, device=dev, dtype=dt) for _ in range(n_slots)]
        self.v = [torch.zeros(shape, device=dev, dtype=dt) for _ in range(n_slots)]
        self.filled = 0
        self.prev_tokens = None
        self.engram_conv = {}


def unfuse(sd):
    """Чекпоинт мог сохраняться при FUSE_GEMMS=True. Разбираем обратно —
    иначе ключи не сойдутся."""
    global engram_layers, moe_layers, moe_cfg, loop_repeats, n_layer
    engram_layers = tuple(sorted({int(k.split(".")[1]) for k in sd if k.startswith("engrams.")}))
    moe_layers = tuple(sorted({int(k.split(".")[1]) for k in sd if k.endswith(".feed_forward.router.weight")}))
    if "loop_emb" in sd:
        loop_repeats = int(sd["loop_emb"].shape[0])
        blk_ids = [int(k.split(".")[1]) for k in sd if k.startswith("blocks.") and k.split(".")[1].isdigit()]
        if blk_ids:
            n_layer = max(blk_ids) + 1
    else:
        loop_repeats = 1
    if moe_layers:
        p0 = f"blocks.{moe_layers[0]}.feed_forward."
        n_exp = int(sd[p0 + "router.weight"].shape[0])
        exp_dim = int(sd[p0 + "w2"].shape[1])
        sh_dim = int(sd[p0 + "shared_w2.weight"].shape[1])
        top_k = 2 if n_exp == 32 else 4
        moe_cfg = (n_exp, exp_dim, sh_dim, top_k)
    out = {}
    for k, v in sd.items():
        if "_compiled_attn" in k:
            continue
        if k.endswith("attention.wqkv.weight"):
            qd = n_head * (n_embd // n_head)
            kd = n_kv_head * (n_embd // n_head)
            q, kk, vv = v.split([qd, kd, kd], dim=0)
            p = k[: -len("wqkv.weight")]
            out[p + "wq.weight"], out[p + "wk.weight"], out[p + "wv.weight"] = q, kk, vv
        elif k.endswith("feed_forward.w13.weight"):
            h = v.shape[0] // 2
            w1, w3 = v.split([h, h], dim=0)
            p = k[: -len("w13.weight")]
            out[p + "w1.weight"], out[p + "w3.weight"] = w1, w3
        else:
            out[k] = v
    return out


# ==========================================
# 3. ГЕНЕРАЦИЯ И СВЕРКА
# ==========================================

TAIL = re.compile(r"(?:Ответ|Answer|Réponse|Réponse finale)\s*:\s*(.+)", re.I)
TAIL_ML = re.compile(r"(?:Ответ|Answer|Réponse|Réponse finale)\s*:", re.I)


BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")


def final_answer(text):
    mb = BOXED.findall(text)
    if mb:
        return mb[-1].strip().rstrip(".").strip()
    m = TAIL.findall(text)
    if m:
        return m[-1].strip().rstrip(".").strip()
    lines = [l.strip() for l in text.strip().splitlines() if l.strip() and l.strip() not in ("$$", "```", "---", r"\[", r"\]")]
    return lines[-1] if lines else ""


def norm_int(s):
    m = re.findall(r"-?\d[\d\s]*", s.replace(" ", " "))
    if not m:
        return None
    return re.sub(r"\s+", "", m[-1])


def pretty(task, exp):
    """Эталон человеческим языком. Внутри он хранится с разделителем «|» —
    это удобно коду и сбивает с толку в выводе: «126|0» читалось как будто
    от модели ждут двух чисел, хотя при нулевом остатке она пишет просто
    «126», и это засчитывается."""
    kind = task["check"]
    if kind == "divmod":
        q, r = exp.split("|")
        return q if r == "0" else f"{q} ост. {r}"
    if kind == "pair":
        x, y = exp.split("|")
        return f"x={x} y={y}"
    if kind == "repeat":
        word, k = exp.rsplit("|", 1)
        return f"«{word}» ×{k}"
    if kind == "multi":
        return ", ".join(exp.split("|"))
    if kind == "assign":
        return ", ".join(exp.split(";"))
    return exp


def grade(task, out):
    exp = task["expected"]
    kind = task["check"]

    if kind == "repeat":
        # Здесь ответ — это весь вывод целиком, без строки «Ответ:».
        word, k = exp.rsplit("|", 1)
        got = len(re.findall(re.escape(word), out, re.I))
        return got == int(k), f"{got} повторов из {k}"

    ans = final_answer(out)
    if kind == "int":
        got = norm_int(ans)
        return got is not None and got.lstrip("+") == exp.lstrip("+"), ans
    if kind == "pair":
        # Система: в ответе должны быть оба корня. Порядок не навязываем —
        # в датасете он плавает.
        x, y = exp.split("|")
        got = set(re.findall(r"-?\d+", ans))
        return {x, y} <= got, ans
    if kind == "divmod":
        q, r = exp.split("|")
        nums = re.findall(r"-?\d+", ans)
        if r == "0":
            return (len(nums) >= 1 and nums[0] == q
                    and (len(nums) < 2 or nums[1] == "0")), ans
        return len(nums) >= 2 and nums[0] == q and nums[1] == r, ans
    if kind == "frac":
        nums = re.findall(r"-?\d+", ans)
        e = re.findall(r"\d+", exp)
        if len(nums) >= 2 and len(e) == 2:
            try:
                return Fraction(int(nums[0]), int(nums[1])) == Fraction(int(e[0]), int(e[1])), ans
            except ZeroDivisionError:
                return False, ans
        return False, ans
    if kind == "dec":
        m = re.findall(r"-?\d+(?:[.,]\d+)?", ans)
        if not m:
            return False, ans
        try:
            return abs(float(m[-1].replace(",", ".")) - float(exp)) < 1e-6, ans
        except ValueError:
            return False, ans
    if kind == "seq":
        got = re.findall(r"-?\d+", ans)
        return got == exp.split(), ans
    if kind in ("multi", "assign"):
        # Ответ бывает в несколько строк после «Ответ:», поэтому берём весь хвост.
        m = list(TAIL_ML.finditer(out))
        tail = out[m[-1].end():] if m else out.strip().splitlines()[-1] if out.strip() else ""
        tail = tail.strip()
        if kind == "multi":
            want = exp.split("|")
            got = []
            for chunk in re.split(r"[;\n]|,(?=\s)", tail):
                chunk = re.sub(r"^\s*(?:\d+|[a-zа-я])\)\s*", "", chunk.strip(), flags=re.I)
                nums = re.findall(r"-?\d+", chunk)
                if nums:
                    got.append(nums[-1])
            return got == want, tail.replace("\n", " ")[:120]
        # assign: «b = 12, a = 40, c = 77» или «b = 23 - 4, …» — сверяем значения
        want = dict(x.split("=") for x in exp.split(";"))
        got = {}
        for v, rhs in re.findall(r"([^\W\d_])\s*=\s*([-\d\s+]+?)(?=,|;|\n|\(|$)", tail):
            rhs = rhs.strip()
            if re.fullmatch(r"-?\d+(?:\s*[-+]\s*\d+)*", rhs):
                got[v.lower()] = str(eval(rhs.replace(" ", "")))
        ok = all(got.get(v.lower()) == val for v, val in want.items())
        return ok, tail.replace("\n", " ")[:120]
    return ans.strip().lower() == exp.strip().lower(), ans


MULTI_EXPR = re.compile(r"(?<![\d.])(\d+)\s*([-+*×x/:÷])\s*(\d+)(?![\d.])")
GIVES = re.compile(r"[=:]\s*\**\s*(-?\d+)(?![\d.])")


def grade_soft(task, out):
    """Мягкая оценка: засчитать верно решённое, даже если финальный ответ
    оформлен не так, как ждёт строгая проверка. Пока отличается только у
    «нескольких примеров»: каждый пример должен быть решён ВЕРНО где-то в
    решении — после упоминания самого примера («37 × 7») до упоминания
    следующего должно встретиться «= 259» или «: 259». Формат решения любой
    («Действие 1», «Step 1», «37 × 7 = 259», список), поэтому годится для
    любой модели. Переписанный с ошибкой пример («12 + 15» вместо «7 + 15»)
    не найдётся — и не засчитается."""
    ok, ans = grade(task, out)
    if ok or task["check"] != "multi":
        return ok, ans
    items = MULTI_EXPR.findall(task["prompt"])
    want = task["expected"].split("|")
    if len(items) != len(want):
        return False, ans
    pos, starts = 0, []
    for a, op, b in items:
        m = re.compile(rf"(?<![\d.]){a}\s*[-+*×x/:÷]\s*{b}(?![\d.])").search(out, pos)
        if not m:
            return False, ans
        starts.append(m.start())
        pos = m.end()
    starts.append(len(out))
    for k, w in enumerate(want):
        seg = out[starts[k]:starts[k + 1]]
        if w not in GIVES.findall(seg):
            return False, ans
    return True, ans


def looping(toks, span=128, max_period=32):
    """Зациклилась ли строка. Ищем в хвосте повтор короткого куска подряд.

    ВАЖНО ПРО ДЛИНУ. Требуется, чтобы повтор покрывал не меньше span
    токенов, а не «четыре периода». В первой версии стояло ровно четыре
    периода, и при периоде 1 это означало четыре одинаковых токена подряд.
    Токен нуля — это четыре нуля в любом круглом числе, поэтому детектор
    рубил КАЖДЫЙ правильный ответ с большими числами: на проверке по
    настоящим сэмплам он срабатывал ложно в 89 случаях из ста, и бенчмарк
    показал ноль на всех разрядностях от миллиарда и выше.

    ПОЧЕМУ ИМЕННО 128. Строка Total сорокаразрядного сложения сама по себе
    периодична: соседние слагаемые вида «+ 90000000000000000000000000000»
    повторяются один в один. При пороге 64 такое встречается в 2.6%
    правильных ответов. Прогнал по 800 настоящим ответам из датасета:

        порог  ложных на верных
          64      2.6%
         128      0.0%
         192      0.0%

    Поздний обрыв стоит лишней сотни токенов из шести тысяч, ранний портит
    верный ответ. Поэтому 128, а не «покороче, чтобы быстрее»."""
    if len(toks) < span:
        return False
    tail = toks[-(span + 2 * max_period):]
    n = len(tail)
    # Совпадение требуется точное: допуск «ну почти» давал пять процентов
    # ложных срабатываний на верных ответах, а это дороже, чем пропустить
    # часть зацикливаний.
    #
    # Сбитое выравнивание (последним токеном оказался лишний пробел, и
    # привязка к самому концу промахивается мимо цикла) лечится перебором
    # нескольких точек отсчёта, а не ослаблением сравнения.
    for off in range(0, min(max_period, n - span)):
        end = n - off
        for p in range(1, max_period + 1):
            reps = -(-span // p)
            need = p * reps
            if need > end:
                continue
            chunk = tail[end - p:end]
            if all(tail[end - (i + 1) * p:end - i * p] == chunk
                   for i in range(1, reps)):
                return True
    return False


def lm_find(url):
    """Адрес и имя модели LM Studio (та же логика, что у судьи в bench_translate)."""
    import bench_translate as BT
    base, model = BT.find_judge(url)
    if not base:
        sys.exit("LM Studio не найден. Укажи: --lmstudio-url http://IP:1234")
    return base, model


def lm_answer(base, model, t, think, plain, cap=None, suffix="", mult=1.0, max_cap=3000):
    """Одна задача через LM Studio, температура 0. Для наших моделей [THINK] = точка в начале сообщения
    (шаблон из gguf), NOTHINK — без точки; для чужих (--plain) — просто текст задачи.
    HTTP 400 (чаще всего «prompt + max_tokens не влезает в контекст, загруженный в LM Studio») не роняет прогон:
    повторяем с вдвое меньшим max_tokens, в конце — пустой ответ (считается оборванным)."""
    import json as _j
    import urllib.error as _e
    import urllib.request as _u
    pre = "." if (think and not plain) else ""
    mt = int(min(t["budget"] * mult, max_cap * mult, cap or 10 ** 9))      # cap — сколько токенов осталось в контексте после запроса
    last = ""
    for attempt in range(6):
        body = {"model": model, "messages": [{"role": "user", "content": pre + t["prompt"] + suffix}],
                "temperature": 0.0, "max_tokens": mt,
                "stop": ["<|im_end|>", "<|endoftext|>"]}
        req = _u.Request(base + "/v1/chat/completions", data=_j.dumps(body).encode("utf-8"),
                         headers={"Content-Type": "application/json"})
        try:
            with _u.urlopen(req, timeout=900) as r:
                d = _j.loads(r.read().decode("utf-8"))
            ch = d["choices"][0]
            out = (ch["message"].get("content") or "").strip()
            return out, d.get("usage", {}).get("completion_tokens", len(out) // 3), ch.get("finish_reason") == "length"
        except _e.HTTPError as ex:
            last = ex.read().decode("utf-8", "replace")[:300]
            print(f"    [LM Studio HTTP {ex.code}] задача {t.get('id')}, max_tokens {mt}: {last}", flush=True)
            if ex.code == 400:
                mt = max(64, mt // 2)
            elif attempt >= 3:
                raise
            else:
                time.sleep(5)
        except Exception as ex:          # обрыв соединения, таймаут, LM Studio перезагружает модель и т.п.
            print(f"    [сбой запроса, задача {t.get('id')}] {type(ex).__name__}: {ex}", flush=True)
            if attempt >= 3:
                raise
            time.sleep(5)
    print(f"    [LM Studio 400] задача {t.get('id')} пропущена: {last}", flush=True)
    return "", 0, True


@torch.no_grad()
def generate_batch(model, tok, tasks, stop_ids, think, temp, live=False,
                   deadline=0, nomark=False, return_ids=False):
    """Считает сразу несколько задач. Веса читаются из памяти по разу на шаг
    независимо от размера пакета, а именно это и есть узкое место при
    генерации по одному токену — отсюда почти линейное ускорение."""
    mark = "THINK" if think else "NOTHINK"
    pre = "" if nomark else f"[{mark}] "      # nomark: как в данных переводов (там маркера нет)
    # raw: готовый текст до ответа ассистента (GRPO: ответ после результата инструмента); {MARK} → [THINK]/[NOTHINK]
    seqs = [tok.encode(t["raw"].replace("{MARK}", pre)).ids if t.get("raw") else
            tok.encode(t.get("prefix", "") + f"<|im_start|>user\n{pre}{t['prompt']}<|im_end|>\n"
                       f"<|im_start|>assistant\n").ids for t in tasks]      # prefix: история диалога (GRPO)
    B = len(seqs)
    plen = max(len(s) for s in seqs)
    budget = max(t["budget"] for t in tasks)
    budget = max(1, min(budget, block_size - plen - 8))
    total = plen + budget

    pad = next(iter(stop_ids))
    idx = torch.full((B, plen), pad, dtype=torch.long, device=device)
    # Дополняем СЛЕВА: так последний столбец у всех строк — настоящий
    # последний токен запроса, и продолжать можно всем разом.
    posn = torch.zeros((B, plen), dtype=torch.long, device=device)
    valid = torch.zeros((B, total), dtype=torch.bool, device=device)
    for b, s in enumerate(seqs):
        off = plen - len(s)
        idx[b, off:] = torch.tensor(s, device=device)
        posn[b, off:] = torch.arange(len(s), device=device)
        valid[b, off:plen] = True
    valid[:, plen:] = True

    cache = KVCache(B, total, device, dtype)

    # Если все запросы пакета одной длины, дополнения нет вовсе: маска не
    # нужна ни на разборе запроса, ни при генерации, и SDPA берёт быстрое
    # ядро. Ради этого пакеты и набираются из задач с похожей длиной.
    no_pad = all(len(s) == plen for s in seqs)
    if no_pad:
        logits = model(idx, cache, posn, None, causal=True)[:, -1, :].float()
    else:
        tri = torch.tril(torch.ones(plen, plen, dtype=torch.bool, device=device))
        mask = tri.view(1, 1, plen, plen) & valid[:, :plen].reshape(B, 1, 1, plen)
        # У дополняющего токена все разрешённые ключи — тоже дополняющие, то
        # есть строка маски пустая. Softmax по строке из одних -inf даёт NaN,
        # этот NaN ложится в кэш как K и V, и дальше отравляет всё, даже
        # будучи замаскированным: вес ноль, помноженный на NaN, остаётся NaN.
        # Поэтому разрешаем каждому токену смотреть хотя бы на самого себя.
        # Настоящие токены от этого не меняются — у них диагональ и так
        # открыта.
        mask = mask | torch.eye(plen, dtype=torch.bool,
                                device=device).view(1, 1, plen, plen)
        logits = model(idx, cache, posn, mask)[:, -1, :].float()

    lens = torch.tensor([len(s) for s in seqs], device=device)
    done = torch.zeros(B, dtype=torch.bool, device=device)
    out = [[] for _ in range(B)]
    stop = torch.tensor(sorted(stop_ids), device=device)
    looped = [False] * B
    cut = [False] * B
    t_start = time.time()
    if live:
        print(f"    пакет из {B}: лимит {budget} токенов, "
              f"запрос {plen}, {tasks[0]['cat']}/{tasks[0]['mag']}...",
              flush=True)

    for step in range(budget):
        if temp <= 0:
            nxt = torch.argmax(logits, dim=-1)
        else:
            nxt = torch.multinomial(F.softmax(logits / temp, dim=-1), 1)[:, 0]
        done |= (nxt.unsqueeze(1) == stop).any(1)
        if bool(done.all()):
            break
        alive = (~done).nonzero().flatten().tolist()
        toks = nxt.tolist()
        for b in alive:
            out[b].append(toks[b])

        # Проверка на зацикливание — раз в 16 шагов и только для живых,
        # чтобы не тратить время на разбор хвостов каждый токен.
        if step % 16 == 15:
            for b in alive:
                # В задачах «повтори слово N раз» повтор — это и есть верный
                # ответ. Там детектор молчит, иначе он отбраковывал бы
                # правильную работу.
                if tasks[b].get("cat") != "rep" and looping(out[b]):   # .get: генератор общий с bench_letters/translate
                    done[b] = True
                    looped[b] = True
            if live:
                left = int((~done).sum())
                sys.stdout.write(
                    f"\r      пакет: шаг {step + 1}/{budget}, "
                    f"досчитывают {left} из {B}, "
                    f"{sum(len(o) for o in out) / max(0.01, time.time() - t_start):.0f} ток/с   ")
                sys.stdout.flush()
            if bool(done.all()):
                break
            # Предел по времени на пакет. Без него один тяжёлый пакет в
            # хвосте держит весь прогон, и отличить его от настоящего зависа
            # нельзя — что и случилось.
            if deadline and time.time() - t_start > deadline:
                for b in (~done).nonzero().flatten().tolist():
                    cut[b] = True
                if live:
                    print(f"\n    предел {deadline} с исчерпан, "
                          f"оборвано строк: {sum(cut)}", flush=True)
                break

        if step == budget - 1:
            break
        cur = lens + step
        dmask = None if no_pad else valid[:, :cache.filled + 1].reshape(B, 1, 1, -1)
        logits = model(nxt.view(B, 1), cache, cur.view(B, 1),
                       dmask)[:, -1, :].float()

    if live:
        sys.stdout.write("\r" + " " * 78 + "\r")
        sys.stdout.flush()

    texts = []
    for b in range(B):
        raw = tok.decode(out[b], skip_special_tokens=False)
        for t in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
            raw = raw.replace(t, "")
        texts.append((raw.strip(), len(out[b]), looped[b] or cut[b]) + ((list(out[b]),) if return_ids else ()))
    return texts


# ==========================================
# 4. ТАБЛИЦЫ
# ==========================================

def table(title, rows, order=None):
    print(f"\n--- {title} ---")
    keys = order if order else sorted(rows)
    width = max((len(str(k)) for k in keys if k in rows), default=10)
    for k in keys:
        if k not in rows:
            continue
        ok, tot = rows[k]
        pct = 100.0 * ok / tot if tot else 0.0
        bar = "#" * int(pct / 5)
        print(f"  {str(k):<{width}}  {pct:>5.1f}%  {ok:>4}/{tot:<4} {bar}")


def regrade(paths):
    """Пересчитать отчёты по сохранённым ответам: правила проверки меняются,
    а гонять модель заново не нужно. Пишет ok/ok_soft обратно в файл."""
    for p in paths:
        path = os.path.join(BASE, p) if not os.path.isabs(p) else p
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        res = data["results"]
        for r in res:
            r["ok"], r["got"] = grade(r, r["raw"])
            r["ok_soft"] = grade_soft(r, r["raw"])[0]
        s_ok = sum(r["ok"] for r in res)
        s_soft = sum(r["ok_soft"] for r in res)
        data["overall"] = s_ok / len(res)
        data["overall_soft"] = s_soft / len(res)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        print(f"{p}: строго {100.0 * s_ok / len(res):.1f}% ({s_ok}/{len(res)}), "
              f"мягко {100.0 * s_soft / len(res):.1f}% ({s_soft})")


def compare(paths):
    """Сравнение двух прогонов ПО ЗАДАЧАМ, а не по итоговым процентам.

    Зачем. При 159 вопросах и точности около 40% случайный разброс итога —
    почти четыре процентных пункта. Два прогона, отличающиеся на процент,
    неразличимы, и смотреть на них бессмысленно. Но вопросы-то одни и те же,
    а значит считать надо не «сколько у каждого», а «на скольких задачах они
    разошлись и в какую сторону». Это на порядок чувствительнее."""
    if len(paths) != 2:
        sys.exit("Нужно ровно два файла отчёта")
    data = []
    for p in paths:
        with open(os.path.join(BASE, p) if not os.path.isabs(p) else p,
                  encoding="utf-8") as f:
            data.append(json.load(f))
    a, b = ({r["id"]: r for r in d["results"]} for d in data)
    common = sorted(set(a) & set(b))
    if not common:
        sys.exit("Общих задач нет — отчёты сделаны на разных банках вопросов")

    gain = [i for i in common if b[i]["ok"] and not a[i]["ok"]]
    loss = [i for i in common if a[i]["ok"] and not b[i]["ok"]]
    print(f"{data[0]['model']}  ->  {data[1]['model']}")
    print(f"общих задач {len(common)}")
    print(f"  было верно {sum(a[i]['ok'] for i in common):>4}"
          f"   стало {sum(b[i]['ok'] for i in common):>4}")
    print(f"  починилось {len(gain):>4}   сломалось {len(loss):>4}")
    if all("ok_soft" in a[i] and "ok_soft" in b[i] for i in common):
        print(f"  мягко: было {sum(a[i]['ok_soft'] for i in common):>4}"
              f"   стало {sum(b[i]['ok_soft'] for i in common):>4}")

    n = len(gain) + len(loss)
    if n == 0:
        print("\nНи одна задача не поменяла исход — версии неотличимы.")
        return
    # Критерий знаков: если разницы нет, починки и поломки равновероятны.
    # |разность| должна заметно превысить корень из числа расхождений.
    d = len(gain) - len(loss)
    sigma = math.sqrt(n)
    print(f"\n  разность {d:+d} при {n} расхождениях, шум порядка ±{sigma:.1f}")
    if abs(d) < 2 * sigma:
        print("  -> в пределах шума, разницы не видно")
    else:
        print(f"  -> {'улучшение' if d > 0 else 'ухудшение'} значимое")

    by = defaultdict(lambda: [0, 0])
    for i in gain:
        by[b[i]["cat"]][0] += 1
    for i in loss:
        by[b[i]["cat"]][1] += 1
    print("\n  по типам (починилось / сломалось):")
    for k, (g, l) in sorted(by.items(), key=lambda x: -(x[1][0] - x[1][1])):
        print(f"    {k:<10} +{g}  -{l}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BRAIN_FILE)
    ap.add_argument("--arch", choices=["pro", "pro225", "flash", "lite", "nano", "pico"], default="pro")
    ap.add_argument("--tokenizer", default=TOKENIZER_FILE)
    ap.add_argument("--cat", default="all", help="add,mul,eq1 или all")
    ap.add_argument("--mag", default="all", help="1e4,1e20 или all")
    ap.add_argument("--diff", default="all", help="easy,medium,hard,extreme")
    ap.add_argument("--lang", default="ru,en,fr")
    ap.add_argument("--n", type=int, default=40, help="задач на комбинацию (40 — весь банк; 12 — быстрая проверка)")
    ap.add_argument("--seed", type=int, default=20260917)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=8,
                    help="сколько задач считать разом; больше — быстрее, "
                         "но больше памяти под KV-кэш")
    ap.add_argument("--think", action="store_true", help="спрашивать с [THINK]")
    ap.add_argument("--lmstudio", action="store_true", help="отвечает модель, загруженная в LM Studio (по одной задаче)")
    ap.add_argument("--lmstudio-url", default="")
    ap.add_argument("--ctx", type=int, default=4096, help="--lmstudio: контекст, загруженный в LM Studio (делится между одновременными запросами)")
    ap.add_argument("--fresh", action="store_true", help="не продолжать с <out>.partial, начать заново")
    ap.add_argument("--workers", type=int, default=4, help="--lmstudio: сколько запросов одновременно (в LM Studio — Max Concurrent Predictions не меньше)")
    ap.add_argument("--suffix", default="", help="--lmstudio: дописать к задаче (Qwen3: \" /no_think\" или \" /think\")")
    ap.add_argument("--max-mult", type=float, default=1.0, help="--lmstudio: множитель лимита токенов (модели с длинными мыслями)")
    ap.add_argument("--max-cap", type=int, default=3000,
                    help="--lmstudio: потолок max_tokens на задачу (3000 — для LM Studio; 4096 — как block_size у flash)")
    ap.add_argument("--plain", action="store_true", help="--lmstudio: чужая модель (Gemma и т.п.) — без маркеров [THINK]/«.»")
    ap.add_argument("--skew", type=float, default=0.25,
                    help="доля пар с сильно разной величиной операндов")
    ap.add_argument("--regen", action="store_true",
                    help="пересоздать банк вопросов (старый в .bak)")
    ap.add_argument("--show", action="store_true", help="печатать ответы целиком")
    ap.add_argument("--out", default="bench_math_report.json")
    ap.add_argument("--deadline", type=int, default=120,
                    help="предел в секундах на один пакет; 0 — без предела")
    ap.add_argument("--selfcheck", type=int, default=0,
                    help="сверить пакетный счёт с поштучным на N задачах")
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"),
                    help="сравнить два отчёта по задачам")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--regrade", nargs="+", metavar="R.json",
                    help="перепроверить сохранённые ответы текущими правилами (строго + мягко), без генерации")
    a = ap.parse_args()

    if a.regrade:
        regrade(a.regrade)
        return
    if a.compare:
        compare(a.compare)
        return
    if a.list:
        print("Типы задач:")
        for k, (lbl, mags) in CATS.items():
            print(f"  {k:<8} {lbl:<22} {' '.join(mags)}")
        print("\nРазрядности:")
        for k in list(MAGS) + ["-"]:
            print(f"  {k:<8} {MAG_LABEL[k]}")
        print("\nСложность:  easy  medium  hard  extreme")
        return

    cats = list(CATS) if a.cat == "all" else [c.strip() for c in a.cat.split(",")]
    bad = [c for c in cats if c not in CATS]
    if bad:
        sys.exit(f"Нет таких типов: {', '.join(bad)}. Смотри --list")
    mags = (list(MAGS) + ["-"]) if a.mag == "all" else [m.strip() for m in a.mag.split(",")]
    if a.diff == "all":
        diffs = {1, 2, 3, 4}
    else:
        diffs = {LEVEL_KEY[d.strip()] for d in a.diff.split(",")}
    langs = [l.strip() for l in a.lang.split(",")]

    bank = load_bank(a.seed, a.skew, a.regen)
    tasks = select(bank, set(cats), set(mags), diffs, set(langs), a.n)
    if not tasks:
        sys.exit("Под эти фильтры в банке не нашлось ни одной задачи.")

    global n_layer, n_embd, n_head, n_kv_head, ffn_dim, precompute_freqs_cis
    if a.arch == "flash":
        n_layer, n_embd, n_head, n_kv_head, ffn_dim = 21, 640, 10, 5, None
        _r = precompute_freqs_cis
        precompute_freqs_cis = lambda d, e, theta=50000: _r(d, e, 50000)
        if a.tokenizer == TOKENIZER_FILE:
            a.tokenizer = "tokenizer_flash.json"
    elif a.arch == "lite":
        n_layer, n_embd, n_head, n_kv_head, ffn_dim = 16, 512, 8, 4, None
        _r = precompute_freqs_cis
        precompute_freqs_cis = lambda d, e, theta=50000: _r(d, e, 50000)
    elif a.arch == "pro225":
        n_layer, n_embd, n_head, n_kv_head, ffn_dim = 20, 1024, 16, 4, None
        _r = precompute_freqs_cis
        precompute_freqs_cis = lambda d, e, theta=50000: _r(d, e, 50000)
        if a.tokenizer == TOKENIZER_FILE:
            a.tokenizer = "tokenizer_pro225_32k.json"
    elif a.arch == "nano":
        n_layer, n_embd, n_head, n_kv_head, ffn_dim = 14, 384, 6, 2, 768
        _r = precompute_freqs_cis
        precompute_freqs_cis = lambda d, e, theta=50000: _r(d, e, 50000)
        if a.tokenizer == TOKENIZER_FILE:
            a.tokenizer = "tokenizer_nano.json"
    elif a.arch == "pico":
        n_layer, n_embd, n_head, n_kv_head, ffn_dim = 9, 192, 6, 2, 512
        _r = precompute_freqs_cis
        precompute_freqs_cis = lambda d, e, theta=50000: _r(d, e, 50000)
        if a.tokenizer == TOKENIZER_FILE:
            a.tokenizer = "tokenizer_nano.json"

    tok_path = os.path.join(BASE, a.tokenizer)
    if not os.path.exists(tok_path):
        sys.exit(f"Нет токенизатора: {tok_path}")
    tok = Tokenizer.from_file(tok_path)
    vocab_size = ((tok.get_vocab_size(with_added_tokens=True) + 127) // 128) * 128

    model = None
    if a.lmstudio:
        lm_base, lm_model = lm_find(a.lmstudio_url)
        print(f"Модель из LM Studio: {lm_model}")
        path = lm_model
    else:
        path = os.path.join(BASE, a.model) if not os.path.isabs(a.model) else a.model
        if not os.path.exists(path):
            sys.exit(f"Нет весов: {path}")
        print(f"Модель {os.path.basename(path)}, словарь {vocab_size}, {device}")
        try:
            cp = torch.load(path, map_location=device, weights_only=False)
        except TypeError:            # torch старее 2.0
            cp = torch.load(path, map_location=device)
        sd = unfuse(cp.get("model_state_dict", cp))
        model = GPTLanguageModel(vocab_size).to(device).to(dtype)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            print(f"[WARN] не совпало ключей: нет {len(missing)}, лишних {len(unexpected)}")
            if missing:
                print("       например:", missing[0])
        print(f"Шагов обучения: {cp.get('global_step', '?')}")
        model.eval()

    # Только те стоп-строки, что кодируются РОВНО одним токеном. Иначе в
    # стоп-множество попали бы куски вроде «<|» — и генерация обрывалась бы
    # на первой же угловой скобке.
    stop_ids = set()
    for s in ("<|im_end|>", "<|endoftext|>"):
        ids = tok.encode(s).ids
        if len(ids) == 1:
            stop_ids.add(ids[0])
        else:
            print(f"[WARN] {s} — не один токен ({len(ids)}), в стоп-список не беру")
    if not stop_ids:
        sys.exit("Ни один стоп-токен не распознан, генерация не остановится.")

    by_cat = defaultdict(lambda: [0, 0])
    by_mag = defaultdict(lambda: [0, 0])
    by_lvl = defaultdict(lambda: [0, 0])
    by_lang = defaultdict(lambda: [0, 0])
    by_skew = defaultdict(lambda: [0, 0])
    results = []
    t0 = time.time()
    total_tok = 0
    loops = 0

    if a.selfcheck:
        # Пакет обязан давать ровно то же, что и поштучный счёт. Если
        # дополнение слева или позиции RoPE сделаны неверно, разойдётся
        # именно здесь, а не тихо в итоговых процентах.
        probe = tasks[:a.selfcheck]
        one = [generate_batch(model, tok, [t], stop_ids, a.think, 0.0)[0][0]
               for t in probe]
        many = [r[0] for r in generate_batch(model, tok, probe, stop_ids,
                                             a.think, 0.0)]
        bad = 0
        for t, x, y in zip(probe, one, many):
            same = x == y
            bad += not same
            print(f"  {'✅' if same else '❌'} {t['cat']}/{t['mag']}  "
                  f"{t['prompt'][:50]}")
            if not same:
                print(f"     по одному: {x[:160]!r}")
                print(f"     пакетом:   {y[:160]!r}")
        print(f"\nРасхождений: {bad} из {len(probe)}")
        if bad:
            sys.exit("Пакетный режим считает не то же самое. Гоняй --batch 1.")
        return

    print(f"Задач: {len(tasks)}  режим: {'THINK' if a.think else 'NOTHINK'}"
          f"  пакет: {a.batch}\n")
    # Внутри пакета длина генерации общая — она равна самой большой в пакете.
    # Поэтому рядом должны стоять задачи с похожим бюджетом, иначе короткие
    # ждали бы длинную.
    # Второй ключ — длина запроса в токенах. Пакет из запросов одной длины
    # обходится без дополнения, а значит и без маски, а значит идёт по
    # быстрому ядру. Ради этого стоит ставить рядом похожие задачи.
    plens = {t["id"]: len(tok.encode(t["prompt"]).ids) for t in tasks}
    order = sorted(range(len(tasks)),
                   key=lambda i: (tasks[i]["budget"], plens[tasks[i]["id"]]))
    seen = 0
    part_path = (a.out if os.path.isabs(a.out) else os.path.join(BASE, a.out)) + ".partial"
    if os.path.exists(part_path) and not a.fresh:
        try:
            saved = json.load(open(part_path, encoding="utf-8"))
        except Exception:
            saved = None
        if saved and saved.get("think") == a.think and saved.get("model") == path and saved.get("results"):
            have = {t["id"] for t in tasks}
            for r in saved["results"]:
                if r["id"] not in have:
                    continue
                results.append(r)
                total_tok += r["tokens"]
                loops += int(r["looped"])
                for d, key in ((by_cat, r["cat"]), (by_mag, r["mag"]), (by_lvl, r["level"]), (by_lang, r["lang"]),
                               (by_skew, "скос>=8" if r["skew"] >= 8 else "ровные")):
                    d[key][1] += 1
                    d[key][0] += int(r["ok"])
            done_ids = {r["id"] for r in results}
            order = [i for i in order if tasks[i]["id"] not in done_ids]
            seen = len(results)
            print(f"Продолжаю с сохранения: уже {seen} из {len(tasks)}, осталось {len(order)}\n", flush=True)
    last_saved = len(results)

    def save_partial():
        tmp = part_path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"model": path, "think": a.think, "results": results}, f, ensure_ascii=False)
        os.replace(tmp, part_path)

    if a.lmstudio:
        a.batch = max(a.batch, a.workers)
    for s in range(0, len(order), a.batch):
        group = [tasks[i] for i in order[s:s + a.batch]]
        try:
          if a.lmstudio:
            # контекст LM Studio делится между одновременными запросами: потоков не больше, чем влезет задач
            need = max(min(t["budget"] * a.max_mult, a.max_cap * a.max_mult, max(64, a.ctx - plens[t["id"]] - 24)) + plens[t["id"]] + 24 for t in group)
            eff = max(1, min(a.workers, len(group), a.ctx // need))
            if eff > 1:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=eff) as ex:
                    outs = list(ex.map(lambda t: lm_answer(lm_base, lm_model, t, a.think, a.plain, max(64, a.ctx - plens[t["id"]] - 24), a.suffix, a.max_mult, a.max_cap), group))
            else:
                outs = [lm_answer(lm_base, lm_model, t, a.think, a.plain, max(64, a.ctx - plens[t["id"]] - 24), a.suffix, a.max_mult, a.max_cap) for t in group]
          else:
            outs = generate_batch(model, tok, group, stop_ids, a.think, a.temp,
                                  live=True, deadline=a.deadline)
        except BaseException:
            save_partial()
            print(f"\nСбой. Сохранено {len(results)} из {len(tasks)} → {part_path}. Запусти ту же команду — продолжит.", flush=True)
            raise
        for t, (out, ntok, loop) in zip(group, outs):
            seen += 1
            total_tok += ntok
            if loop:
                loops += 1
            ok, got = grade(t, out)
            for d, key in ((by_cat, t["cat"]), (by_mag, t["mag"]),
                           (by_lvl, t["level"]), (by_lang, t["lang"]),
                           (by_skew, "скос>=8" if t["skew"] >= 8 else "ровные")):
                d[key][1] += 1
                d[key][0] += int(ok)
            results.append({**t, "got": got, "ok": ok, "ok_soft": grade_soft(t, out)[0],
                            "raw": out, "tokens": ntok, "looped": loop})

            speed = total_tok / max(0.01, time.time() - t0)
            print(f"[{seen}/{len(tasks)}] {'✅' if results[-1]['ok_soft'] else '❌'} "
                  f"{t['cat']}/{t['mag']}/{LEVELS[t['level']]}"
                  f"  {t['prompt'][:56]}"
                  f"  ждали {pretty(t, t['expected'])[:26]}"
                  f"  получили {'ОБОРВАН (цикл/время)' if loop else str(got)[:26]}"
                  f"  | {speed:.0f} ток/с", flush=True)
            if a.show:
                print("    " + out.replace("\n", "\n    ")[:2000])
        if len(results) - last_saved >= 100:
            save_partial()
            last_saved = len(results)

    ok_all = sum(1 for r in results if r["ok"])
    print("\n" + "=" * 64)
    ok_soft = sum(1 for r in results if r["ok_soft"])
    print(f"ИТОГО {100.0 * ok_all / len(results):.1f}%  ({ok_all}/{len(results)})"
          f"   мягко {100.0 * ok_soft / len(results):.1f}% ({ok_soft})"
          f"   за {time.time() - t0:.0f} с, {total_tok:,} токенов")
    if loops:
        print(f"Оборвано (зацикливание или предел времени): {loops} "
              f"({100.0 * loops / len(results):.1f}%)")

    table("ПО ТИПАМ ЗАДАЧ",
          {f"{k} ({CATS[k][0]})": v for k, v in by_cat.items()})
    table("ПО РАЗРЯДНОСТИ",
          {f"{k} ({MAG_LABEL[k]})": v for k, v in by_mag.items()},
          order=[f"{k} ({MAG_LABEL[k]})" for k in list(MAGS) + ["-"]])
    table("ПО ЯЗЫКУ", dict(by_lang))
    table("ПО СКОСУ ВЕЛИЧИН", dict(by_skew), order=["ровные", "скос>=8"])
    table("ПО СЛОЖНОСТИ", {LEVELS[k]: v for k, v in by_lvl.items()},
          order=[LEVELS[i] for i in (1, 2, 3, 4)])

    with open(os.path.join(BASE, a.out), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"model": os.path.basename(path), "seed": a.seed,
                   "think": a.think, "overall": ok_all / len(results),
                   "overall_soft": ok_soft / len(results),
                   "results": results}, f, ensure_ascii=False, indent=1)
    if os.path.exists(part_path):
        os.remove(part_path)
    print(f"\nПодробности: {a.out}")


if __name__ == "__main__":
    main()
