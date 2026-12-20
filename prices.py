"""Выделение сумм с сохранением позиции в исходной реплике."""
import re
from dataclasses import dataclass

# Служебные метки заменяем пробелами той же длины. Позиции символов сохраняются.
TECH = re.compile(r'<[A-Z_]+(?:-#\d+)?>|\\u[0-9a-fA-F]{4}|https?://\S+')
NUM = r"\d+(?:[ \u00a0\u202f'’]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)*"
CURRENCY = r'(?:руб(?:лей|ля|ль|ле)?|р|рэ|доллар(?:ов|а)?|евро|[₽€$])'
SCALE = (r'(?:миллион(?:а|ов)?|милион(?:а|ов)?|милли?ард(?:а|ов)?|млрд|млн|мил|мл|лям(?:а|ов)?|'
         r'тысяч(?:и|у|а)?|тысч?|тисяч|тыщ(?:и|у|а)?|тсч|тыш|кк|[кkтм])')
END = r'(?![а-яёa-z])'
SUFFIX = rf'(?:{SCALE}\.?[^\S\n]*{CURRENCY}|{SCALE}|{CURRENCY}){END}'
# Составная запись «2 млн 300 тысяч» образует один фрагмент.
COMPOUND = re.compile(r'\d+[ \u00a0]*(?:млн|миллион[а-я]*|лям|миль)[. ]*\d{1,3}(?:\s*(?:т(?:ыс(?:яч[и]?)?)?|тр|к))?(?!\d)',re.I)
AMOUNT = re.compile(rf'(?P<num>{NUM})(?:[^\S\n]*(?:т\.[^\S\n]*р\.|{SUFFIX}))?', re.I)
DIGITS = re.compile(NUM)
WORDS = (r'один|одна|одну|две|два|три|четыре|пять|шесть|семь|восемь|девять|десять|'
         r'одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|'
         r'восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|'
         r'восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|'
         r'восемьсот|девятьсот|полтора|полторы|тысяч[аиу]?|тыщ[ауи]|миллион(?:а|ов)?|'
         r'полмиллиона|милион|мильон|лям(?:а|ов|он)?|лимон|сотку|пят[её]рку|десятку|полтинник|тр[её]хсот|единичку|двестиписят|пятьсят')
SPELLED = re.compile(rf'\b(?:{WORDS})(?: +(?:{WORDS}))*(?: +(?:сотен|{SUFFIX}))?\b', re.I)
TOKEN = re.compile(r'[а-яёa-z]+|\d+|[₽€$?!%]', re.I)


def clean(text):
    return TECH.sub(lambda m: ' ' * len(m[0]), text)


def numeric(text):
    """Масштаб для сравнения. Короткие записи без единиц остаются неоднозначными."""
    match = DIGITS.search(text)
    if not match:
        return 0
    parts = re.split(r'[.,]', re.sub(r"[\s'’]", '', match[0]))
    if len(parts) == 2 and len(parts[1]) < 3:
        value = float('.'.join(parts))
    else:
        value = float(''.join(parts))
    suffix = text[match.end():].strip().lower()
    if suffix.startswith('млрд'):
        return value * 1e9
    if suffix.startswith(('м', 'лям', 'кк')):
        return value * 1e6
    if suffix.startswith(('т', 'к', 'k')):
        return value * 1000
    return value


@dataclass
class Candidate:
    text: str
    i: int
    start: int
    end: int
    value: float
    number: str
    suffix: str


def extract(messages, simple=False):
    results = []
    for i, (side, original) in enumerate(messages):
        if side:
            continue
        text = clean(original)
        pattern = DIGITS if simple else AMOUNT
        spans = []
        for m in pattern.finditer(text):
            start, end = m.span()
            # Не захватываем пробелы, оставшиеся после маскирования.
            if original[start:end] != text[start:end]:
                end = m.end('num') if not simple else m.end()
            num = m[0] if simple else m['num']
            spans.append((start, end, num))
        if not simple:
            for m in COMPOUND.finditer(text):
                a, b = m.span()
                if original[a:b] == text[a:b]:
                    spans.append((a, b, DIGITS.match(text, a)[0]))
            for m in SPELLED.finditer(text):
                a, b = m.span()
                if original[a:b] == text[a:b] and not any(a < y and b > x for x, y, _ in spans):
                    spans.append((a, b, ''))
        for a, b, num in sorted(spans):
            raw = original[a:b]
            results.append(Candidate(raw, i, a, b, numeric(raw), num, raw[len(num):].strip().lower()))
    return results


def tokens(s):
    return ['#' if x.isdigit() else x.lower().replace('ё', 'е') for x in TOKEN.findall(s)]


OFFER = (r'забер|забра|купл|купить|отдад|отда[шй]|отдаете|продад|продаш|уступ|'
         r'готов|предл[оа]|рассмотр|давай|бюджет|согла|заеду|взял|возьм|беру|по рукам|'
         r'договор|могу|максим|на руках|налич|устроит|улож|сдадите|сниму|край|потяну')
NONPRICE = (r'^(?:шт|чел|мест|дн|час|мин|сут|мес|год|лет|км|мм|см|кг|соток|метр|'
            r'квадрат|кв\b|размер|литр|штук|фото|рублей скид|%|дек|янв|фев|март|апр|'
            r'ма[йя]|ию[нл]|авг|сент|окт|нояб|гб|gb|эт[а.]|ноч|спал|комн|года)')


def rule_score(c, clean_text):
    left = clean_text[:c.start].lower().rstrip()
    right = clean_text[c.end:].lower().lstrip()
    if re.search(NONPRICE, right) or re.search(r'(скидк\w*|доставк\w*|доплат\w*|скин\w*)\s*$', left):
        return False
    if c.suffix and c.suffix != 'м' and c.number:
        return True
    if not left.strip(' .,!?') and not right.strip(' .,!?') and c.value >= 10:
        return True
    return bool(re.search(OFFER, left[-42:] + ' ' + right[:42])
                or re.search(r'\bза$|\bдо$', left))


def baseline(messages, candidates, rules=False):
    eligible = [c for c in candidates if not rules or rule_score(c, clean(messages[c.i][1]))]
    if not eligible:
        return 'NONE'
    return max(eligible, key=lambda c: (c.value, c.i, c.start)).text
