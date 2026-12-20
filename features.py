"""Признаки одного фрагмента"""
import math
import re
from collections import Counter

from prices import clean, tokens, OFFER, NONPRICE, DIGITS, AMOUNT, numeric

# Для деревьев выделяем понятные группы слов. Линейная модель получает и сами слова.
CUES = {
    'bid': r'предлаг|предлож|предлога|рассмотр|рассматр|могу дать|готов дать|даю\b',
    'take': r'заб[еи]р|забра|купл|покуп|купить|возьм|взять|беру|заберу|взял|сниму|снять|приобрет|забирать',
    'sell': r'отда|прода[дшете]|уступ|сда[дше]|отпусти|подвин|соглас|отправите|отпуст|отд[оа]|скинете до',
    'budget': r'бюдже|бюжд|бюжет|бюдже|бюдж|бюдь|рассчитыва|расчитыва|закладыва|потолок|лимит|уложи|располага',
    'cap': r'макс|край|предел|верхн|не бол|не выш|не доро|до\b|больше нет|только|потян|хват|меньше|миним|выше',
    'cash': r'налич|на руках|нал\b|деньг|денег|в наличии|в карман|всего есть|есть на',
    'deal': r'готов|устро|договор|договорим|договорит|интересн|актуаль|давайте|давай\b|по рукам|сойдет|возможн|можно|реальн',
    'price': r'цен|стоим|стоит|рубл|дорог|прайс|оплат|запла|платить|сумм|дороговат|дешев|торг',
    'ask': r'сколько|какая|какую|почем|посчит|расчет|рассчет|рассчит|получается|выходит|выйдет|подскаж|уточн|правильно',
    'discount': r'скид|сниж|скин|сбро|уступк|сбав|доплат|доплоч|обмен|вычет|минус|комисси|аванс|задат|доставк|пересыл',
    'alternative': r'наш[её]л|видел|рынк|магазин|новый|новые|других|уже куп|объявлен|брал|покупал|предлагают|брали|продают',
    'timing': r'сегодня|завтра|сразу|сейчас|приед|подъед|выеду|заеду',
    'refusal': r'нет\b|мало|низк|дешев|удачи|спасибо|дорог|не интерес|не отдам|без торга|не готов|не продам|отказ|не могу|смешно|извините',
    'agreement': r'хорошо|договор|соглас|забирай|ладно|приезжа|устроит|можно|отдам|давай|готов|продам|звоните',
    'unit': r'\b(?:год|час|минут|ширин|высот|длин|размер|площад|этаж|км|пробег|суток|человек|штук|месяц|квадрат|ночей)',
    'address': r'адрес|улиц|телефон|дом\b|номер|подъезд|врем[яе]|артикул|квартир|дат[ау]|какого числа',
    'template': r'комментарий|подробност|какая вам|выберите|опишите|нужна услуга|когда нужн|количество|что требуется',
    'greeting': r'здрав|привет|добры|доброго|добрый|доброе|день добрый',
}
CUES = {name: re.compile(p) for name, p in CUES.items()}


def near_words(left, right, prev, after, more):
    # Метка позиции отличает «за 500» от «500 за доставку».
    result = {}
    for key, words in [('l', tokens(left)[::-1]), ('r', tokens(right))]:
        for j, word in enumerate(words[:12]):
            weight = 1 if j == 0 else .6 if j < 4 else .25
            result[key + 'w=' + word] = weight
            result[key + 's=' + word[:5]] = weight
            if j < 4:
                result[key + str(j) + word] = weight
                result[key + str(j) + word[:4] + '_'] = weight
                if j + 1 < len(words):
                    result[key + word + '_' + words[j+1]] = .7 * weight
        if not words:
            result[key + 'empty'] = 1
        if words:
            result[key + '1=' + words[0][:3]] = .8
            result[key + 'last=' + words[0][-3:]] = .6
    # Символьные фрагменты вблизи числа смягчают влияние опечаток.
    for key, s in [('a',left[-32:]), ('b',right[:32])]:
        s = re.sub(r'\d+', '#', s)
        for k in (3, 4):
            for j in range(len(s)-k+1):
                result[key + ':' + s[j:j+k]] = .22
    if more:
        for key, s in [('p',prev), ('n',after)]:
            for word in tokens(s)[:18]:
                result[key + '=' + word[:5]] = .45
    return result



EXTRA = {
    'outsider': r'мне (?:уже )?(?:предл|сказал|делал)|предложил|предлагал|предлагают|другие|другой|другие|других|уже наш|наш[её]л|куплен|купил|взял[аи]? за|брал[аи]? за|есть за|продают|уже договор|дешевле|уже зака|сосед|новые|на авито|в магазине',
    'question_price': r'какая (?:у вас )?цена|ваша цена|сколько сто|у вас в об|почему|указан|в объяв|у вас за|правильно|эта цена|стоимость за|цена за|цена актуаль|стоит ли|по цене|за сколько',
    'bid_strong': r'предлагаю|предложу|могу предлож|смогу пред|готов предлож|купил бы|готов[аы]? (?:куп|да|вз|заб|плат|запла)|рассмотрите|давайте за|я бы (?:взял|забр)|дам\b|мне по карману|бюджет|мой предел|готов[аы]? на',
    'cut': r'разниц|доплат|скидк|сброс|скинуть|плюс|уступите на|прибав|аванс|комисси|добав|торг на|рассроч|обмен',
    'negative': r'много|дорог|не надо|не потян|не готов|не смо|не хочу|не буду|не устраив|нет смысла|передумал|многовато|не подходит|откаж|вряд ли|не возьм|не куп|не отдам|не интерес',
    'sell_side': r'продаю|продам|заберете|заберешь|забирай|выкуп|отдам|готовы куп|вы предложите|есть на продажу|мой автомобиль|хочу продать|за сколько куп',
    'willing': r'моя цена|наша цена|планир|по деньгам|хотел[аи]? бы|хочется|рассматр|расчет на|в пределах|огранич|рассчит|расчит|можем|смогу|улож|доход|хват|желательно|желаем|плачу|дам за|заплат|устроит',
    'technical': r'вынос|тонн|мешк|куб|диагонал|вес|сколько шт|сколько чел|этаж|длительн|часов|минут|километр|мощнос|жить будет|возраст|дистанц|спальн|спальных|человек|числа|время|размер|длина|высота|пробег|телефон|память|айфон|модель',
    'response':r'сколько (?:дад|готов|предл|хот|мож|рассч)|ваш[аи]? (?:цен|предл|бюджет)|какую (?:цен|сумм)|предлагайте|на какую|готовы отдать|за сколько|сколько хотите|почем|торг',
}
EXTRA = {k:re.compile(v) for k,v in EXTRA.items()}


def relation(a, b):
    """Сопоставляем близкие масштабы: «15» и «16 тысяч», «1.2» и «1150000»."""
    if a <= 0 or b <= 0:
        return 0
    q = a/b
    if .45 <= q <= 2.2:
        return q
    for scale in (1000, 1000000):
        if .6 <= q*scale <= 1.65:
            return q*scale
        if .6 <= q/scale <= 1.65:
            return q/scale
    return 0


def extra_features(c, j, candidates, left, right, prev, after, values, messages, context):
    result = {}
    for where, text in [('before',left[-55:]),('after',right[:55])]:
        for key, pattern in EXTRA.items():
            result[where+key] = bool(pattern.search(text))
    if context:
        for key, pattern in EXTRA.items():
            result['prev_'+key] = bool(pattern.search(prev))
            result['next_'+key] = bool(pattern.search(after))
        # Согласие и отказ продавца помогают распознать короткие реплики.
        result['refusal_start'] = bool(re.search(r'^(?:[\s\W]*)(?:нет|мало|не |дорог|смешно|извините|увы|неа|отказ)',after))
        result['counter'] = bool(re.search(r'отдам|миним|ниже|забира|крайн|последн|дешевле|скину|уступ',after))
        result['prev_cost'] = bool(re.search(r'оплат|деньг|руб|сколько|цен|₽|предл|дайте|хотите|бюджет|торг',prev))
        for name, s in [('p',prev), ('n',after)]:
            ratios = [relation(c.value, numeric(m[0])) for m in AMOUNT.finditer(s)]
            result[name+'similar'] = any(ratios)
            result[name+'lower'] = any(0 < q < 1 for q in ratios)
            result[name+'equal'] = 1 in ratios
    earlier = [relation(c.value,v) for v in values[:j]]
    later = [relation(c.value,v) for v in values[j+1:]]
    for key, q in [('earlier',earlier), ('later',later)]:
        result[key+'_higher'] = any(0 < x < 1 for x in q)
        result[key+'_lower'] = any(x > 1 for x in q)
        result[key+'_same'] = 1 in q
    result['next_to_unit'] = bool(re.match(r'^(шт|чел|руб за|кг|тон|кв|ед|штук|недел|дн|час|сут|куб|комн|сек|мин|труб|мес|г\b|упак|мест|этаж|год|метр|фото|рублей за)',right))
    result['budget_before'] = bool(re.search(r'бюджет[^\d]{0,28}$', left))
    result['budget_range'] = bool(re.search(r'бюджет.{0,30}от.{0,20}до\W*$',left,re.S))
    result['price_before'] = bool(re.search(r'(?:стоимост|цен[уаые]|оплат|рублей|сумм)[^\d]{0,10}$',left))
    result['mark_after'] = bool(re.match(r'^(?:дорого|много|не буду|это много|не готов|дороговато|не потяну|дороговиз)',right))
    result['currency_before'] = bool(re.search(r'рублей|тысяч|тыс\.?$|млн\.?$',left[-12:]))
    result['price_tag'] = bool(re.match(r'^(?:т|к|м|р|млн|₽|тыс|миллион|руб)',c.suffix))
    result['raw_number'] = math.log1p(min(numeric(c.number), 1e10))
    result['combined'] = sum(ch.isdigit() for ch in c.suffix)>0
    result['plus'] = left.endswith(('+','-')) or right.startswith('+')
    result['greeting_alone'] = bool(re.fullmatch(r'[\s.,!?]*(?:привет|приветствую|здравствуйте|добрый день|доброе утро|добрый вечер|здравствуй)[\s,!.?]*(?:за)?',left))
    result['local_offer'] = bool(re.search(OFFER,left[-23:]+' '+right[:24]))
    result['before_offer'] = bool(re.search(r'(?:заберу|куплю|отдадите|готов|устроит|можно|давайте|предлагаю|дам|рассмотрите|предложить|заплачу|могу|могу дать)[\s\W]*(?:за|до)?$',left))
    result['direct'] = bool(re.match(r'^[\s,!?]*(?:отдад|отдашь|забер|забр|усту|договор|рассмотр|возмож|возьм|купл|готов|налич|по рукам|сдад|предл|устро|забир|продад|смож|край|максим|можно|интересн)',right))
    result['has_more_digits'] = any(ch.isdigit() for ch in left)
    return result

def make_features(chat, candidates, context=True, category=None):
    messages = [clean(t).lower().replace('ё', 'е') for _,t in chat]
    c_per_msg = Counter(c.i for c in candidates)
    digits = [re.sub(r'\D', '', c.number) for c in candidates]
    sellers = [(i, s) for i, s in enumerate(messages) if chat[i][0]]
    seller_numbers = [(i, re.sub(r'\D','',m[0])) for i,s in sellers for m in DIGITS.finditer(s)]
    values = [c.value for c in candidates]
    features = []
    for j,c in enumerate(candidates):
        i = c.i
        msg = messages[i]
        l, r = msg[:c.start], msg[c.end:]
        left, right = l.rstrip(), r.lstrip()
        prev = messages[i-1] if i and context else ''
        after = messages[i+1] if context and i+1 < len(chat) else ''
        d = digits[j]
        unit = c.suffix
        length = len(d)
        f = {
            'digits': length, 'words': not c.number, 'has_unit': bool(unit and c.number),
            'rub': bool(re.search(r'руб|р$|р\.$|₽|€|\$',unit)),
            'scale': bool(re.match('ты|т|к|k|мл|мил|лям',unit)),
            'million': bool(re.search('мл|мил|лям',unit)),
            'm': unit == 'м', 't': unit == 'т', 'k': unit in ('к','k'),
            'zeroes': length-len(d.rstrip('0')), 'round': d.endswith(('0','5')),
            'leading0': d.startswith('0'), 'decimals': len(c.number)-length,
            'comma': ',' in c.number, 'dot': '.' in c.number,
            'numeric': math.log1p(min(c.value,1e12)), 'nwords': len(msg.split()),
            'letters_l': len(re.findall('[а-яa-z]', l)), 'letters_r': len(re.findall('[а-яa-z]', r)),
            'left': len(left), 'right': len(right), 'empty_l': not left, 'empty_r': not right,
            'question': '?' in r[:4], 'question_msg': '?' in msg,
            'alone': not left.strip(' ,.?!') and not right.strip(' ,.!?)'),
            'glued_l': bool(l and l[-1].isalpha()), 'glued_r': bool(r and r[0].isalpha()),
            'nonprice': bool(re.search(NONPRICE, right)), 'percent': right.startswith('%'),
            'punct': right.startswith((',', '.', '!', '?', ')')),
            'za': bool(re.search(r'\bза$',left)), 'do': bool(re.search(r'\bдо$',left)),
            'po': bool(re.search(r'\bпо$',left)), 'ot': bool(re.search(r'\bот$',left)),
            'v': bool(re.search(r'\b[вск]$',left)), 'na': bool(re.search(r'\bна$',left)),
            'is_year': len(d)==4 and 1950 <= int(d) <= 2035,
            'time': bool(re.search(r'\d[:/]\s*$',l) or re.match(r'\s*[:/]\d',r)),
            'low': bool(re.match(r'^\s*[-–—]\s*\d',r)),
            'upper': bool(re.search(r'\d\s*[-–—]\s*$',l)),
            'no_more': not re.search(r'\d',r), 'msg_numbers': c_per_msg[i],
            'candidates': len(candidates), 'distinct': len(set(digits)),
            'repeated': digits.count(d), 'position': j, 'remaining': len(candidates)-j-1,
            'max': c.value==max(values), 'below': sum(v > c.value for v in values),
            'increased': j>0 and c.value>values[j-1],
            'messages': len(chat), 'index': i, 'later': len(chat)-i-1,
        }
        windows = {'l': left[-40:], 'r': right[:40], 'msg': msg}
        if context:
            windows.update(prev=prev[-120:], next=after[:120])
            f.update({
                'prev_seller': i>0 and chat[i-1][0], 'next_seller': i+1<len(chat) and chat[i+1][0],
                'prev_num': bool(re.search(r'\d',prev)), 'next_num': bool(re.search(r'\d',after)),
                'repeat_seller': any(n==d and k<i for k,n in seller_numbers),
                'repeat_after': any(n==d and k>i for k,n in seller_numbers),
                'close_quote': any(k<i and 0.5*int(n)<=int(d or 0)<=int(n) for k,n in seller_numbers),
            })
        for label,s in windows.items():
            for cue,pat in CUES.items():
                f[label+'_'+cue] = bool(pat.search(s))
        f.update(extra_features(c, j, candidates, left, right, prev, after, values, messages, context))
        words = near_words(l, r, prev, after, context)
        if category:
            words['vertical='+category] = 1
            for v in ['Goods','Transport','Realty','Services']:
                f[v] = category == v
        features.append((list(f.values()), words))
    return features
