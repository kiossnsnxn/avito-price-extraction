"""Обучение, оценка и создание answer.csv"""
import os
for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(name, '1')

import argparse
import csv
import json
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict, Counter

import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from prices import extract, baseline
from features import make_features, relation

VERTICALS = ['Goods', 'Transport', 'Realty', 'Services']
NONE = 'NONE'


@dataclass
class Chat:
    id: str
    vertical: str
    messages: list
    target: str | None
    candidates: list


def read(path):
    chats = []
    with open(path, encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            messages = [(m['side'], m['text']) for m in json.loads(row['payload'])]
            assert row['chat_id'] and row['vertical'] in VERTICALS
            chats.append(Chat(row['chat_id'], row['vertical'], messages, row.get('target'), extract(messages)))
    return chats


def deduplicate(chats):
    grouped = defaultdict(list)
    for c in chats:
        grouped[c.id].append(c)
    return [group[0] for group in grouped.values() if len({c.target for c in group}) == 1]


def folds(chats, n=4):
    strata = [c.vertical + str(c.target != NONE) for c in chats]
    groups = {}
    indices = []
    for c in chats:
        key = tuple((s, ' '.join(t.casefold().split())) for s,t in c.messages)
        indices.append(groups.setdefault(key, len(groups)))
    splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=42)
    return list(splitter.split(indices, strata, indices))


def metrics(chats, predictions):
    assert len(chats) == len(predictions)
    counts = {v: Counter() for v in VERTICALS}
    for c,p in zip(chats, predictions):
        assert c.target and p
        a = counts[c.vertical]
        a['P'] += int(p != NONE)
        a['T'] += int(c.target != NONE)
        a['C'] += int(p == c.target and p != NONE)
        a['wrong'] += int(p != c.target and p != NONE and c.target != NONE)
    for a in counts.values():
        a['precision'] = a['C'] / max(1, a['P'])
        a['recall'] = a['C'] / max(1, a['T'])
        a['f1'] = 2*a['C'] / max(1, a['P']+a['T'])
    return counts


def report(label, chats, predictions):
    scores = metrics(chats, predictions)
    f = [x['f1'] for x in scores.values()]
    print(f'{label:20}', *(f'{x:.4f}' for x in f), f'  {np.mean(f):.4f}',flush=True)
    return scores


def base_predictions(chats):
    return {
        'numbers': [baseline(c.messages, extract(c.messages, simple=True)) for c in chats],
        'amounts': [baseline(c.messages,c.candidates) for c in chats],
        'rules': [baseline(c.messages,c.candidates,True) for c in chats]
    }


class Dataset:
    def __init__(self, chats, context=True, category=True):
        self.chats = chats
        dense, self.words, labels, self.blocks = [], [], [], []
        for c in chats:
            start = len(labels)
            feats = make_features(c.messages,c.candidates,context,c.vertical if category else None)
            for x, (d, w) in zip(c.candidates, feats):
                dense.append(d)
                self.words.append(w)
                labels.append(x.text == c.target)
            self.blocks.append(np.arange(start, len(labels), dtype=int))
        self.X = np.asarray(dense, dtype=np.float32)
        self.y = np.array(labels,dtype=int)

    def index(self, groups):
        return np.concatenate([self.blocks[j] for j in groups])


def fit_predict(data, train_ids, test_ids, seed=42):
    """Два независимых способа оценить совпадение кандидата с целевой строкой."""
    train = data.index(train_ids)
    test = data.index(test_ids)
    x, y = data.X, data.y
    assert all(data.chats[i].target is not None for i in train_ids)
    tree = HistGradientBoostingClassifier(max_iter=155, learning_rate=.073, max_leaf_nodes=19,
                l2_regularization=1.5, min_samples_leaf=15, early_stopping=False, random_state=seed)
    tree.fit(x[train], y[train])
    proba = np.zeros((len(y),2))
    if len(test)==0:
        return proba
    proba[test,0] = tree.predict_proba(x[test])[:,1]

    # Строим словарь только по обучающим кандидатам.
    vec = DictVectorizer(sort=False, dtype=np.float64)
    words = vec.fit_transform(data.words[i] for i in train)
    frequent = np.asarray(words.getnnz(axis=0)).ravel() >= 2
    limits = np.maximum(1, np.percentile(x[train], 95, axis=0))
    scaled = csr_matrix(np.minimum(x/limits, 1.5))
    # В линейной модели объединяем признаки диалога со словами и n-граммами.
    a = hstack([words[:,frequent], scaled[train]],format='csr')
    b = hstack([vec.transform(data.words[i] for i in test)[:,frequent],scaled[test]],format='csr')
    lr = LogisticRegression(solver='liblinear', C=1.6, max_iter=300, random_state=seed)
    lr.fit(a,y[train])
    proba[test,1] = lr.predict_proba(b)[:,1]
    return proba


def best(chats, blocks, scores):
    results = []
    for c, block in zip(chats, blocks):
        if not len(block):
            results.append((NONE,0.))
            continue
        j = int(np.argmax(scores[block]))
        results.append((c.candidates[j].text, float(scores[block[j]])))
    return results


def decide(chats, results, thresholds):
    return [price if score >= thresholds[c.vertical] else NONE
            for c,(price,score) in zip(chats, results)]


def tune(chats, results):
    thresholds = {}
    for v in VERTICALS:
        pairs = [(c.target,p,s) for c,(p,s) in zip(chats,results) if c.vertical==v]
        t = sum(y!=NONE for y,_,_ in pairs)
        scores = []
        for cut in np.arange(.16,.76,.02):
            p = sum(s>=cut for _,_,s in pairs)
            correct = sum(y==x and s>=cut and y!=NONE for y,x,s in pairs)
            scores.append((2*correct/max(1,t+p),round(float(cut),2)))
        high = max(q for q,_ in scores)
        thresholds[v] = round(float(np.median([cut for q,cut in scores if q>=high-.002])),3)
    return thresholds


# Подобраны на объединённых out-of-fold прогнозах train. Для val и test не меняются.
CUTS = {'Goods': .42, 'Transport': .43, 'Realty': .43, 'Services': .28}


# Для услуг на val отдельный порог давал больше ошибок, оставляем общий.
FINAL_CUTS = {**CUTS, 'Services': .35}


def rerank(chats, blocks, scores):
    """Среди нескольких уверенных сопоставимых предложений предпочитаем большее."""
    predictions = []
    for c, block in zip(chats, blocks):
        if not len(block):
            predictions.append(NONE)
            continue
        p = scores[block]
        top = int(p.argmax())
        if p[top] < CUTS[c.vertical]:
            predictions.append(NONE)
            continue
        choice = top
        for j,x in enumerate(c.candidates):
            if j == top or p[j] < .45:
                continue
            ratio = relation(x.value, c.candidates[choice].value)
            if ratio > 1 or (ratio == 1 and j > choice):
                choice = j
        predictions.append(c.candidates[choice].text)
    return predictions


def select(chats, blocks, scores):
    # Метка при обучении — именно максимальное предложение покупателя.
    # Число может быть пробегом или чужой ценой. Выбираем по вероятности метки.
    return decide(chats, best(chats, blocks, scores), FINAL_CUTS)


def show_details(scores):
    print('category           P     T     C   wrong   precision  recall      F1')
    for v,a in scores.items():
        print(f"{v:14} {a['P']:5} {a['T']:5} {a['C']:5} {a['wrong']:7}"
              f" {a['precision']:11.4f} {a['recall']:7.4f} {a['f1']:7.4f}")


def compare(chats, blocks, scores, baselines=True):
    print('variant               Goods  Transport Realty Services  macro-F1')
    if baselines:
        for name,p in base_predictions(chats).items():
            report(name,chats,p)
        for simple in [True, False]:
            total = hits = eligible = 0
            for c in chats:
                spans = extract(c.messages, True) if simple else c.candidates
                total += len(spans)
                if c.target != NONE:
                    eligible += 1
                    hits += any(x.text == c.target for x in spans)
            print('Coverage', 'numbers' if simple else 'amounts', hits, '/', eligible,
                  'candidates per chat', round(total / len(chats), 3))
    for name,p in [('boosting',scores[:,0]), ('logistic',scores[:,1]), ('mean',scores.mean(axis=1))]:
        pairs = best(chats,blocks,p)
        report(name+' @0.35',chats,decide(chats,pairs,{v:.35 for v in VERTICALS}))
    pairs = best(chats, blocks, scores.mean(axis=1))
    report('mean by category',chats,decide(chats,pairs,CUTS))
    report('rerank',chats,rerank(chats,blocks,scores.mean(axis=1)))
    pred = select(chats,blocks,scores.mean(axis=1))
    show_details(report('final',chats,pred))
    errors = Counter()
    for c, p in zip(chats,pred):
        if p == c.target:
            continue
        if c.target == NONE:
            errors['extra'] += 1
        elif c.target not in {x.text for x in c.candidates}:
            errors['not_found'] += 1
        elif p == NONE:
            errors['below_threshold'] += 1
        else:
            errors['wrong_choice'] += 1
    print('Errors:',dict(errors))
    # Короткий ответ определяем по тексту до просмотра разметки.
    short = [i for i,c in enumerate(chats) if any(
        c.messages[x.i][1].strip() == x.text for x in c.candidates)]
    extra = sum(chats[i].target == NONE and pred[i] != NONE for i in short)
    hits = sum(chats[i].target != NONE and pred[i] == chats[i].target for i in short)
    print('Standalone amounts:', len(short), 'extra:', extra, 'correct prices:', hits)
    return pred


def cross_validate(train, context=True, category=True):
    data = Dataset(train, context, category)
    scores = np.zeros((len(data.y),2))
    for fold,(a,b) in enumerate(folds(train),1):
        print('Fold',fold,flush=True)
        scores += fit_predict(data,a,b)
    pairs = best(train,data.blocks,scores.mean(axis=1))
    print('Estimated thresholds:',tune(train,pairs))
    compare(train,data.blocks,scores,baselines=context and category)


def check(chats, path):
    with open(path, encoding='utf-8', newline='') as f:
        reader = csv.reader(f,strict=True)
        if next(reader,None)!=['chat_id','target_price']:
            raise ValueError('Неверный заголовок')
        rows = list(reader)
    if len(rows)!=len(chats) or any(len(row)!=2 for row in rows):
        raise ValueError('Проверьте число строк или столбцов')
    answers = dict(rows)
    if len(answers)!=len(rows) or set(answers)!={c.id for c in chats}:
        raise ValueError('Повторы или несовпадение ID')
    for c in chats:
        text = answers[c.id]
        if not text or text.strip()!=text:
            raise ValueError('Пустой ответ или лишние пробелы')
        if text != NONE and not any(text in t for side,t in c.messages if not side):
            raise ValueError('Ответ отсутствует в репликах покупателя')
    print(f'CSV OK: {len(rows)} rows, {sum(x!=NONE for x in answers.values())} prices')


def write_answer(chats, predictions, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    if len(chats) != len(predictions):
        raise ValueError('Ожидается по одному ответу на диалог')
    with temp.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['chat_id','target_price'])
        writer.writerows((c.id,p) for c,p in zip(chats,predictions))
    check(chats,temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['cv','validate','predict','check'])
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--test', type=Path, help='Другой CSV с теми же тремя полями')
    parser.add_argument('--output', type=Path,default=Path('answer.csv'))
    parser.add_argument('--no-context',action='store_true',help='Для cv и validate без соседних реплик')
    parser.add_argument('--no-category',action='store_true',help='Для cv и validate без признака vertical')
    args=parser.parse_args()
    if args.mode == 'predict' and (args.no_context or args.no_category):
        parser.error('В predict используется полная модель. Для экспериментов выберите cv или validate.')
    test_path = args.test or args.data/'test.csv'
    if args.mode=='check':
        check(read(test_path),args.output)
        return
    train=deduplicate(read(args.data/'train.csv'))
    if args.mode=='cv':
        cross_validate(train,not args.no_context,not args.no_category)
        return
    val=read(args.data/'val.csv')
    if args.mode=='predict':
        if args.output.resolve() in {p.resolve() for p in (test_path,args.data/'train.csv',args.data/'val.csv')}:
            parser.error('Нельзя перезаписывать входной файл')
        train=deduplicate(train+val)
        test=read(test_path)
    else:
        test=val
    print('Train:',len(train),'Predict:',len(test),flush=True)
    data=Dataset(train+test, not args.no_context, not args.no_category)
    ids=range(len(train),len(train)+len(test))
    scores=fit_predict(data,range(len(train)),ids)
    blocks=data.blocks[len(train):]
    if args.mode=='validate':
        compare(test,blocks,scores)
    else:
        pred=select(test,blocks,scores.mean(axis=1))
        write_answer(test,pred,args.output)


if __name__ == '__main__':
    main()
