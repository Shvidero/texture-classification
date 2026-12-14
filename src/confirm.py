# Проверка устойчивости на другом разбиении train. Все метрики читаются из JSON.

import csv
import json
from pathlib import Path
from src.core import save_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def quality(m):
    return (m['accuracy'] + m['macro_f1'])/2


def ranking():
    rows = []
    for path in sorted(Path('study/2026').glob('*.json')):
        if path.name=='folds.json':
            continue
        a,b = read(Path("study") / path.name),read(path)
        assert a['train']==b['train']
        for k,r in a['rules'].items():
            if k not in b['rules']:
                continue
            u,v,t=r['oof'], b['rules'][k]['oof'], r['val']
            assert r['specs']==b['rules'][k]['specs']
            assert t['correct']==b['rules'][k]['val']['correct']
            n = len(set(r['specs'].split()))
            passes = sum(1 if ':1' in s else (4 if ':4' in s else 2) for s in set(r['specs'].split()))
            score = .4*quality(u)+.4*quality(v)+.2*quality(t)
            rows.append(dict(experiment=a['name'],rule=k,specs=r['specs'],passes=passes,
                             cv42_acc=u['accuracy'],cv42_f1=u['macro_f1'],cv2026_acc=v['accuracy'],
                             cv2026_f1=v['macro_f1'],val_acc=t['accuracy'],val_f1=t['macro_f1'],
                             score=score,loss=.4*u['loss']+.4*v['loss']+.2*t['loss']))
    rows.sort(key=lambda r:(-r['score'],r['loss'],r['passes']))
    with open('study/confirmation.csv','w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows[:12]:
        print(row['experiment'],row['rule'],row['passes'], ' '.join(f'{v:.4f}' for v in list(row.values())[4:]))
    return rows


if __name__ == '__main__':
    ranking()
