"""추가 학습 자료의 문장 끝맺음과 첫머리 연결 표현을 비교한다."""

import argparse
from collections import Counter
from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.ticker import MaxNLocator

from kiwipiepy import Kiwi
from run_korean_retraining import read_generated, select_human
from run_korean_improvement import prepare_improvement_data

ROOT = Path(__file__).resolve().parent

# 같은 높임이나 평서형에 해당하는 받침 유무에 따른 어미를 묶는다.
variants = {
    'ᆸ니다':'-습니다/-ㅂ니다', '습니다':'-습니다/-ㅂ니다',
    '다':'-다/-ㄴ다/-는다', 'ᆫ다':'-다/-ㄴ다/-는다', '는다':'-다/-ㄴ다/-는다',
    'ᆯ까':'-ㄹ까/-을까', '을까':'-ㄹ까/-을까',
    'ᆯ까요':'-ㄹ까요/-을까요', '을까요':'-ㄹ까요/-을까요',
    '어요':'-아요/-어요', '아요':'-아요/-어요',
    'ᆸ니까':'-습니까/-ㅂ니까', '습니까':'-습니까/-ㅂ니까',
}
markers = ('예를 들어', '이와 같이', '그 결과', '다시 말해', '따라서', '그러나', '그런데',
           '하지만', '그렇지만', '반면', '또한', '그리고', '그러므로', '그래서', '결국',
           '다만', '물론', '즉', '우선', '먼저', '다음으로', '이처럼', '게다가', '오히려',
           '예컨대', '한편', '마지막으로', '나아가', '더욱이', '아울러')
marker = re.compile(r'^[\s"“‘]*(?:('+'|'.join(markers)+r'))(?=\s|[,，:：]|$)')

def count_styles(texts, kiwi):
    endings, starts, total = Counter(), Counter(), 0
    for sentences in kiwi.split_into_sents(texts.tolist(), return_tokens=True):
        for sentence in sentences:
            terminal = [i for i,t in enumerate(sentence.tokens) if t.tag == 'SF'
                        and any(mark in t.form for mark in '.!?。？！')]
            # 문장 부호 없이 100어절에서 잘린 마지막 문장은 제외한다.
            if not terminal or any(t.tag not in {'SSC','SSO','SF','SY','SP','SE'}
                                   for t in sentence.tokens[terminal[-1]+1:]):
                continue
            total += 1
            lexical = [t for t in sentence.tokens[:terminal[-1]] if not t.tag.startswith('S')]
            if lexical and lexical[-1].tag == 'EF':
                form = lexical[-1].form
                endings[variants.get(form, '-' + form.translate(str.maketrans('ᆫᆯᆸ','ㄴㄹㅂ')))] += 1
            matched = marker.match(sentence.text)
            if matched:
                starts[matched.group(1)] += 1
    return endings, starts, total

def style_table(a, h, kind, n_ai, n_h):
    result = pd.DataFrame([{'expression':x,'ai_count':a[x],'human_count':h[x]} for x in sorted(a.keys()|h.keys())])
    result['ai_rate'] = result.ai_count * 100/n_ai
    result['human_rate'] = result.human_count * 100/n_h
    result['pooled_count'] = result.ai_count + result.human_count
    result.insert(0,'type',kind)
    return result.sort_values(['pooled_count','expression'],ascending=[False,True])


def run(work_dir, data_dir, output):
    output.mkdir(parents=True, exist_ok=True)
    katfish, _, train, valid, test, all_train, all_valid = prepare_improvement_data(work_dir)
    ai, _ = read_generated(data_dir)
    human, _ = select_human(work_dir, katfish, train, valid, test, all_train, all_valid)
    kiwi = Kiwi(num_workers=2)
    e_ai, c_ai, n_ai = count_styles(ai["text"], kiwi)
    e_h, c_h, n_h = count_styles(human["text"], kiwi)

    endings = style_table(e_ai, e_h, '종결어미', n_ai, n_h)
    connect = style_table(c_ai, c_h, '문장 첫 연결 표현', n_ai, n_h)
    print('완결 문장',n_ai,n_h)
    print(endings.head(8).to_string(index=False))
    print(connect.head(8).to_string(index=False))
    export = pd.concat([endings,connect])
    export['ai_sentences'] = n_ai
    export['human_sentences'] = n_h
    export.to_csv(output/'korean-style-counts.csv',index=False,encoding='utf-8-sig')

    paper = '#FBFAF5'
    ink = '#192921'
    sub = '#4F6157'
    colors = ['#246853','#A54C32']
    families = {entry.name for entry in fontManager.ttflist}
    family = next((name for name in ("Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic")
                   if name in families), None)
    if family is None:
        raise ValueError("한글 그래프를 그리려면 맑은 고딕, Noto Sans CJK KR 또는 NanumGothic이 필요합니다.")
    font = FontProperties(family=family)
    bold = FontProperties(family=family, weight="bold")
    fig = plt.figure(figsize=(13.6,7.65),facecolor=paper)
    fig.text(.055,.900,'AI 글과 사람 글은 문장을 어떻게 쓰나',fontproperties=bold,fontsize=30,color=ink)
    fig.text(.055,.842,'추가 학습 자료의 앞 100어절에서 확인한 문장 100개당 등장 횟수',
             fontproperties=font,fontsize=14,color=sub)
    fig.text(.055,.774,f'●  AI 글 {len(ai)}편 · {n_ai:,}문장',fontproperties=bold,fontsize=13,color=colors[0])
    fig.text(.322,.774,f'●  사람 글 {len(human)}편 · {n_h:,}문장',fontproperties=bold,fontsize=13,color=colors[1])

    for i, data, heading in [(0,endings,'문장 끝 종결어미'),(1,connect,'문장 첫머리 연결 표현')]:
        local = data.head(6).iloc[::-1]
        x = [.163,.636][i]
        fig.text([.055,.546][i],.68,heading,fontproperties=bold,fontsize=20,color=ink)
        ax = fig.add_axes([x,.228,.298,.411],facecolor=paper)
        ys = np.arange(len(local))
        for rates,ofs,color in [(local.ai_rate,.16,colors[0]),(local.human_rate,-.16,colors[1])]:
            ax.barh(ys+ofs,rates,height=.25,color=color,zorder=3)
            max_rate = max(local.ai_rate.max(),local.human_rate.max())
            for y,v in zip(ys+ofs,rates):
                ax.text(v+max_rate*.025,y,f'{v:.1f}',va='center',fontproperties=bold,fontsize=10.5,color=ink)
        ax.set_yticks(ys,local.expression,fontproperties=font,fontsize=13)
        ax.set_xlim(0,max_rate*1.22)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis='x',color='#E2E6DC',zorder=0)
        ax.tick_params(axis='both',length=0,pad=9,labelcolor=sub)
        for item in ax.get_xticklabels():
            item.set_fontproperties(font)
            item.set_fontsize(10)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.055,.128,'각 항목에서 두 자료를 합쳐 가장 많이 나온 표현 6개를 표시했습니다. 두 그래프의 눈금은 범위가 다릅니다.',
             fontproperties=font,fontsize=10.5,color=sub)
    fig.text(.055,.088,'주제 단어는 집계하지 않았습니다. 장르와 수집 방식의 차이는 문체에도 영향을 줄 수 있습니다.',
             fontproperties=font,fontsize=10.5,color=sub)
    fig.savefig(output/'korean-style-comparison.png',dpi=155,facecolor=paper)

    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "ai100")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.work_dir, args.data_dir, args.output_dir)
