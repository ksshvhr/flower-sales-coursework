from pathlib import Path
from html import escape
import json
import pandas as pd
from plotly.offline import get_plotlyjs
import study

root=Path(__file__).resolve().parent
frame=study.read_mart()
frame['sale_date']=frame.sale_date.dt.strftime('%Y-%m-%d')
table_dir=root/'results'/'tables'
stamp=json.loads((root/'results'/'analysis_snapshot.json').read_text(encoding='utf-8'))
manifest=json.loads((root/'data'/'prepared'/'manifest.json').read_text(encoding='utf-8'))
if stamp['inputs']!=manifest['hashes'] or stamp['sales_mart_sha256']!=manifest['sales_mart_sha256']:
    raise ValueError('После обновления витрины повторите расчеты в ноутбуке 2.4.')
h1=pd.read_csv(table_dir/'06_H1_сумма.csv').iloc[1]
h2=pd.read_csv(table_dir/'29_H2_совместная.csv').iloc[0]
h3=pd.read_csv(table_dir/'09_H3_праздники.csv').iloc[0]
separate=pd.read_csv(table_dir/'30_H2_по_видам.csv')
def number(x, places=2, sign=False):
    return format(x,('+' if sign else '')+f'.{places}f').replace('.',',')
def effect(x,lo,hi,unit):
    return f'{number(x,sign=True)} {unit}, 95%-й интервал от {number(lo)} до {number(hi)} {unit}'
def decision(p):
    return 'Различие обнаружено' if p < .05 else 'Различие не установлено'
rows=[
    ('H1. Сумма строки при сопоставимых условиях',
     effect(h1.difference_pct,h1.low_pct,h1.high_pct,'%'),f'p = {number(h1.p_value,3)}. {decision(h1.p_value)}.'),
    ('H2. Доли видов в количестве проданных единиц',
     f'Тест Вальда = {number(h2.wald)}, степеней свободы {int(h2.df)}',
     f'p = {number(h2.p_joint,3)}. {decision(h2.p_joint)}. После поправки Холма значимых видов: {int(separate.p_holm.lt(.05).sum())} из {len(separate)}.'),
    ('H3. Дневная доля онлайн в праздники',
     effect(h3.difference_pp,h3.low_pp,h3.high_pp,'п.п.'),f'p = {number(h3.p_value,3)}. {decision(h3.p_value)}.')
]
inference=''.join('<tr>'+''.join('<td>'+escape(str(value))+'</td>' for value in row)+'</tr>' for row in rows)
cols=['sale_date','region','flower','platform','channel_type','day_type','total_amount','quantity','price_band']
data=frame[cols].to_json(orient='values',force_ascii=False)
html="""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Цветы | Онлайн и офлайн</title>
<style>
:root{color:#1f302c;background:#f2f5ef;font-family:Inter,system-ui,sans-serif;font-size:15px}
body{max-width:1450px;margin:auto;padding:28px 30px 60px} header{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;padding:13px 0 23px;border-bottom:1px solid #c5d5c9}
.eyebrow{letter-spacing:.13em;text-transform:uppercase;font-size:11px;color:#527468;font-weight:700} h1{font:600 clamp(2rem,4vw,4rem)/1.07 Georgia,serif;margin:8px 0} header p{margin:0;color:#51645c} .period{flex-shrink:0;text-align:right;font-size:13px}
.filters{display:grid;grid-template-columns:repeat(6,minmax(115px,1fr)) auto;gap:10px;padding:20px 0 9px}
label{display:flex;flex-direction:column;gap:5px;font-weight:600;font-size:12px;color:#3c554c} input,select,button{box-sizing:border-box;font:inherit;width:100%;padding:10px 8px;border:1px solid #c6d6cb;border-radius:6px;background:#fff;color:#233b33}
button{align-self:end;width:auto;cursor:pointer;background:#285e50;color:#fff;border-color:#285e50} button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #9a5a40;outline-offset:2px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:12px 0 15px}.kpi,.panel{background:#fff;border:1px solid #d5e0d6;border-radius:10px}
.kpi{padding:14px}.kpi div:first-child{font-size:12px;color:#53665c}.kpi b{display:block;color:#214d42;font-size:clamp(1.05rem,2.4vw,1.8rem);margin-top:5px}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:12px}.panel{overflow:hidden;padding:13px 10px 2px}.panel h2{margin:0 12px 4px;font-size:16px}.panel p{margin:0 12px 6px;font-size:12px;color:#52655b}
.chart{height:320px}.wide{grid-column:span 2} .notes{margin-top:20px;color:#52655b;font-size:13px} a{color:#285e50}.status{margin:2px 0;color:#6b4236}
.inference{padding:18px;margin-top:18px}.inference h2,.inference p{margin-left:0}.inference table{border-collapse:collapse;font-size:14px;width:100%;margin-top:12px}.inference th,.inference td{padding:9px 10px;text-align:left;vertical-align:top;border-top:1px solid #d5e0d6}.inference th{font-weight:600;background:#eff4ee} @media(max-width:600px){.inference{padding:10px}.inference th,.inference td{padding:6px 3px;font-size:12px}}
@media(max-width:850px){body{padding:18px}.filters{grid-template-columns:repeat(3,minmax(0,1fr))}.charts{grid-template-columns:1fr}.wide{grid-column:auto}.period{display:none}}
@media(max-width:475px){.kpis{grid-template-columns:1fr 1fr}.filters{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style></head><body>
<header><div><div class="eyebrow">Курсовой проект · Вахрушева Ксения</div><h1>Цветы онлайн и офлайн</h1><p>Сравнение каналов в наборе Florist shop</p></div><div class="period">Китай<br>2024 — май 2025</div></header>
<div class="filters">
<label>С даты<input type="date" id="start" min="2024-01-01" max="2025-05-31" value="2024-01-01"></label>
<label>По дату<input type="date" id="end" min="2024-01-01" max="2025-05-31" value="2025-05-31"></label>
<label>Регион<select id="region" aria-label="Регион"></select></label>
<label>Вид цветов<select id="flower" aria-label="Вид цветов"></select></label>
<label>Канал или платформа<select id="platform" aria-label="Канал или платформа"></select></label>
<label>Тип дня<select id="dtype" aria-label="Тип дня"></select></label>
<button id="reset">Сбросить</button>
</div>
<div class="status" id="status" aria-live="polite"></div>
<div class="kpis">
<div class="kpi"><div>Строки продаж</div><b id="rows"></b></div>
<div class="kpi"><div>Доля онлайн по строкам</div><b id="share"></b></div>
<div class="kpi"><div>Медиана онлайн, д.е.</div><b id="medianOnline"></b></div>
<div class="kpi"><div>Медиана офлайн, д.е.</div><b id="medianOffline"></b></div>
</div>
<div class="charts">
<section class="panel wide"><h2>Динамика по месяцам</h2><p>Количество строк в выбранном интервале. Неполные месяцы включают только выбранные даты.</p><div class="chart" id="months"></div></section>
<section class="panel"><h2>Виды цветов</h2><p>Доля единиц внутри каждого канала для выбранных строк.</p><div class="chart" id="flowers"></div></section>
<section class="panel"><h2>Регионы</h2><p>До 10 регионов с наибольшим количеством строк после фильтрации.</p><div class="chart" id="regions"></div></section>
<section class="panel"><h2>Тип календарного дня</h2><p>Праздники, обычные дни и переносы выходных по данным API.</p><div class="chart" id="days"></div></section>
<section class="panel"><h2>Платформы</h2><p>Медиана суммы строки; размер выборки указан при наведении.</p><div class="chart" id="platforms"></div></section>
<section class="panel"><h2>Ценовые группы</h2><p>Границы групп рассчитаны по цене единицы в денежных единицах источника.</p><div class="chart" id="prices"></div></section>
<section class="panel"><h2>Распределение сумм</h2><p>Квартили и медиана показывают типичный диапазон каждого канала.</p><div class="chart" id="amounts"></div></section>
</div>
<section class="panel inference"><h2>Проверка гипотез по полной выборке</h2><p>Фильтры меняют графики и карточки выше. Таблица содержит оценки по всем __N__ строкам. Для H3 единица наблюдения - календарный день. Уровень значимости 0,05.</p>
<table id="hypotheses"><thead><tr><th>Гипотеза</th><th>Оценка</th><th>Результат</th></tr></thead><tbody>__INFERENCE__</tbody></table></section>
<div class="notes">Расчеты приведены в ноутбуке 2.4. Денежная единица исходной выгрузки не подтверждена. <a href="https://www.kaggle.com/datasets/jasonzhang2020/florist-shop-dataset">Florist shop</a> и <a href="https://timor.tech/api/holiday">календарь Китая</a>.</div>
<script>__PLOTLY__</script>
<script>
const data=__DATA__;
const get=id=>document.getElementById(id);
const color={'Онлайн':'#407a68','Офлайн':'#be694f'};
const groups=['Онлайн','Офлайн'];
const fmt=(n,d=0)=>new Intl.NumberFormat('ru-RU',{maximumFractionDigits:d}).format(n);
const sum=(values)=>values.reduce((a,b)=>a+b,0);
function median(values){
  if(!values.length)return null;
  const a=values.slice().sort((x,y)=>x-y), i=Math.floor(a.length/2);
  return a.length%2?a[i]:(a[i-1]+a[i])/2;
}
const selection=[['region',1],['flower',2],['platform',3],['dtype',5]];
for(const [id,index] of selection){
  const values=Array.from(new Set(data.map(r=>r[index]))).sort((a,b)=>a.localeCompare(b,'ru'));
  get(id).add(new Option('Все',''));
  if(id==='platform') get(id).add(new Option('Все онлайн-платформы','@online'));
  for(const name of values)get(id).add(new Option(name,name));
}
function bucket(rows, key){
  const result=new Map();
  for(const r of rows){
    const k=key(r);
    if(!result.has(k))result.set(k,[]);
    result.get(k).push(r);
  }
  return result;
}
const base={
  margin:{l:65,r:24,t:10,b:53},paper_bgcolor:'#fff',plot_bgcolor:'#fff',barmode:'group',
  font:{family:'Inter, system-ui, sans-serif',color:'#2d463d',size:11},
  legend:{orientation:'h',x:0,y:1.04},xaxis:{gridcolor:'#e4eee6',automargin:true},
  yaxis:{gridcolor:'#e4eee6',automargin:true}
};
function plot(el,traces, extra={}){
  Plotly.react(get(el),traces,{...base,...extra},{responsive:true,displaylogo:false,displayModeBar:false});
}
function cols(rows,key,categories, metric, axisTitle, horizontal=false){
  return groups.map(ch=>{
    const by=bucket(rows.filter(r=>r[4]===ch),key);
    const numbers=categories.map(k=>metric(by.get(k)||[],ch));
    return {type:'bar',name:ch,orientation:horizontal?'h':'v',
      x:horizontal?numbers:categories,y:horizontal?categories:numbers,
      marker:{color:color[ch]},hovertemplate:horizontal?
      '%{y}<br>%{x:.2f} '+axisTitle+'<extra>%{fullData.name}</extra>':
      '%{x}<br>%{y:.2f} '+axisTitle+'<extra>%{fullData.name}</extra>'};
  });
}
function render(){
  const start=get('start').value,end=get('end').value;
  const rows=data.filter(r=>(!start||r[0]>=start)&&(!end||r[0]<=end)&&selection.every(([id,i])=>{
    const value=get(id).value;
    return !value||(value==='@online'?r[4]==='Онлайн':r[i]===value);
  }));
  get('status').textContent=rows.length?'':(start>end?'Дата начала должна быть раньше даты окончания.':'Для выбранных условий нет записей.');
  get('rows').textContent=fmt(rows.length);
  const online=rows.filter(r=>r[4]==='Онлайн'),offline=rows.filter(r=>r[4]==='Офлайн');
  get('share').textContent=rows.length?fmt(100*online.length/rows.length,1)+' %':'—';
  for(const [id,part] of [['medianOnline',online],['medianOffline',offline]]){
    const n=median(part.map(r=>r[6]));
    get(id).textContent=n===null?'—':fmt(n,2);
  }
  const month=r=>r[0].slice(0,7);
  const months=Array.from(new Set(rows.map(month))).sort();
  const monthly=cols(rows,month,months,r=>r.length,'строк');
  plot('months',monthly.map(t=>({...t,type:'scatter',mode:'lines+markers',line:{color:t.marker.color,width:2.5}})),{xaxis:{type:'category',automargin:true},yaxis:{title:'Строки',rangemode:'tozero'}});
  const flowers=Array.from(bucket(rows,r=>r[2]).entries()).sort((a,b)=>a[1].length-b[1].length).map(e=>e[0]);
  const denominators={'Онлайн':sum(online.map(r=>r[7])),'Офлайн':sum(offline.map(r=>r[7]))};
  plot('flowers',cols(rows,r=>r[2],flowers,(r,ch)=>denominators[ch]?100*sum(r.map(a=>a[7]))/denominators[ch]:null,'%',true),{xaxis:{title:'Доля, %',rangemode:'tozero'},yaxis:{automargin:true}});
  const reg=Array.from(bucket(rows,r=>r[1]).entries()).sort((a,b)=>b[1].length-a[1].length).slice(0,10).reverse().map(e=>e[0]);
  plot('regions',cols(rows,r=>r[1],reg,r=>r.length,'строк',true),{xaxis:{title:'Строки',rangemode:'tozero'},yaxis:{automargin:true}});
  const days=['Обычный рабочий','Обычный выходной','Праздник','Рабочий перенос'];
  plot('days',cols(rows,r=>r[5],days,r=>r.length,'строк',true),{xaxis:{title:'Строки',rangemode:'tozero'},yaxis:{automargin:true}});
  const p=Array.from(bucket(rows,r=>r[3]).entries()).sort((a,b)=>median(a[1].map(r=>r[6]))-median(b[1].map(r=>r[6])));
  plot('platforms',[{type:'bar',orientation:'h',y:p.map(x=>x[0]),x:p.map(x=>median(x[1].map(r=>r[6]))),customdata:p.map(x=>x[1].length),
    marker:{color:p.map(x=>color[x[1][0][4]])},hovertemplate:'%{y}<br>Медиана %{x:.2f}<br>Строки %{customdata}<extra></extra>'}],{xaxis:{title:'Сумма строки, д.е.'},yaxis:{automargin:true}});
  const prices=['До 3','3–7','7–15','Свыше 15'];
  plot('prices',cols(rows,r=>r[8],prices,r=>r.length,'строк'),{xaxis:{title:'Цена единицы',type:'category'},yaxis:{title:'Строки',rangemode:'tozero'}});
  plot('amounts',groups.map(ch=>({type:'box',name:ch,y:rows.filter(r=>r[4]===ch).map(r=>r[6]),boxpoints:false,marker:{color:color[ch]}})),{yaxis:{type:'log',title:'Сумма, д.е.'},showlegend:false});
}
for(const id of ['start','end',...selection.map(x=>x[0])])get(id).addEventListener('change',render);
get('reset').addEventListener('click',()=>{get('start').value='2024-01-01';get('end').value='2025-05-31';for(const [id] of selection)get(id).value='';render();});
render();
</script></body></html>"""
html=html.replace('__N__',format(len(frame),',').replace(',',' ')).replace('__INFERENCE__',inference)
(root/'Дашборд_цветы.html').write_text(html.replace('__PLOTLY__',get_plotlyjs()).replace('__DATA__',data.replace('</','<\\/')),encoding='utf-8')
