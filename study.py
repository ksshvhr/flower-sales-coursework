from pathlib import Path
from contextlib import closing
from io import BytesIO
from time import perf_counter
from urllib.request import urlopen
from tempfile import NamedTemporaryFile, TemporaryDirectory
import hashlib
import json
import re
import sqlite3
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import flower_tools as ft

ROOT = Path(__file__).resolve().parent
EXT = ROOT / 'data' / 'external'
OUT = ROOT / 'results'
MART = ROOT / 'data' / 'prepared'
FIG = OUT / 'figures'
WB = 'https://api.worldbank.org/v2/country/CHN;JPN;KOR/indicator/FP.CPI.TOTL.ZG;NY.GDP.PCAP.KD.ZG;PA.NUS.FCRF?source=2&date=2019:2025&per_page=100'
HOL = 'https://timor.tech/api/holiday/year/{}/'
SOURCES = {'world_bank_wdi.xml': WB, **{f'holiday_{y}.json': HOL.format(y) for y in [2024, 2025]}}
PROVINCES = dict(zip('上海 云南 北京 吉林 四川 天津 安徽 山东 广东 江苏 江西 河南 浙江 湖北 湖南 福建 辽宁 重庆 陕西 黑龙江'.split(),
                     'Шанхай Юньнань Пекин Гирин Сычуань Тяньцзинь Аньхой Шаньдун Гуандун Цзянсу Цзянси Хэнань Чжэцзян Хубэй Хунань Фуцзянь Ляонин Чунцин Шэньси Хэйлунцзян'.split()))
CITY_CN = '''徐汇区 浦东新区 长宁区 静安区 黄浦区 丽江 大理 昆明 曲靖 玉溪 东城区 丰台区 朝阳区 海淀区 西城区 吉林市 四平 延边 通化 长春 宜宾 德阳 成都 泸州 绵阳 南开区 和平区 河东区 河西区 红桥区 合肥 淮南 芜湖 蚌埠 阜阳 临沂 济南 潍坊 烟台 青岛 东莞 佛山 广州 深圳 珠海 南京 南通 常州 无锡 苏州 九江 南昌 景德镇 萍乡 赣州 南阳 开封 新乡 洛阳 郑州 嘉兴 宁波 杭州 温州 绍兴 宜昌 武汉 荆州 襄阳 黄石 岳阳 株洲 湘潭 衡阳 长沙 厦门 泉州 漳州 福州 莆田 大连 抚顺 本溪 沈阳 鞍山 九龙坡区 南岸区 江北区 沙坪坝区 渝中区 咸阳 宝鸡 汉中 渭南 西安 佳木斯 哈尔滨 大庆 牡丹江 齐齐哈尔'''
CITY_RU = '''Сюйхуэй Пудун Чаннин Цзинъань Хуанпу Лицзян Дали Куньмин Цюйцзин Юйси Дунчэн Фэнтай Чаоян Хайдянь Сичэн Гирин Сыпин Яньбянь Тунхуа Чанчунь Ибинь Дэян Чэнду Лучжоу Мяньян Нанькай Хэпин Хэдун Хэси Хунцяо Хэфэй Хуайнань Уху Бэнбу Фуян Линьи Цзинань Вэйфан Яньтай Циндао Дунгуань Фошань Гуанчжоу Шэньчжэнь Чжухай Нанкин Наньтун Чанчжоу Уси Сучжоу Цзюцзян Наньчан Цзиндэчжэнь Пинсян Ганьчжоу Наньян Кайфэн Синьсян Лоян Чжэнчжоу Цзясин Нинбо Ханчжоу Вэньчжоу Шаосин Ичан Ухань Цзинчжоу Сянъян Хуанши Юэян Чжучжоу Сянтань Хэнъян Чанша Сямынь Цюаньчжоу Чжанчжоу Фучжоу Путянь Далянь Фушунь Бэньси Шэньян Аньшань Цзюлунпо Наньань Цзянбэй Шапинба Юйчжун Сяньян Баоцзи Ханьчжун Вэйнань Сиань Цзямусы Харбин Дацин Муданьцзян Цицикар'''
assert len(CITY_CN.split()) == len(CITY_RU.split()) == 100
CITIES = dict(zip(CITY_CN.split(),CITY_RU.split()))
COUNTRIES = {'CHN':'Китай','JPN':'Япония','KOR':'Республика Корея'}
INDICATORS = {'FP.CPI.TOTL.ZG':'cpi_pct','NY.GDP.PCAP.KD.ZG':'gdp_pc_growth_pct','PA.NUS.FCRF':'fx_lcu_usd'}
WEEKDAYS = ['Понедельник','Вторник','Среда','Четверг','Пятница','Суббота','Воскресенье']
EVENTS = {'元旦':'Новый год','春节':'Праздник весны','清明节':'Цинмин','劳动节':'День труда','端午节':'Праздник драконьих лодок','中秋节':'Праздник середины осени','国庆节':'Национальный день'}
LUNAR_NEW_YEAR = set('除夕 初一 初二 初三 初四 初五 初六 初七 初八'.split())
HAN = re.compile(r'[\u3400-\u9fff\uf900-\ufaff]')

def output_dirs():
    for path in [OUT,MART,FIG,OUT/'tables']:
        path.mkdir(parents=True,exist_ok=True)

def mapped(series, dictionary, label):
    values = series.map(dictionary)
    if values.isna().any():
        raise ValueError(f'Дополните справочник: {label}, не сопоставлено {values.isna().sum()} значений.')
    return values

def strict_label(frame):
    for col in frame.select_dtypes(include=['object','string','category']):
        if frame[col].astype(str).str.contains(HAN).any():
            raise ValueError(f'В витрине остались иероглифы в поле {col}')
    return frame

def flower_groups(varieties):
    labels = {row.category: ft.FLOWERS[row.name] for row in varieties.itertuples()}
    labels.update({'玫瑰类': 'Розы', '菊类': 'Астровые'})
    return labels

def localize(tables, mart):
    f = mart.rename(columns={'flower_label':'flower','channel_group':'channel_type','channel_name':'platform'}).copy()
    f['region'] = mapped(f['province'],PROVINCES,'регион')
    f['locality'] = mapped(f['city'],CITIES,'город или район')
    f['shop'] = 'Магазин №' + f['shop_id'].astype(str)
    f['product_group'] = mapped(f['category'],flower_groups(tables['flowers']),'категория цветов')
    f['platform'] = f['platform'].replace({'WeChat':'WeChat — мини-приложение'})
    f['country'] = 'CHN'
    f['year'] = f['sale_date'].dt.year
    f['month'] = f['sale_date'].dt.to_period('M').astype(str)
    f['weekday_no'] = f['sale_date'].dt.dayofweek
    f['weekday_name'] = f['weekday_no'].map(dict(enumerate(WEEKDAYS)))
    f['hour'] = f['sale_time'].dt.hour
    f['time_band'] = pd.cut(f['hour'],[-1,5,11,17,23],labels=['Ночь','Утро','День','Вечер'])
    f['quantity_band'] = pd.cut(f['quantity'],[0,10,30,100,np.inf],labels=['1–10','11–30','31–100','Свыше 100'])
    f['price_band'] = pd.cut(f['unit_price'],[0,3,7,15,np.inf],labels=['До 3','3–7','7–15','Свыше 15'])
    f['online'] = f['channel_type'].eq('Онлайн').astype(int)
    f['log_qty'] = np.log(f['quantity'])
    f['log_value'] = np.log(f['total_amount'])
    f['log_price'] = np.log(f['unit_price'])
    f['month_sin'] = np.sin(2*np.pi*f['sale_date'].dt.month/12)
    f['month_cos'] = np.cos(2*np.pi*f['sale_date'].dt.month/12)
    f['day_index'] = (f['sale_date'] - pd.Timestamp('2024-01-01')).dt.days
    f['geo_status'] = np.where(f['before_shop_created'],'До открытия магазина','В период работы магазина')
    return strict_label(f.drop(columns=['flower_name','channel','province','city','shop_name','category','day','weekday'],errors='ignore'))

def read_world_bank(path=EXT/'world_bank_wdi.xml', method='tree'):
    prefix = '{http://www.worldbank.org}'
    def unpack(node):
        return {'country':node.findtext(prefix+'countryiso3code'), 'year':int(node.findtext(prefix+'date')),
                'indicator':node.find(prefix+'indicator').get('id'), 'value':node.findtext(prefix+'value')}
    if method == 'tree':
        root = ET.parse(path).getroot()
        header = dict(root.attrib)
        rows = [unpack(node) for node in root.findall(prefix+'data')]
    elif method == 'iter':
        events = ET.iterparse(path,events=['start','end'])
        _, root = next(events)
        header = dict(root.attrib)
        rows = []
        for event, node in events:
            if event == 'end' and node is not root and node.tag == prefix+'data':
                rows.append(unpack(node))
                node.clear()
                root.remove(node)
    else:
        raise ValueError('Неизвестный способ чтения XML')
    if int(header.get('pages','1')) != 1 or len(rows) != int(header.get('total','0')):
        raise ValueError('XML должен содержать полный одностраничный ответ')
    raw = pd.DataFrame(rows)
    raw['value'] = pd.to_numeric(raw['value'],errors='coerce')
    raw['country_name'] = mapped(raw['country'],COUNTRIES,'страна')
    raw['metric'] = mapped(raw['indicator'],INDICATORS,'показатель WDI')
    raw['period_group'] = np.select([raw.year.lt(2020),raw.year.le(2022)],['До 2020','2020–2022'],default='2023–2025')
    if raw.duplicated(['country','year','metric']).any():
        raise ValueError('Дубли XML по стране, году и показателю.')
    wide = raw.pivot(index=['country','country_name','year','period_group'],columns='metric',values='value').reset_index().rename_axis(columns=None)
    return raw, wide

def read_holidays():
    records = []
    for year in [2024,2025]:
        body = json.loads((EXT/f'holiday_{year}.json').read_text(encoding='utf-8'))
        if body['code'] != 0:
            raise ValueError(f'Ошибка API за {year}')
        for key,row in body['holiday'].items():
            if row['date'] != f'{year}-{key}':
                raise ValueError(f'Несогласованная дата календаря: {key}')
            name = row.get('target',row['name'])
            event = 'Праздник весны' if name in LUNAR_NEW_YEAR else EVENTS[name]
            records.append(dict(sale_date=pd.Timestamp(row['date']), event=event,
                                dtype='Праздник' if row['holiday'] else 'Рабочий перенос',
                                wage_multiplier=row['wage'], after_shift=row.get('after'),
                                api_rest=row.get('rest',np.nan)))
    special = pd.DataFrame(records)
    assert special.sale_date.is_unique
    dates = pd.DataFrame({'sale_date':pd.date_range('2024-01-01','2025-12-31')})
    calendar = dates.merge(special,on='sale_date',how='left',validate='one_to_one')
    calendar['weekday'] = calendar.sale_date.dt.dayofweek
    weekend = calendar.weekday.ge(5)
    calendar['day_type'] = calendar.pop('dtype').fillna(pd.Series(np.where(weekend,'Обычный выходной','Обычный рабочий'),index=calendar.index))
    calendar['holiday'] = calendar.day_type.eq('Праздник')
    calendar['shifted_workday'] = calendar.day_type.eq('Рабочий перенос')
    calendar['event'] = calendar.event.fillna('Без праздника')
    calendar['weekday_name'] = calendar.weekday.map(dict(enumerate(WEEKDAYS)))
    calendar['calendar_month'] = calendar.sale_date.dt.month
    reference_days = special.loc[special.dtype.eq('Праздник'),'sale_date'].to_numpy()
    a = calendar.sale_date.to_numpy()[:,None]
    calendar['days_to_nearest_holiday'] = np.abs((a-reference_days)/np.timedelta64(1,'D')).min(axis=1).astype(int)
    calendar['holiday_window3'] = calendar.days_to_nearest_holiday.le(3)
    calendar['occasion'] = np.select([calendar.sale_date.dt.strftime('%m-%d').eq(day) for day in ['02-14','03-08','05-20']],
                                    ['14 февраля','8 Марта','20 мая'],default='Обычная дата')
    return strict_label(special),strict_label(calendar)

def make_mart(sales, calendar, wdi, method='merge'):
    dates = calendar.drop(columns=['weekday_name','weekday'])
    china = wdi.loc[wdi.country.eq('CHN')].drop(columns='country_name')
    if method == 'merge':
        result = sales.merge(dates,on='sale_date',how='left',validate='many_to_one')
        result = result.merge(china,on=['country','year'],how='left',validate='many_to_one')
    else:
        result = sales.join(dates.set_index('sale_date'),on='sale_date',validate='many_to_one')
        result = result.join(china.set_index(['country','year']),on=['country','year'],validate='many_to_one')
    if len(result)!=len(sales) or not result.id.is_unique:
        raise ValueError('Соединение изменило число наблюдений.')
    if result[['day_type','cpi_pct','gdp_pc_growth_pct','fx_lcu_usd']].isna().any().any():
        raise ValueError('Проверьте покрытие календаря и годовых рядов.')
    return strict_label(result.sort_values('id').reset_index(drop=True))

def signature():
    paths = sorted(list(ft.RAW.glob('*.json')) + [EXT / filename for filename in SOURCES] + [EXT/'market_texts.csv'])
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def export_table(df, name, directory=MART):
    strict_label(df).to_csv(directory/f'{name}.csv',index=False,encoding='utf-8-sig')

def documents(guides, sales, varieties=None):
    texts = pd.read_csv(EXT/'market_texts.csv',keep_default_na=False)
    texts['words'] = texts.text.str.findall(r'[А-Яа-яЁё]+').str.len()
    texts['chars'] = texts.text.str.len()
    texts['sentences'] = texts.text.str.count(r'[.!?]+(?=\s|$)')
    topics = {'Онлайн и доставка':r'онлайн|цифров|доставк|электрон|логист|платформ|стрим',
              'Праздничный спрос':r'праздни|сезон|весны|новый год',
              'Цена и ассортимент':r'цен[аыуе]|ассортимент|сорт|производ|выручк',
              'Оптовая инфраструктура':r'оптов|аукцион|экспорт|оптов'}
    for topic, pat in topics.items():
        texts[topic] = texts.text.str.contains(pat,case=False,regex=True)
    words = ['который','которая','этого','этот','среди','также','были','будут','можно','однако','после','более','через','между','чтобы']
    vectorizer = TfidfVectorizer(token_pattern=r'(?u)\b[а-яё]{3,}\b',ngram_range=(1,2),stop_words=words,max_features=240)
    matrix = vectorizer.fit_transform(texts.text)
    terms = pd.DataFrame({'term_id':np.arange(matrix.shape[1]),'term':vectorizer.get_feature_names_out(),'mean_weight':np.asarray(matrix.mean(axis=0)).ravel()})
    names = (varieties.set_index('name').id if varieties is not None else
             sales[['flower','flower_id']].drop_duplicates().set_index('flower').flower_id)
    labels = mapped(guides.flower_name,ft.FLOWERS,'текстовые карточки')
    guide_keys = mapped(guides.flower_name if varieties is not None else labels,names,'ключ карточки вида')
    guide_summary = pd.DataFrame({'flower_id':guide_keys,'flower':labels,
                                  'tips_count':guides.care_tips.map(len),'problems_count':guides.common_problems.map(len),
                                  'source_chars':guides.care_tips.map(lambda x:sum(map(len,x)))})
    guide_summary['water_every_days'] = guides.water_frequency.str.extract(r'(\d+)')[0].fillna(1).astype(int)
    guide_summary[['life_min','life_max']] = guides.shelf_life.str.extract(r'(\d+)-(\d+)').astype(int)
    by_flower = sales.groupby(['flower_id','flower'],as_index=False).agg(units=('quantity','sum'),lines=('id','count'),value=('total_amount','sum'))
    by_flower = by_flower.merge(guide_summary.drop(columns='flower'),on='flower_id',validate='one_to_one')
    return strict_label(texts),matrix,terms.sort_values('mean_weight',ascending=False),guide_summary,by_flower

SCHEMA = '''
PRAGMA foreign_keys = ON;
CREATE TABLE flowers (flower_id INTEGER PRIMARY KEY, flower TEXT NOT NULL, product_group TEXT NOT NULL);
CREATE TABLE shops (shop_id INTEGER PRIMARY KEY, shop TEXT NOT NULL, region TEXT NOT NULL, locality TEXT NOT NULL, rating REAL, delivery_fee REAL);
CREATE TABLE calendar (sale_date TEXT PRIMARY KEY, day_type TEXT NOT NULL, event TEXT NOT NULL, holiday INTEGER NOT NULL, shifted_workday INTEGER NOT NULL, days_to_nearest_holiday INTEGER NOT NULL, holiday_window3 INTEGER NOT NULL, occasion TEXT NOT NULL);
CREATE TABLE yearly_context (country TEXT, year INTEGER, country_name TEXT, period_group TEXT, cpi_pct REAL, gdp_pc_growth_pct REAL, fx_lcu_usd REAL, PRIMARY KEY(country,year));
CREATE TABLE sales (id INTEGER PRIMARY KEY, shop_id INTEGER NOT NULL REFERENCES shops(shop_id), flower_id INTEGER NOT NULL REFERENCES flowers(flower_id), sale_date TEXT NOT NULL REFERENCES calendar(sale_date), sale_time TEXT NOT NULL, country TEXT NOT NULL, year INTEGER NOT NULL, channel_type TEXT NOT NULL CHECK(channel_type IN ('Онлайн','Офлайн')), platform TEXT NOT NULL, quantity INTEGER NOT NULL CHECK(quantity>0), unit_price REAL NOT NULL CHECK(unit_price>0), total_amount REAL NOT NULL CHECK(total_amount>0), FOREIGN KEY(country,year) REFERENCES yearly_context(country,year));
CREATE TABLE price_history (sale_date TEXT NOT NULL REFERENCES calendar(sale_date), flower_id INTEGER NOT NULL REFERENCES flowers(flower_id), avg_price REAL, min_price REAL, max_price REAL, price_change REAL, PRIMARY KEY(sale_date,flower_id));
CREATE TABLE shop_inventory (id INTEGER PRIMARY KEY, shop_id INTEGER NOT NULL REFERENCES shops(shop_id), flower_id INTEGER NOT NULL REFERENCES flowers(flower_id), stock_quantity INTEGER, price REAL, last_updated TEXT, low_stock_alert INTEGER);
CREATE TABLE articles (doc_id TEXT PRIMARY KEY, publisher TEXT NOT NULL, region TEXT NOT NULL, angle TEXT NOT NULL, title TEXT NOT NULL, date TEXT NOT NULL, url TEXT NOT NULL, text TEXT NOT NULL, words INTEGER, chars INTEGER, sentences INTEGER);
CREATE TABLE article_topics (doc_id TEXT REFERENCES articles(doc_id), topic TEXT, PRIMARY KEY(doc_id,topic));
CREATE TABLE guides (flower_id INTEGER PRIMARY KEY REFERENCES flowers(flower_id), tips_count INTEGER, problems_count INTEGER, source_chars INTEGER, water_every_days INTEGER, life_min INTEGER, life_max INTEGER);
CREATE TABLE tfidf_terms (term_id INTEGER PRIMARY KEY, term TEXT NOT NULL UNIQUE, mean_weight REAL NOT NULL);
CREATE TABLE article_weights (doc_id TEXT NOT NULL REFERENCES articles(doc_id), term_id INTEGER NOT NULL REFERENCES tfidf_terms(term_id), weight REAL NOT NULL CHECK(weight>0), PRIMARY KEY(doc_id,term_id));
CREATE INDEX sales_date ON sales(sale_date);
CREATE INDEX sales_shop ON sales(shop_id);
CREATE INDEX sales_flower ON sales(flower_id);
CREATE INDEX sales_channel ON sales(channel_type,platform);
CREATE VIEW v_sales AS
SELECT s.*, f.flower, f.product_group, p.shop,p.region,p.locality, c.day_type,c.event,c.holiday, c.occasion,
       w.cpi_pct,w.gdp_pc_growth_pct,w.fx_lcu_usd, r.avg_price AS reference_price
FROM sales s JOIN flowers f USING(flower_id) JOIN shops p USING(shop_id)
JOIN calendar c USING(sale_date) JOIN yearly_context w USING(country,year)
LEFT JOIN price_history r USING(sale_date,flower_id);
CREATE VIEW v_month_channel AS
SELECT substr(sale_date,1,7) AS month, channel_type, count(*) AS lines,
       sum(quantity) AS units, sum(total_amount) AS amount
FROM v_sales GROUP BY 1,2;
'''

def storage_frames(tables, sales, calendar, wdi, texts, guides):
    varieties = tables['flowers']
    flowers = pd.DataFrame({'flower_id':varieties.id, 'flower':mapped(varieties.name,ft.FLOWERS,'вид'),
                            'product_group':mapped(varieties.category,flower_groups(varieties),'группа')})
    shops = tables['shops'].rename(columns={'id':'shop_id'}).copy()
    shops['shop'] = 'Магазин №'+shops.shop_id.astype(str)
    shops['region'] = mapped(shops.province,PROVINCES,'магазин / регион')
    shops['locality'] = mapped(shops.city,CITIES,'магазин / город')
    flower_ids = tables['flowers'].set_index('name').id
    prices = tables['prices'].rename(columns={'date':'sale_date'}).copy()
    prices['flower_id'] = mapped(prices.flower_name,flower_ids,'история цен')
    inventory = tables['inventory'].copy()
    inventory['flower_id'] = mapped(inventory.flower_name,flower_ids,'остатки')
    metadata = ['doc_id','publisher','region','angle','title','date','url','text','words','chars','sentences']
    tags = texts.drop(columns=metadata).assign(doc_id=texts.doc_id).melt(id_vars='doc_id',var_name='topic',value_name='assigned')
    return {
        'flowers':flowers, 'shops':shops[['shop_id','shop','region','locality','rating','delivery_fee']],
        'calendar':calendar[['sale_date','day_type','event','holiday','shifted_workday','days_to_nearest_holiday','holiday_window3','occasion']],
        'yearly_context':wdi,
        'sales':sales[['id','shop_id','flower_id','sale_date','sale_time','country','year','channel_type','platform','quantity','unit_price','total_amount']],
        'price_history':prices[['sale_date','flower_id','avg_price','min_price','max_price','price_change']],
        'shop_inventory':inventory[['id','shop_id','flower_id','stock_quantity','price','last_updated','low_stock_alert']],
        'articles':texts[metadata], 'article_topics':tags.loc[tags.assigned,['doc_id','topic']],
        'guides':guides.drop(columns='flower')}

def sql_values(frame):
    values = frame.copy()
    for col in values.select_dtypes(include='datetime'):
        fmt = '%Y-%m-%d' if col == 'sale_date' else '%Y-%m-%dT%H:%M:%S'
        values[col] = values[col].dt.strftime(fmt)
    for col in values.select_dtypes(include='bool'):
        values[col] = values[col].astype('int64')
    return values


def verify_db(con, frames):
    """Compare every stored value with its input by the declared SQL primary key."""
    audit = []
    for table, frame in frames.items():
        schema = con.execute(f'PRAGMA table_info("{table}")').fetchall()
        keys = [field[1] for field in sorted(schema, key=lambda x:x[5]) if field[5]]
        if not keys or set(frame.columns) != {field[1] for field in schema}:
            raise ValueError(f'Некорректная схема таблицы {table}')
        expected = sql_values(frame).sort_values(keys).reset_index(drop=True)
        actual = pd.read_sql_query(f'SELECT * FROM "{table}"', con)
        actual = actual[expected.columns].sort_values(keys).reset_index(drop=True)
        if actual.duplicated(keys).any():
            raise ValueError(f'Повтор ключа в {table}')
        for column in expected:
            pd.testing.assert_series_equal(expected[column].isna(),actual[column].isna())
            valid = expected[column].notna()
            left, right = expected.loc[valid,column], actual.loc[valid,column]
            if pd.api.types.is_float_dtype(left):
                np.testing.assert_allclose(left, right, rtol=0, atol=1e-10, err_msg=f'{table}.{column}')
            else:
                pd.testing.assert_series_equal(left,right,check_dtype=False,check_exact=True)
        audit.append({'table':table,'primary_key':', '.join(keys),'rows':len(actual),'columns':len(frame.columns)})
    if con.execute('PRAGMA integrity_check').fetchone()[0] != 'ok' or con.execute('PRAGMA foreign_key_check').fetchall():
        raise ValueError('Нарушена целостность SQLite')
    if con.execute('SELECT count(*) FROM v_sales').fetchone()[0] != len(frames['sales']):
        raise ValueError('Представление изменило число наблюдений')
    return pd.DataFrame(audit)


def write_db(frames, target=None):
    target = MART/'flowers.sqlite' if target is None else Path(target)
    with NamedTemporaryFile(dir=target.parent, suffix='.sqlite', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with closing(sqlite3.connect(temporary)) as con:
            con.executescript(SCHEMA)
            for table, frame in frames.items():
                sql_values(frame).to_sql(table,con,if_exists='append',index=False)
            audit = verify_db(con, frames)
        temporary.replace(target)
        return audit
    finally:
        temporary.unlink(missing_ok=True)

def save_analysis_data(tables, mart, calendar, wdi, texts, matrix, terms, guides, audit, rejected, raw_wdi, holiday_special, flower_text):
    output_dirs()
    sales = mart.copy()
    frames = storage_frames(tables,sales,calendar,wdi,texts,guides)
    sparse = matrix.tocoo()
    frames['tfidf_terms'] = terms.sort_values('term_id').reset_index(drop=True)
    frames['article_weights'] = pd.DataFrame({'doc_id':texts.doc_id.to_numpy()[sparse.row],
                                              'term_id':sparse.col,'weight':sparse.data})
    with TemporaryDirectory(dir=MART) as folder:
        staged = Path(folder)
        db_audit = write_db(frames, staged/'flowers.sqlite')
        exports = dict(sales_mart=sales,calendar=calendar,world_bank_long=raw_wdi,world_bank_wide=wdi,
                       calendar_api_dates=holiday_special,articles_annotated=texts,article_terms=terms,guides=guides,
                       flower_text_context=flower_text,quality_audit=audit.reset_index(),sqlite_audit=db_audit)
        for name, frame in exports.items():
            export_table(frame,name,staged)
        rejected.drop(columns=rejected.select_dtypes(include=['object','string']).columns).to_csv(staged/'rejected_sales_audit.csv',index=False)
        save_npz(staged/'article_tfidf.npz',matrix)
        manifest = {'hashes':signature(),'rows':len(sales),'currency':'Единицы источника',
                    'xml_join':'country + year','api_join':'sale_date',
                    'sales_mart_sha256':hashlib.sha256((staged/'sales_mart.csv').read_bytes()).hexdigest()}
        for product in sorted(staged.iterdir()):
            product.replace(MART/product.name)
        stamp = staged/'manifest.json'
        stamp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        stamp.replace(MART/stamp.name)
    return frames

def prepare_all():
    output_dirs()
    tables=ft.load_raw()
    sales,rejected,audit=ft.clean(tables)
    joined=ft.merge_tables(sales,tables)
    localized=localize(tables,joined)
    raw_wdi,wdi=read_world_bank()
    holiday_special,calendar=read_holidays()
    mart=make_mart(localized,calendar,wdi)
    texts,mat,terms,guides,flower_text=documents(tables['guides'],mart,tables['flowers'])
    return save_analysis_data(tables,mart,calendar,wdi,texts,mat,terms,guides,audit,rejected,raw_wdi,holiday_special,flower_text)

def read_mart():
    manifest = json.loads((MART/'manifest.json').read_text(encoding='utf-8'))
    if signature() != manifest['hashes']:
        raise ValueError('Исходные файлы изменились. Сначала выполните 2.3.')
    content = (MART/'sales_mart.csv').read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest.get('sales_mart_sha256'):
        raise ValueError('Контрольная сумма витрины не совпадает. Повторите этап 2.3.')
    return pd.read_csv(BytesIO(content),parse_dates=['sale_date','sale_time'])

def refresh():
    pending = {}
    for filename,url in SOURCES.items():
        with urlopen(url,timeout=25) as response:
            pending[filename] = response.read()
        if filename.endswith('.xml'):
            parsed = ET.fromstring(pending[filename])
            ns = {'wb':'http://www.worldbank.org'}
            if len(parsed.findall('wb:data',ns)) < 60 or parsed.get('pages') != '1':
                raise ValueError(f'Неполный ответ {filename}')
        else:
            body = json.loads(pending[filename])
            if body.get('code') != 0 or len(body.get('holiday',{})) < 25:
                raise ValueError(f'Неполный ответ {filename}')
    for filename,content in pending.items():
        staged = EXT/(filename+'.next')
        staged.write_bytes(content)
        staged.replace(EXT/filename)
