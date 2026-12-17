from pathlib import Path
from time import perf_counter
import hashlib
import json
import platform
import sqlite3
import zipfile

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data' / 'raw'
PREPARED = ROOT / 'data' / 'prepared'
DB = PREPARED / 'flowers.sqlite'
SEED = 42
SOURCE = 'https://www.kaggle.com/datasets/jasonzhang2020/florist-shop-dataset'
FILES = {
    'sales': 'data_sales_records.json',
    'shops': 'data_shops.json',
    'flowers': 'data_flower_varieties.json',
    'prices': 'data_price_history.json',
    'inventory': 'data_inventory.json',
    'guides': 'data_care_guides.json',
}
CHANNELS = {
    '线下门店': 'Офлайн-магазин',
    '微信小程序': 'WeChat',
    '美团': 'Meituan',
    '饿了么': 'Ele.me',
    '抖音': 'Douyin',
}
FLOWERS = {
    '红玫瑰': 'Красная роза', '粉玫瑰': 'Розовая роза',
    '白玫瑰': 'Белая роза', '百合': 'Лилия', '康乃馨': 'Гвоздика',
    '向日葵': 'Подсолнечник', '满天星': 'Гипсофила',
    '洋桔梗': 'Эустома', '绣球花': 'Гортензия', '芍药': 'Пион',
    '郁金香': 'Тюльпан', '雏菊': 'Маргаритка',
}
NUMERIC = ['log_quantity', 'month_sin', 'month_cos', 'weekday', 'day_index']
CATEGORICAL = ['flower_name', 'province', 'channel_group']
FEATURES = NUMERIC + CATEGORICAL


def result_dir(stage):
    path = ROOT / f'results_{stage}'
    path.mkdir(parents=True, exist_ok=True)
    return path


def import_archive(archive=None):
    RAW.mkdir(parents=True, exist_ok=True)
    candidates = [Path(archive)] if archive else list(ROOT.glob('*.zip'))
    if not all((RAW / f).exists() for f in FILES.values()):
        for path in candidates:
            if not path.is_file() or not zipfile.is_zipfile(path):
                continue
            with zipfile.ZipFile(path) as bundle:
                names = {Path(n).name: n for n in bundle.namelist()}
                if set(FILES.values()).issubset(names):
                    for filename in FILES.values():
                        (RAW / filename).write_bytes(bundle.read(names[filename]))
                    break
    missing = [f for f in FILES.values() if not (RAW / f).exists()]
    if missing:
        raise FileNotFoundError(
            'Добавьте ZIP Florist shop рядом с ноутбуками или распакуйте JSON в '
            f'{RAW}. Недостающие файлы: {missing}. Источник: {SOURCE}'
        )
    return load_raw()


def load_raw():
    tables = {name: pd.read_json(RAW / filename) for name, filename in FILES.items()}
    required = {
        'sales': ['id', 'shop_id', 'flower_id', 'quantity', 'unit_price',
                  'total_amount', 'sale_date', 'sale_time', 'flower_name',
                  'province', 'city', 'channel'],
        'shops': ['id', 'name', 'province', 'city', 'rating', 'delivery_fee', 'created_at'],
        'flowers': ['id', 'name', 'category', 'base_price', 'min_price', 'max_price'],
        'prices': ['flower_name', 'date', 'avg_price', 'min_price', 'max_price'],
        'inventory': ['id'],
        'guides': ['id', 'flower_name', 'category', 'water_frequency',
                   'light_requirement', 'care_tips', 'common_problems'],
    }
    for name, columns in required.items():
        missing = sorted(set(columns) - set(tables[name].columns))
        if missing:
            raise ValueError(f'{FILES[name]}: изменился формат, нет полей {missing}')
    return tables


def source_signature():
    digest = hashlib.sha256()
    for filename in sorted(FILES.values()):
        digest.update(filename.encode())
        digest.update((RAW / filename).read_bytes())
    return digest.hexdigest()


def profile(tables):
    return pd.DataFrame([
        {'набор': name, 'строк': len(df), 'столбцов': len(df.columns),
         'пропусков': int(df.isna().sum().sum()),
         'повторов id': int(df['id'].duplicated().sum()) if 'id' in df else None}
        for name, df in tables.items()
    ])


def clean(tables):
    sales = tables['sales'].copy()
    for col in ['id', 'shop_id', 'flower_id', 'quantity', 'unit_price', 'total_amount']:
        sales[col] = pd.to_numeric(sales[col], errors='coerce')
    sales['sale_date'] = pd.to_datetime(sales['sale_date'], errors='coerce')
    sales['sale_time'] = pd.to_datetime(sales['sale_time'], errors='coerce')
    for col in ['flower_name', 'province', 'city', 'channel']:
        sales[col] = sales[col].astype('string').str.strip().replace('', pd.NA)
    checks = pd.DataFrame(index=sales.index)
    required = ['id', 'shop_id', 'flower_id', 'quantity', 'unit_price',
                'total_amount', 'sale_date', 'sale_time', 'flower_name',
                'province', 'city', 'channel']
    checks['missing_required'] = sales[required].isna().any(axis=1)
    nums = sales[['quantity', 'unit_price', 'total_amount']]
    checks['nonpositive_or_infinite'] = ~(np.isfinite(nums).all(axis=1) & nums.gt(0).all(axis=1))
    checks['invalid_ids'] = ~sales[['id', 'shop_id', 'flower_id']].apply(
        lambda s: np.isfinite(s) & s.gt(0) & s.mod(1).eq(0)
    ).all(axis=1)
    checks['quantity_not_integer'] = sales['quantity'].mod(1).ne(0)
    checks['amount_mismatch'] = (
        sales['quantity'] * sales['unit_price'] - sales['total_amount']
    ).abs().gt(.011)
    checks['unknown_channel'] = ~sales['channel'].isin(CHANNELS)
    checks['missing_shop'] = ~sales['shop_id'].isin(tables['shops']['id'])
    checks['missing_flower'] = ~sales['flower_id'].isin(tables['flowers']['id'])
    flower_names = tables['flowers'].set_index('id')['name']
    if not flower_names.index.is_unique:
        raise ValueError('В справочнике цветов повторяются id.')
    checks['flower_name_mismatch'] = sales['flower_name'].ne(sales['flower_id'].map(flower_names)).fillna(True)
    checks['date_mismatch'] = sales['sale_time'].dt.normalize().ne(sales['sale_date'])
    bad = checks.any(axis=1)
    rejected = sales.loc[bad].join(checks.add_prefix('reason_'))
    sales = sales.loc[~bad].copy()
    duplicates = sales.duplicated('id', keep=False)
    if duplicates.any():
        distinct = sales.loc[duplicates].drop_duplicates()
        if distinct['id'].duplicated().any():
            raise ValueError('Один id относится к разным продажам. Нужна ручная проверка.')
        sales = sales.drop_duplicates('id')
    if sales.empty:
        raise ValueError('После проверок не осталось продаж.')
    for col in ['id', 'shop_id', 'flower_id', 'quantity']:
        sales[col] = sales[col].astype('int64')
    sales['channel_name'] = sales['channel'].map(CHANNELS)
    sales['channel_group'] = np.where(sales['channel'].eq('线下门店'), 'Офлайн', 'Онлайн')
    sales['flower_label'] = sales['flower_name'].map(FLOWERS).fillna(sales['flower_name'])
    return sales, rejected, checks.sum().rename('строк').to_frame()


def merge_tables(sales, tables, method='merge'):
    shops = tables['shops'][['id', 'name', 'rating', 'delivery_fee', 'created_at']].rename(
        columns={'id': 'shop_id', 'name': 'shop_name', 'created_at': 'shop_created_at'}
    )
    flowers = tables['flowers'][['id', 'category']].rename(columns={'id': 'flower_id'})
    prices = tables['prices'][['flower_name', 'date', 'avg_price', 'min_price', 'max_price']].copy()
    prices['sale_date'] = pd.to_datetime(prices.pop('date'), errors='raise')
    for frame, keys in [(shops, ['shop_id']), (flowers, ['flower_id']),
                        (prices, ['flower_name', 'sale_date'])]:
        if frame.duplicated(keys).any():
            raise ValueError(f'Неуникальный справочник: {keys}')
    if method == 'merge':
        mart = sales.merge(shops, on='shop_id', how='left', validate='many_to_one')
        mart = mart.merge(flowers, on='flower_id', how='left', validate='many_to_one')
        mart = mart.merge(prices, on=['flower_name', 'sale_date'], how='left', validate='many_to_one')
    else:
        mart = sales.join(shops.set_index('shop_id'), on='shop_id', validate='many_to_one')
        mart = mart.join(flowers.set_index('flower_id'), on='flower_id', validate='many_to_one')
        mart = mart.join(prices.set_index(['flower_name', 'sale_date']),
                         on=['flower_name', 'sale_date'], validate='many_to_one')
    mart = mart.sort_values('id').reset_index(drop=True)
    assert len(mart) == len(sales) and mart['id'].is_unique
    assert mart[['shop_name', 'category']].notna().all().all()
    created = pd.to_datetime(mart['shop_created_at'], errors='coerce')
    mart['before_shop_created'] = mart['sale_time'].lt(created)
    mart['missing_price_reference'] = mart['avg_price'].isna()
    return mart


def prepare_features(mart, method='vectorized'):
    frame = mart.copy()
    dates = pd.to_datetime(frame['sale_date'], errors='raise')
    frame['month'] = dates.dt.month
    frame['weekday'] = dates.dt.weekday
    frame['day_index'] = (dates - pd.Timestamp('2024-01-01')).dt.days
    frame['log_quantity'] = np.log(frame['quantity'])
    if method == 'vectorized':
        frame['month_sin'] = np.sin(2 * np.pi * frame['month'] / 12)
        frame['month_cos'] = np.cos(2 * np.pi * frame['month'] / 12)
    else:
        frame['month_sin'] = frame['month'].apply(lambda x: np.sin(2 * np.pi * x / 12))
        frame['month_cos'] = frame['month'].apply(lambda x: np.cos(2 * np.pi * x / 12))
    return frame


def text_analysis(guides):
    docs = guides[['id', 'flower_name', 'category', 'water_frequency', 'light_requirement']].copy()
    docs['text'] = guides.apply(lambda r: '。'.join(
        [str(r['water_frequency']), str(r['light_requirement'])]
        + list(r['care_tips']) + list(r['common_problems'])
    ), axis=1)
    docs['characters'] = docs['text'].str.len()
    docs['tips_count'] = guides['care_tips'].map(len)
    docs['problems_count'] = guides['common_problems'].map(len)
    for topic, pattern in {'water': '水', 'light': '光', 'storage': '水果|乙烯|温度'}.items():
        docs[topic] = docs['text'].str.contains(pattern, regex=True)
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 3), max_features=500)
    matrix = vectorizer.fit_transform(docs['text'])
    terms = pd.DataFrame({'term': vectorizer.get_feature_names_out(),
                          'mean_tfidf': np.asarray(matrix.mean(axis=0)).ravel()})
    return docs, matrix, terms.sort_values('mean_tfidf', ascending=False)


def storage_frames(tables, mart):
    clean_sales = mart[['id', 'shop_id', 'flower_id', 'sale_date', 'quantity',
                        'unit_price', 'total_amount', 'channel_group', 'channel_name']].copy()
    clean_sales['sale_date'] = clean_sales['sale_date'].dt.strftime('%Y-%m-%d')
    return {
        'shops': tables['shops'][['id', 'name', 'province', 'city', 'rating', 'delivery_fee']].copy(),
        'flowers': tables['flowers'][['id', 'name', 'category', 'base_price', 'min_price', 'max_price']].copy(),
        'sales': clean_sales,
    }


def write_database(frames):
    PREPARED.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB)
    connection.execute('PRAGMA foreign_keys = ON')
    with connection:
        connection.execute('CREATE TABLE IF NOT EXISTS shops (id INTEGER PRIMARY KEY, name TEXT NOT NULL, province TEXT, city TEXT, rating REAL, delivery_fee REAL)')
        connection.execute('CREATE TABLE IF NOT EXISTS flowers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT, base_price REAL, min_price REAL, max_price REAL)')
        connection.execute('CREATE TABLE IF NOT EXISTS sales (id INTEGER PRIMARY KEY, shop_id INTEGER NOT NULL REFERENCES shops(id), flower_id INTEGER NOT NULL REFERENCES flowers(id), sale_date TEXT NOT NULL, quantity INTEGER NOT NULL CHECK(quantity>0), unit_price REAL NOT NULL CHECK(unit_price>0), total_amount REAL NOT NULL CHECK(total_amount>0), channel_group TEXT CHECK(channel_group IN (\'Онлайн\',\'Офлайн\')), channel_name TEXT)')
        for name, frame in frames.items():
            cols = list(frame.columns)
            assignments = ', '.join(f'{c}=excluded.{c}' for c in cols if c != 'id')
            sql = f'INSERT INTO {name} ({",".join(cols)}) VALUES ({",".join("?" for _ in cols)}) ON CONFLICT(id) DO UPDATE SET {assignments}'
            rows = frame.astype(object).where(frame.notna(), None).itertuples(index=False, name=None)
            connection.executemany(sql, rows)
        connection.execute('CREATE VIEW IF NOT EXISTS sales_mart AS SELECT s.*, f.name AS flower_name, f.category, p.province, p.city FROM sales s JOIN flowers f ON s.flower_id=f.id JOIN shops p ON s.shop_id=p.id')
    counts = {name: connection.execute(f'SELECT count(*) FROM {name}').fetchone()[0] for name in frames}
    assert not connection.execute('PRAGMA foreign_key_check').fetchall()
    connection.close()
    return counts


def save_prepared(tables, mart, rejected, audit, docs, matrix, terms):
    PREPARED.mkdir(parents=True, exist_ok=True)
    mart.to_csv(PREPARED / 'sales_mart.csv', index=False)
    docs.to_csv(PREPARED / 'guide_texts.csv', index=False)
    from scipy.sparse import save_npz
    save_npz(PREPARED / 'guide_tfidf.npz', matrix)
    terms.to_csv(PREPARED / 'guide_terms.csv', index=False)
    rejected.to_csv(PREPARED / 'rejected_sales.csv', index=False)
    audit.to_csv(PREPARED / 'quality_audit.csv')
    for name in ['prices', 'inventory']:
        tables[name].to_csv(PREPARED / f'{name}_snapshot.csv', index=False)
    signature = source_signature()
    (PREPARED / 'manifest.json').write_text(json.dumps({
        'source': SOURCE, 'signature': signature, 'rows': len(mart),
        'date_min': str(mart['sale_date'].min().date()),
        'date_max': str(mart['sale_date'].max().date()),
        'provenance': 'Не подтверждена автором как выгрузка реальных транзакций',
        'external_xml': False, 'external_observation_json_api': False,
        'independent_text_corpus': False,
    }, ensure_ascii=False, indent=2))


def load_mart():
    path = PREPARED / 'sales_mart.csv'
    if not path.exists():
        raise FileNotFoundError('Сначала выполните ноутбук Вахрушева_2.3_Подготовка.ipynb.')
    manifest = json.loads((PREPARED / 'manifest.json').read_text())
    if source_signature() != manifest['signature']:
        raise ValueError('Исходные файлы изменились. Повторите этап 2.3.')
    frame = pd.read_csv(path, parse_dates=['sale_date', 'sale_time'])
    return prepare_features(frame)


def channel_summary(frame, by='channel_group'):
    return frame.groupby(by, observed=True).agg(
        rows=('id', 'size'), units=('quantity', 'sum'), amount=('total_amount', 'sum'),
        mean_amount=('total_amount', 'mean'), median_amount=('total_amount', 'median'),
        mean_unit_price=('unit_price', 'mean')
    )


def make_model(kind, alpha=1., leaf=5, include_channel=True):
    if kind == 'Медиана':
        return DummyRegressor(strategy='median')
    cats = [c for c in CATEGORICAL if include_channel or c != 'channel_group']
    preprocessing = ColumnTransformer([
        ('numeric', Pipeline([('fill', SimpleImputer(strategy='median')),
                              ('scale', StandardScaler())]), NUMERIC),
        ('category', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cats),
    ])
    regressor = Ridge(alpha=alpha) if kind == 'Ridge' else RandomForestRegressor(
        n_estimators=100, min_samples_leaf=leaf, max_depth=14,
        random_state=SEED, n_jobs=1,
    )
    return Pipeline([('prepare', preprocessing), ('model', TransformedTargetRegressor(
        regressor=regressor, func=np.log1p, inverse_func=np.expm1,
    ))])


def split_dates(frame):
    train = frame['sale_date'].lt('2025-01-01')
    valid = frame['sale_date'].ge('2025-01-01') & frame['sale_date'].lt('2025-03-01')
    test = frame['sale_date'].ge('2025-03-01')
    if min(train.sum(), valid.sum(), test.sum()) < 30:
        raise ValueError('Для зафиксированного временного разделения недостаточно данных.')
    assert frame.loc[train, 'sale_date'].max() < frame.loc[valid, 'sale_date'].min()
    assert frame.loc[valid, 'sale_date'].max() < frame.loc[test, 'sale_date'].min()
    return train, valid, test


def metrics(y, prediction):
    return {'MAE': mean_absolute_error(y, prediction),
            'RMSE': np.sqrt(mean_squared_error(y, prediction)),
            'R2': r2_score(y, prediction)}


def tune_models(frame):
    train, valid, test = split_dates(frame)
    candidates = [('Медиана', {}), ('Ridge', {'alpha': .1}),
                  ('Ridge', {'alpha': 10.}), ('Лес', {'leaf': 5}), ('Лес', {'leaf': 15})]
    rows = []
    with threadpool_limits(limits=1):
        for kind, params in candidates:
            model = make_model(kind, **params).fit(frame.loc[train, FEATURES], frame.loc[train, 'total_amount'])
            prediction = model.predict(frame.loc[valid, FEATURES])
            rows.append({'model': kind, 'params': json.dumps(params),
                         **metrics(frame.loc[valid, 'total_amount'], prediction)})
    scores = pd.DataFrame(rows)
    chosen = scores.sort_values('MAE').drop_duplicates('model')
    return scores, chosen


def fit_final(frame, chosen):
    train, valid, test = split_dates(frame)
    development = train | valid
    rows, fitted, predictions = [], {}, []
    with threadpool_limits(limits=1):
        for row in chosen.itertuples():
            model = make_model(row.model, **json.loads(row.params))
            model.fit(frame.loc[development, FEATURES], frame.loc[development, 'total_amount'])
            pred = model.predict(frame.loc[test, FEATURES])
            rows.append({'model': row.model, **metrics(frame.loc[test, 'total_amount'], pred)})
            fitted[row.model] = model
            predictions.append(pd.DataFrame({'id': frame.loc[test, 'id'].to_numpy(),
                                              'actual': frame.loc[test, 'total_amount'].to_numpy(),
                                              'prediction': pred, 'model': row.model}))
    return pd.DataFrame(rows), fitted, pd.concat(predictions, ignore_index=True)


def measure(log, stage, method, function, nrows, repeats=3):
    with threadpool_limits(limits=1):
        function()
        for repeat in range(1, repeats + 1):
            start = perf_counter()
            result = function()
            log.append({'stage': stage, 'method': method, 'repeat': repeat,
                        'rows': nrows, 'seconds': perf_counter() - start})
    return result


def environment():
    import sklearn
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'pandas': pd.__version__, 'numpy': np.__version__, 'sklearn': sklearn.__version__,
            'signature': source_signature(), 'seed': SEED, 'threads': 1}
