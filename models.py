import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
CATS = ['flower','region','channel_type','day_type']
NUM = ['log_qty','month_sin','month_cos','weekday_no','day_index','days_to_nearest_holiday']
BASE_CATS = ['flower','region']
BASE_NUM = ['log_qty','month_sin','month_cos','weekday_no','day_index']

def model(name, parameter=None, categories=CATS, numbers=NUM, transform=True):
    if name == 'Медиана':
        return DummyRegressor(strategy='median')
    pre=ColumnTransformer([('numbers',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),numbers),
                           ('categories',OneHotEncoder(handle_unknown='ignore',sparse_output=False),categories)])
    if name=='Ridge':
        algorithm=Ridge(alpha=1. if parameter is None else parameter)
    elif name=='Случайный лес':
        algorithm=RandomForestRegressor(n_estimators=90,min_samples_leaf=8 if parameter is None else parameter,max_depth=13,random_state=SEED,n_jobs=1)
    else:
        algorithm=HistGradientBoostingRegressor(max_iter=130,max_leaf_nodes=15 if parameter is None else parameter,
                                                l2_regularization=1.,random_state=SEED,early_stopping=False)
    if transform:
        algorithm=TransformedTargetRegressor(regressor=algorithm,func=np.log1p,inverse_func=np.expm1)
    return make_pipeline(pre,algorithm)

def metric(y,p):
    y=np.asarray(y)
    p=np.asarray(p)
    return {'MAE':mean_absolute_error(y,p),'RMSE':float(np.sqrt(mean_squared_error(y,p))),
            'R²':r2_score(y,p),'Медианная ошибка':median_absolute_error(y,p),
            'Смещение':float(np.mean(p-y))}

def date_parts(df):
    return [df.sale_date.lt('2025-01-01'),
            df.sale_date.between('2025-01-01','2025-02-28'),
            df.sale_date.ge('2025-03-01')]

def choose(df,train,valid):
    candidates={'Медиана':[None],'Ridge':[0.1,1.,10.],'Случайный лес':[5,15],'Градиентный бустинг':[15,31]}
    rows=[]
    with threadpool_limits(limits=1):
        for name, grid in candidates.items():
            for value in grid:
                estimator=model(name,value)
                estimator.fit(df.loc[train],df.loc[train,'total_amount'])
                p=estimator.predict(df.loc[valid])
                rows.append({'model':name,'parameter':value,**metric(df.loc[valid,'total_amount'],p)})
    scores=pd.DataFrame(rows)
    selected=scores.sort_values('MAE').drop_duplicates('model').reset_index(drop=True)
    return scores,selected

def fit(df, development, test, selected):
    results=[]
    forecasts=[]
    models={}
    with threadpool_limits(limits=1):
        for _, spec in selected.iterrows():
            name=spec['model']
            param=None if pd.isna(spec['parameter']) else spec['parameter']
            if name in ['Случайный лес','Градиентный бустинг']:
                param=int(param)
            estimator=model(name,param)
            estimator.fit(df.loc[development],df.loc[development,'total_amount'])
            pred=np.maximum(estimator.predict(df.loc[test]),0)
            results.append({'model':name,**metric(df.loc[test,'total_amount'],pred)})
            sample=df.loc[test,['id','sale_date','shop_id','channel_type','region','flower','quantity','total_amount']].copy()
            sample['model']=name
            sample['prediction']=pred
            sample['residual']=sample.prediction-sample.total_amount
            sample['abs_error']=sample.residual.abs()
            forecasts.append(sample)
            models[name]=estimator
    return pd.DataFrame(results).sort_values('MAE'),pd.concat(forecasts,ignore_index=True),models

def rolling_daily(daily):
    variables=['lag1','lag7','roll7','weekday_no','month_sin','month_cos','holiday','holiday_window3','shifted_workday']
    daily=daily.sort_values(['channel_type','sale_date']).copy()
    g=daily.groupby('channel_type')['lines']
    daily['lag1']=g.shift(1)
    daily['lag7']=g.shift(7)
    daily['roll7']=g.transform(lambda s:s.shift(1).rolling(7).mean())
    daily['weekday_no']=daily.sale_date.dt.dayofweek
    daily['month_sin']=np.sin(2*np.pi*daily.sale_date.dt.month/12)
    daily['month_cos']=np.cos(2*np.pi*daily.sale_date.dt.month/12)
    daily=daily.dropna(subset=['lag7'])
    out=[]
    for channel,series in daily.groupby('channel_type'):
        train=series.sale_date.lt('2025-03-01')
        test=~train
        for name, cols in [('Наивная модель: 7 дней назад',[]),('Ridge: лаги и календарь',variables),
                           ('Ridge: только лаги и день недели',variables[:4])]:
            if cols:
                m=make_pipeline(StandardScaler(),Ridge(alpha=3.))
                m.fit(series.loc[train,cols],series.loc[train,'lines'])
                pred=np.maximum(m.predict(series.loc[test,cols]),0)
            else:
                pred=series.loc[test,'lag7'].to_numpy()
            frame=series.loc[test,['sale_date','channel_type','lines']].copy()
            frame['model']=name
            frame['prediction']=pred
            out.append(frame)
    out=pd.concat(out,ignore_index=True)
    quality=pd.DataFrame([{'channel_type':channel,'model':name,**metric(part.lines,part.prediction)}
                          for (channel,name),part in out.groupby(['channel_type','model'])])
    return quality,out

def channel_effect(data):
    import statsmodels.formula.api as smf
    forms={'Без поправок':'log_value ~ online',
           'Товар, количество, регион, месяц':'log_value ~ online + log_qty + C(flower) + C(region) + C(month)',
           'Те же магазины, фиксированные эффекты':'log_value ~ online + log_qty + C(flower) + C(shop_id) + C(month)'}
    report=[]
    for name,formula in forms.items():
        d=data
        if 'C(shop_id)' in formula:
            ids=data.groupby('shop_id').online.nunique().loc[lambda s:s.eq(2)].index
            d=data.loc[data.shop_id.isin(ids)]
        with threadpool_limits(limits=1):
            result=smf.ols(formula,d).fit(cov_type='cluster',cov_kwds={'groups':d.shop_id})
        lo,hi=result.conf_int().loc['online']
        report.append({'specification':name,'rows':len(d),'shops':d.shop_id.nunique(),'difference_pct':100*np.expm1(result.params['online']),
                       'low_pct':100*np.expm1(lo),'high_pct':100*np.expm1(hi),'p_value':result.pvalues['online']})
    return pd.DataFrame(report)

def assortment_counts(df):
    varieties=sorted(df.flower.unique())
    pivot=df.pivot_table(index='shop_id',columns=['channel_type','flower'],values='quantity',aggfunc='sum',fill_value=0)
    cols=pd.MultiIndex.from_product([['Онлайн','Офлайн'],varieties],names=pivot.columns.names)
    values=pivot.reindex(columns=cols,fill_value=0).to_numpy().reshape(len(pivot),2,len(varieties))
    return varieties, values


def share_gap(counts):
    totals = counts.sum(axis=-1, keepdims=True)
    if np.any(totals == 0):
        raise ValueError('Для сравнения нужны проданные единицы в обоих каналах')
    shares = counts/totals
    return 100*(shares[...,0,:] - shares[...,1,:])


def assortment_effect(df, reps=1500):
    varieties, values = assortment_counts(df)
    actual = share_gap(values.sum(axis=0))
    rng=np.random.default_rng(SEED)
    gaps = np.empty((reps,len(varieties)))
    for start in range(0,reps,100):
        chunk = gaps[start:start+100]
        indices = rng.integers(0,len(values),size=(len(chunk),len(values)))
        chunk[:] = share_gap(values[indices].sum(axis=1))
    lower,upper=np.quantile(gaps,[.025,.975],axis=0)
    return pd.DataFrame({'flower':varieties,'gap_pp':actual,'low_pp':lower,'high_pp':upper}).sort_values('gap_pp')

def assortment_test(df):
    """Test equality of both channel compositions; each store is one cluster."""
    from statsmodels.stats.multitest import multipletests
    varieties, counts = assortment_counts(df)
    total = counts.sum(axis=0)
    gaps = share_gap(total)
    stores = len(counts)
    replicates = share_gap(total - counts)
    centered = replicates - replicates.mean(axis=0)
    covariance = (stores-1)/stores * centered.T @ centered
    df_test = len(varieties)-1
    if np.linalg.matrix_rank(covariance) != df_test:
        raise ValueError('Недостаточно независимых различий для совместного теста')
    # All twelve gaps sum to zero. Any eleven determine the last one.
    contrast = gaps[:-1]
    statistic = float(contrast @ np.linalg.solve(covariance[:-1,:-1],contrast))
    standard_errors = np.sqrt(np.diag(covariance))
    p_values = 2*stats.norm.sf(np.abs(gaps)/standard_errors)
    adjusted = multipletests(p_values, alpha=.05, method='holm')[1]
    by_flower = pd.DataFrame({'flower':varieties,'gap_pp':gaps,'cluster_se_pp':standard_errors,
                              'p_raw':p_values,'p_holm':adjusted})
    joint = pd.DataFrame([{'shops':stores,'flowers':len(varieties),'df':df_test,
                           'wald':statistic,'p_joint':stats.chi2.sf(statistic,df_test)}])
    return joint, by_flower


def holiday_effect(daily, maxlags=7):
    import statsmodels.formula.api as smf
    d=daily.copy()
    d['online']=d.channel_type.eq('Онлайн').astype(int)
    d['holiday_i']=d.holiday.astype(int)
    wide=d.pivot(index='sale_date',columns='channel_type',values='lines')
    cov=d[['sale_date','holiday_i','day_type']].drop_duplicates().set_index('sale_date')
    gap=wide.join(cov).reset_index()
    gap['month']=gap.sale_date.dt.to_period('M').astype(str)
    gap['weekday']=gap.sale_date.dt.dayofweek.astype(str)
    gap['share_pp']=100*gap['Онлайн']/(gap['Онлайн']+gap['Офлайн'])
    gap=gap.dropna(subset='share_pp')
    model=smf.ols('share_pp ~ holiday_i + C(weekday) + C(month)',gap).fit(cov_type='HAC',cov_kwds={'maxlags':maxlags})
    low,high=model.conf_int().loc['holiday_i']
    return pd.DataFrame([{'days':len(gap),'holiday_days':int(gap.holiday_i.sum()),'difference_pp':model.params['holiday_i'],
                          'low_pp':low,'high_pp':high,'p_value':model.pvalues['holiday_i']}]),gap

def daily_panel(df):
    d=df.groupby(['sale_date','channel_type'],as_index=False).agg(lines=('id','size'),units=('quantity','sum'),amount=('total_amount','sum'))
    period=pd.date_range(df.sale_date.min(),df.sale_date.max())
    index=pd.MultiIndex.from_product([period,['Онлайн','Офлайн']],names=['sale_date','channel_type'])
    d=d.set_index(['sale_date','channel_type']).reindex(index,fill_value=0).reset_index()
    calendar=df[['sale_date','holiday','day_type','event','holiday_window3','shifted_workday','occasion']].drop_duplicates()
    return d.merge(calendar,on='sale_date',how='left',validate='many_to_one')
