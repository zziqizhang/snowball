# -*- coding: utf-8 -*-
# @Author  : ziqizhang
# @Time    :2020-6-7 12:10
# WARNING! All changes made in this file will be lost!
import numpy as np
import pandas as pd
from scipy.stats import norm
from time import time
from scipy import optimize
import math
from datetime import datetime,timedelta
from Settings.TradeDate import tdate,DealTradeDate

from sqlalchemy import create_engine

from Settings.config import MysqlConfig

'''
有销售费用，是step down雪球模型
'''

YearDays = 250
CalendarDays = 365.0
I=200000
RamdomSample=np.random.standard_normal((YearDays*4,I))
def GetStrSplit(ObSerDate):
    try:
        ObDate = ObSerDate.split('\n')
        return list(map(lambda x: datetime.strptime(x, '%Y/%m/%d'), ObDate))
    except:
        return []

def GetStrSplit2(ObSerDate):
    try:
        ObDate = ObSerDate.split(',')
        return list(map(lambda x: datetime.strptime(x, '%Y/%m/%d'), ObDate))
    except:
        return []

def GenerateSamplePath(S,sigma,r,dividend,TempRamdomSample):
    dtMonte=1/YearDays
    mu_step=(r-dividend-0.5*sigma**2)*dtMonte
    sigma_step=sigma*np.sqrt(dtMonte)
    PriceSeri=S*np.exp(np.cumsum(mu_step+sigma_step*TempRamdomSample,axis=0))
    return np.insert(PriceSeri,0,S,axis=0)
# def DealTradeDate.timedate(datet):
#     return datetime(datet.year, datet.month, datet.day)
# tdate=pd.read_excel('../tradedate.xlsx')
tdates = np.array([DealTradeDate.timedate(pd.Timestamp(i[0])) for i in tdate.values])

def singlemytdate(t1,t2,rest=0):
    # tdatediff=((sum((tdates>t1)&(tdates<=t2))+rest)/YearDays
    #            if t2>=t1 else
    #            -(sum((tdates>t2)&(tdates<=t1))+rest)/YearDays)
    tdatediff = (len(tdate[(tdate["Tdate"] > t1) & (tdate["Tdate"] <= t2)]) + rest) / YearDays
    return tdatediff

def CalendarDateDiff(t1, t2, rest = 0):
    return (abs((t1 - t2).days) + rest)/CalendarDays

def TDatePos(t):
    t=np.array([t]) if type(t)!=np.ndarray else t
    return np.array([sum(np.array(i)>=tdates) for i in t])
def singletdate(t1,t2,rest=0):
    TDateNum=(TDatePos(t2)-TDatePos(t1)+rest)
    return np.maximum(TDateNum,0)/YearDays

def mytdate(t1, t2, rest=0):
    if type(t1) == datetime or type(t1) == pd.tslib.Timestamp:
        t1 = np.array([t1])
    elif type(t1) == list:
        t1 = np.array(t1)
    if type(t2) == datetime or type(t2) == pd.tslib.Timestamp:
        t2 = np.array([t2])
    elif type(t2) == list:
        t2 = np.array(t2)

    dim_t1 = t1.shape[0]
    dim_t2 = t2.shape[0]
    maxdim = max(dim_t1, dim_t2)
    if t1.ndim == 1 and t2.ndim == 1:
        mydiff = np.array(singletdate(t1, t2, rest))
    elif t1.ndim == 2 and t2.ndim == 1:
        mydiff = np.array([singletdate(t1[i], t2, rest) for i in range(maxdim)])
    elif t1.ndim == 1 and t2.ndim == 2:
        mydiff = np.array([singletdate(t1, t2[i], rest) for i in range(maxdim)])
    else:
        mydiff = np.array([singletdate(t1[i], t2[i], rest) for i in range(maxdim)])
    return mydiff

###### ObDate可输入整数或日期序列，若输入整数代表一年的敲出观察频率，不用改；
###### 若输入日期序列，要先用datetime.strptime进行处理
###### 默认敲出月频观察，敲入日频观察 ########
###### 默认整个产品存续一年 ####
###### rest是以252天为一年的年单位 ##########
def AutoCall_SnowBall_Step_first(S, K, U, M, Step, T, sigma, r, dividend, Rebate, C, par, ObDate, BeginDate='',life=1, rest=0,SalesFee = 0):
    """
    :param S: 初始价格
    :param K: 敲出看跌期权的strike
    :param U: 敲出价格
    :param Step: 逐步调整barrier的步长
    :param T: 当前日期
    :param sigma: 波动率
    :param r: 无风险利率
    :param dividend: 分红率
    :param Rebate: 敲出票息及未敲入未敲出票息，可输入单个数值也可以输入一个字符串,比如'12%\n13%\n14%'
    :param C: 年化的期权费
    :param par: 面值
    :param ObDate: 敲出观察日
    :param SalesFee: 收益凭证销售奖励，为绝对费用
    :param BeginDate: 期权起始日
    :param life:
    :param rest:剩余
    :return:月频敲出与向上敲出看跌的组合价格
    """
    n = 1000
    L = 0.05 * par ###取一个较小的低障碍价来近似无向下障碍的情形
    if isinstance(T, float) or isinstance(T, int):
        if isinstance(ObDate, float):
            raise ValueError(u'时间和观察频率只能是数字')
        T += rest
        num = int(min(math.ceil(T * ObDate),ObDate*life)) ### 存在计算误差
        # U *= 1 + (ObDate - num) * Step
        dt = np.ones(num) / ObDate
        TimeRatio = T
        # if round(T % dt[-1],5) != 0:
        dt[0] = dt[-1] + T - num / ObDate
        time_ = np.linspace(T - (num - 1) * dt[-1], T, num)  #### 各敲出观察日的剩余时间
        SettleRatio = life * np.linspace(life - (num - 1) * dt[-1], life, num)
    else:
        if not isinstance(ObDate, list):
            raise ValueError(u'T必须得是日期，ObDate必须得是日期序列')

        T = DealTradeDate.timedate(T)
        BeginDate = DealTradeDate.timedate(BeginDate)
        ObDate = sorted(ObDate)
        ObDate = list(map(lambda x: DealTradeDate.timedate(x), ObDate))
        TotalDays = (ObDate[-1] - BeginDate).days
        TotalTime = TotalDays / 365
        # Xuan： 如果today设成观察日当天，那么默认观察日当天已经收盘。
        ObSeri = np.array(list(map(lambda x: singlemytdate(T, x, rest * YearDays), ObDate)))
        # ObSeri[i] > 0 使得当天观察的没算进去
        num = max(sum([ObSeri[i] > 0 for i in range(len(ObSeri))]),1)
        if isinstance(Rebate,str):
            Rebate_List = list(map(lambda x:float(x[:-1])/100,Rebate.split('\n')))
            Rebate_Input = np.array(Rebate_List[-num:])
        else:
            Rebate_Input = np.array([Rebate]*num)
        # 如有绝对的销售奖励，则将销售奖励折成年化的票息到每个观察期上，保证现金流一致
        if SalesFee!=0:
            ObInter = np.array(list(map(lambda x: CalendarDateDiff(BeginDate, x, rest * CalendarDays), ObDate)))
            # Xuan：因为不知道在哪一期敲出，所以每一期都加上对应的调整量
            ExcessRebate = SalesFee/ObInter
            Rebate_Input = Rebate_Input + ExcessRebate[-num:]

        if isinstance(Step,str):
            Barrier_List = list(map(lambda x:float(x[:-1])/100,Step.split('\n')))
            U_Seri = np.array(Barrier_List[-num:])
        else:
            U_Seri = (U + par * np.array(range(len(ObDate))) * Step)[-num:]
        # 目前的逐步调整为每次减step，不是乘一个系数,乘应该乘在S0上
        # U_Seri = U * (1 + np.array(range(len(ObDate))) * Step)[-num:]
        # U_Seri = (U + K * np.array(range(len(ObDate))) * Step)[-num:]
        # U *= 1 + (len(ObDate) - num) * Step
        # U *= 1 + (len(ObDate) - num - 1) * Step
        SettleRatio = np.array(list(map(lambda x: ((x - BeginDate).days + rest * YearDays) * 1.0 / TotalDays, ObDate[-num:]))) * TotalTime  ##计算票息的系数
        time_ = np.array(list(map(lambda x: ((x - T).days + rest * YearDays) * 1.0 / TotalDays, ObDate[-num:])))  ##计算折现天数
        ObSeri = ObSeri[-num:]
        TimeRatio = ((ObDate[-1] - T).days + rest * YearDays) / 365
        dt = np.array([ObSeri[i+1]-ObSeri[i] for i in range(len(ObSeri)-1)])
        if ObSeri[0] > 0 or (ObSeri[0] == 0 and num == 1):
            dt = np.insert(dt,0,ObSeri[0])

    c = (r - dividend - 0.5 * sigma ** 2) * dt[1:]
    # (r - dividend - 0.5 * sigma ** 2) * dt[0] - (np.log(L / S) + np.log(U_in_fre / L) / (2 * n))
    # (r - dividend - 0.5 * sigma ** 2) * dt[0] - (np.log(L / S) + np.log(L * np.exp(n * d - d) / L) / (2 * n))
    cc = (r - dividend - 0.5 * sigma ** 2) * dt[0] - (np.log(L / S) + np.log(U_Seri[0] / L)/(2 * n))

    d = np.log(U_Seri[0] / L) / n
    k1 = np.linspace(0,n-1,n)
    k2 = np.linspace(-n+1,n-1,2*n-1)

    f = lambda x: 0.5 * math.erf(((x - 0.5) * d - cc)/(sigma * np.sqrt(2 * dt[0])))
    p = np.array(list(map(f,k1+1))) - np.array(list(map(f,k1)))

    q = np.zeros((len(dt)-1,2*len(p)-1))
    for i in range(len(dt)-1):
        g = lambda x: 0.5 * math.erf(((x - 0.5) * d - c[i])/(sigma * np.sqrt(2 * dt[1+i])))
        q[i] = np.array(list(map(g,k2+1))) - np.array(list(map(g,k2)))

    b = np.zeros((num,len(p)))
    b[0] = p
    for i in range(num - 1):
        aux_matrix = np.zeros((len(p), len(p)))
        i_0 = int(np.log(U_Seri[i+1] / L) / d + 0.5)
        ts1 = L*np.exp((0.5+i_0)*d)
        for j in range(len(p)):
            aux_matrix[:, j] = q[i,j:j + len(p)][::-1].T
        b[i + 1] = np.dot(b[i], aux_matrix)
        b[i+1, i_0:] = 0

    prob_in = np.sum(b,axis=1)
    prob_out = np.insert(prob_in[0:-1] - prob_in[1:],0,1-np.sum(p))

    df = np.exp(-r * time_ * TotalTime)
    # price_fix = np.sum(par * df * (Rebate - C) * SettleRatio * prob_out) - C * SettleRatio[-1] * par * df[-1] * (1 - np.sum(prob_out))
    # todo 固定收益型自动敲出结构
    price_fix = np.sum(par * df * (Rebate_Input - C) * SettleRatio * prob_out) - C * SettleRatio[-1] * par * df[-1] * (
                1 - np.sum(prob_out))
    # ts2 = L * np.exp((0.5 + 874) * d)
    j_0 = min(int(np.log(K / L) / d + 0.5), n)
    Put_Seri = L * np.exp((0.5 + np.linspace(0, j_0 - 1, j_0)) * d)
    # 看跌期权的情形中需要考虑销售奖励
    # price_UP = np.exp(-r * TimeRatio) * np.sum(b[-1, :j_0] * (K - Put_Seri))
    z = lambda x: min((K - x), (1 - M)*K)
    Payoff = np.array(list(map(z, Put_Seri)))

    # todo 向上敲出看跌期权
    price_UP = np.exp(-r * TimeRatio) * np.sum(b[-1, :j_0] * (Payoff - par*SalesFee))
    # price_UP = np.exp(-r * TimeRatio) * np.sum(b[-1, :j_0] * (K - Put_Seri - par*SalesFee))
    if TimeRatio == 0:
        price_UP = max(K - S, 0)
    price = price_fix - price_UP
    return price

def AutoCall_SnowBall_Step_second(S, K, L, U, M, Step, T, sigma, r, dividend, Rebate, par, out_idx, ObDate, BeginDate='',life=1, rest=0, SalesFee = 0):
    ## outidx为0代表未敲出，正常计算价值；为1代表敲出，本部分的价值为0
    """
    :param S: 初始价格
    :param K: 敲出看跌期权的strike
    :param U: 敲出价格
    :param Step: 逐步调整barrier的步长
    :param T: 当前日期
    :param sigma: 波动率
    :param r: 无风险利率
    :param dividend: 分红率
    :param Rebate:敲出票息及未敲入未敲出票息，可输入单个数值也可以输入一个字符串,比如'12%\n13%\n14%'
    :param par:面值
    :param out_idx:outidx表示是否发生过敲入
    :param ObDate:敲出观察日
    :param BeginDate:初始日期
    :param life:
    :param rest:剩余期限
    :return:
    """
    if out_idx == 1:
        price = 0
    elif out_idx == 0:
        if isinstance(T, float) or isinstance(T, int):
            if isinstance(ObDate, float):
                raise ValueError(u'时间和观察频率只能是数字')
            T += rest
            TimeRatio = T
            SettleRatio = life
            ObDate_Out = ObDate
            time_ratio = int(YearDays / ObDate_Out)
            TotalStep = int(min(math.ceil(T * YearDays),YearDays*life))
            Out_Obs = range(TotalStep, 0, -time_ratio)
            Out_Obs = np.array(Out_Obs)[::-1]
            dt = np.ones(2) / YearDays
            num = int(min(math.ceil(T * ObDate), ObDate * life))  ### 存在计算误差
            # U *= 1 + (ObDate - num) * Step
            if rest > 0 or (rest == 0 and T == 0):
                dt[0] = rest
        else:
            if not isinstance(ObDate, list):
                raise ValueError(u'T必须得是日期，ObDate必须得是日期序列')

            T = DealTradeDate.timedate(T)
            BeginDate = DealTradeDate.timedate(BeginDate)
            ObSeri = np.array(list(map(lambda x: singlemytdate(T, x, rest * YearDays), ObDate)))
            num = max(sum([ObSeri[i] > 0 for i in range(len(ObSeri))]), 1)
            if isinstance(Rebate, str):
                Rebate_List = list(map(lambda x: float(x[:-1]) / 100, Rebate.split('\n')))
                Rebate = Rebate_List[-1]
            if SalesFee != 0:
                ObInter = np.array(list(map(lambda x: CalendarDateDiff(BeginDate, x, rest * CalendarDays), ObDate)))
                ExcessRebate = SalesFee / ObInter[-1]
                Rebate = Rebate + ExcessRebate

            if isinstance(Step, str):
                Barrier_List = list(map(lambda x: float(x[:-1]) / 100, Step.split('\n')))
                U_Seri = np.array(Barrier_List[-num:])
            else:
                U_Seri = (U + par * np.array(range(len(ObDate))) * Step)[-num:]

            ObDate = sorted(ObDate)
            # U_Seri = U * (1 + np.array(range(len(ObDate))) * Step)[-num:]
            # U_Seri = (U + K * np.array(range(len(ObDate))) * Step)[-num:]
            ObDate = list(map(lambda x: DealTradeDate.timedate(x), ObDate[-num:]))
            SettleRatio = ((ObDate[-1] - BeginDate).days) / 365
            TimeRatio = ((ObDate[-1] - T).days + rest * YearDays) / 365
            TotalStep = math.ceil(max(singlemytdate(T, ObDate[-1], rest * YearDays) * YearDays, 1))
            Out_Obs = np.array(list(map(lambda x: singlemytdate(T, x, rest * YearDays), ObDate))) * YearDays
            Out_Obs = list(map(math.ceil,Out_Obs))
            # ObSeri = np.array(list(map(lambda x: singlemytdate(T, x, rest * YearDays), ObDate)))
            # num = max(sum([ObSeri[i] > 0 for i in range(len(ObSeri))]), 1)
            # U *= 1 + (len(ObDate) - num) * Step
            """记录当前的Knock out Barrier"""
            dt = np.ones(2) / YearDays
            if rest > 0 or (rest == 0 and T == ObDate[-1]):
                dt[0] = rest
        n = 1000
        U_in_fre = 2 * U_Seri[0]
        d = np.log(U_in_fre / L) / n
        i_0 = int(np.log(U_Seri[0] / L) / d + 0.5) + 1


        d = np.log(U_Seri[0] / L) / i_0
        c = (r - dividend - 0.5 * sigma ** 2) * dt[1]
        cc = (r - dividend - 0.5 * sigma ** 2) * dt[0] - (np.log(L / S) + np.log(L*np.exp(n*d-d) / L) / (2 * n))

        k1 = np.linspace(0, n - 1, n)
        k2 = np.linspace(-n + 1, n - 1, 2 * n - 1)

        f = lambda x: 0.5 * math.erf(((x - 0.5) * d - cc) / (sigma * np.sqrt(2 * dt[0])))
        p = np.array(list(map(f, k1 + 1))) - np.array(list(map(f, k1)))
        g = lambda x: 0.5 * math.erf(((x - 0.5) * d - c) / (sigma * np.sqrt(2 * dt[1])))
        q = np.array(list(map(g, k2 + 1))) - np.array(list(map(g, k2)))

        b = np.zeros((TotalStep, len(p)))
        b[0] = p[:]
        aux_matrix = np.zeros((len(p), len(p)))
        count = 0
        if TotalStep == 1 or Out_Obs[0] == 1:
            b[0,i_0:] = 0
        for i in range(len(p)):
            aux_matrix[:, i] = q[i:i + len(p)][::-1].T
        for i in range(TotalStep - 1):
            b[i + 1] = np.dot(b[i], aux_matrix)
            if (i + 2) in Out_Obs: # 敲出观察日
                # i_0 = int(np.log(U * (1 + count * Step) / L) / d + 0.5)
                i_0 = int(np.log(U_Seri[count] / L) / d + 0.5)
                ts1 = L * np.exp((0.5 + i_0) * d)
                b[i + 1, i_0:] = 0 # 敲出后的点位设成0
                count += 1



        prob_in = np.sum(b, axis=1)
        j_0 = int(np.log(K / L) / d + 0.5)
        Put_Seri = L * np.exp((0.5 + np.linspace(0, j_0 - 1, j_0)) * d)
        # todo 双边敲出的二元期权
        price_Binary = par * Rebate * SettleRatio * np.exp(-r * TimeRatio) * prob_in[-1]
        # 将销售奖励考虑在看跌期权中

        z = lambda x: min((K - x), (1 - M)*K)
        Payoff = np.array(list(map(z, Put_Seri)))
        # todo 双边敲出看跌期权
        price_UDO = np.exp(-r * TimeRatio) * np.sum(b[-1, :j_0] * (Payoff- par * SalesFee))
        # price_UDO = np.exp(-r * TimeRatio) * np.sum(b[-1, :j_0] * (K - Put_Seri - par * SalesFee))
        # price_UDO = np.exp(-r * TimeRatio) * np.sum(b[-1, :j_0] * (K - Put_Seri))
        if TimeRatio == 0:
            price_UDO = max(K - S, 0)
        price = -price_UDO - price_Binary
    return price

def AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate='', life =1, rest=0, greekstype='Price',SalesFee = 0):
    if (greekstype == 'Price') or (greekstype=='MontePrice'):
        value = AutoCall_SnowBall_Step_first(S, K, U, M, Step, T, sigma, r, dividend, Rebate, C, par, ObDate, BeginDate, life,rest,SalesFee) \
                - AutoCall_SnowBall_Step_second(S, K, L, U, M, Step, T, sigma, r, dividend, Rebate, par, outidx, ObDate,  BeginDate, life, rest,SalesFee)
    elif greekstype == 'Delta':
        value = (AutoCall_SnowBall_Step_All(S*(1+0.0001), K, L, U, M, Step, T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest, 'Price',SalesFee) \
                 - AutoCall_SnowBall_Step_All(S*(1-0.0001), K, L, U, M, Step, T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest, 'Price',SalesFee)) / (S*0.0002)

    elif greekstype == 'Gamma':
        value = (AutoCall_SnowBall_Step_All(S*(1+0.001), K, L, U, M, Step, T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest, 'Price', SalesFee) \
                 + AutoCall_SnowBall_Step_All(S*(1-0.001), K, L, U, M, Step, T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest, 'Price', SalesFee) \
                 - 2 * AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest, 'Price', SalesFee)) / ((S*0.001)**2)
    elif greekstype == 'Vega':
        value = (AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma+0.0001, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest, 'Price',SalesFee) \
                 - AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma-0.0001, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest, 'Price',SalesFee)) / 0.0002
    elif greekstype == 'Theta':
        value = -(AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest+0.5/YearDays, 'Price',SalesFee) \
                 - AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest, 'Price',SalesFee)) / (0.5/YearDays)
    elif greekstype == 'Rho':
        value = (AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma, r + 0.0001, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest, 'Price',SalesFee) \
                  - AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma, r - 0.0001, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest, 'Price',SalesFee)) / 0.0002
    elif greekstype == 'Vanna':
        value = (AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma + 0.01, r, dividend, Rebate, C, par, outidx,
                                               ObDate, BeginDate, life, rest, 'Delta', SalesFee) \
                 - AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma - 0.01, r, dividend, Rebate, C, par, outidx,
                                                 ObDate, BeginDate, life, rest, 'Delta', SalesFee)) / 2
    elif greekstype == 'All':
        value = np.array([AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest, 'Price',SalesFee),
                          AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma, r, dividend, Rebate, C, par, outidx,ObDate, BeginDate, life, rest, 'Delta', SalesFee),
                          AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma, r, dividend, Rebate, C, par, outidx,ObDate, BeginDate, life, rest, 'Gamma', SalesFee),
                          AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma, r, dividend, Rebate, C, par, outidx,ObDate, BeginDate, life, rest, 'Theta', SalesFee),
                          AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma, r, dividend, Rebate, C, par, outidx,ObDate, BeginDate, life, rest, 'Vega', SalesFee)])
    else:
        raise ValueError('no such greekstype of %s'%greekstype)
    return value

def AutoCall_NewSnowBall_MyReport(S, T, sigma, r, dividend, GreeksType, ContractInfo):
    """用于盈亏分解报表"""
    PricingDate = DealTradeDate.timedate(tdate.Tdate[np.sum(tdate.Tdate <= ContractInfo.EndDate) - 1 - int(T * YearDays)])
    Greeks = AutoCall_SnowBall_Step_All(S, ContractInfo.InitialS * ContractInfo.HstrikeRatio,
                          ContractInfo.InitialS * ContractInfo.LtouchRatio,
                          ContractInfo.InitialS * ContractInfo.HtouchRatio,
                                        ContractInfo.InitialS * ContractInfo.LstrikeRatio,
                        ContractInfo.Rebate3,
                          PricingDate, sigma, r, dividend,
                          ContractInfo.Rebate,
                          ContractInfo.PrePayFeeRevenue * ContractInfo.PrePayFee + ContractInfo.Premium / ContractInfo.Pratio*ContractInfo.Pos,
                          ContractInfo.InitialS,
                          0 if ContractInfo.KnockInDate == 'NoKnockIn' else 1,
                          GetStrSplit(ContractInfo.ObSerDate),
                          ContractInfo.BeginDate,  1,0, GreeksType,ContractInfo.SalesFee)
    return Greeks

def Greeks_SnowBall_Step(S, K, L, U, M, Step, T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate='',  rest=0, life =1, SalesFee = 0):
    Greeks = [AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate,  life,rest, 'Price',SalesFee),
              AutoCall_SnowBall_Step_All(S, K, L, U, M, Step,T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest,'Delta', SalesFee),
              AutoCall_SnowBall_Step_All(S, K, L, U, M, Step,T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest,'Gamma', SalesFee),
              AutoCall_SnowBall_Step_All(S, K, L, U, M, Step,T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest,'Vega', SalesFee),
              AutoCall_SnowBall_Step_All(S, K, L, U, M, Step,T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest,'Theta', SalesFee),
              AutoCall_SnowBall_Step_All(S, K, L, U, M, Step,T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest, 'Rho', SalesFee)]
    return Greeks

def AutoCall_NewSnowBall_All_Series(Series, K, L, U, M, Step,T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate='',  rest=0, greekstype='Price', life =1, SalesFee = 0):
    try:
        fvalue = AutoCall_SnowBall_Step_All(Series, K, L, U,M, Step, T, sigma, r, dividend, Rebate, C, par, outidx, ObDate,
                                       BeginDate, life, rest,greekstype, SalesFee)
        return fvalue
    except:
        fvalue_list =[]
        for S in Series:
            fvalue = AutoCall_SnowBall_Step_All(S, K, L, U, M, Step,T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate, life, rest,
                              greekstype, SalesFee)
            fvalue_list.append(fvalue)
            # print(np.array(fvalue))
        return np.array(fvalue_list)

def AutoCall_SnowBall_Price(S, K, L, U, M, Step, T, sigma, r, dividend, C, par, outidx, ObDate, BeginDate='', life =1, rest=0):
    return optimize.fsolve(lambda x: AutoCall_SnowBall_Step_first(S, K, U, M, Step, T, sigma, r, dividend, x, C, par, ObDate, BeginDate, life, rest)
                                     - AutoCall_SnowBall_Step_second(S, K, L, U, M, Step, T, sigma, r, dividend, x, par, outidx, ObDate, BeginDate, life, rest),0.2,xtol=1e-5)

def GetParam(Date):
    engine = create_engine(
            "mysql+pymysql://{0}:{1}@{2}/{3}?charset=utf8".format(MysqlConfig.user, MysqlConfig.passwd, MysqlConfig.host, MysqlConfig.databaseName))
    para_df = pd.read_sql('SELECT  underlying, vol_risk, rf_risk,q_risk FROM padb.parasetting where recorddate = "{}" and underlying = "CSI500"'.format(Date), engine, index_col='underlying')
    return para_df['vol_risk'][0], para_df['rf_risk'][0], para_df['q_risk'][0]

def SnowBallMonteSwap(S0, K, T, sigma, r, dividend, H, Rebate, KnockInK, CashRebate, ObDate, OptionFee,
                      BeginDate='', ChangeStep=None, rest=0, KnockInOrNot = 'NoKnockIn', SalesFee = 0.0):
    # 这里为了精确估值，所以尽量T用日期来表示，这里T是日期
    '''
    对于AutoCall的精准定价肯定得用MonteCarlo模拟来解决，但是这个也就带来一个问题，
    对计算希腊字母就没有太好的办法，也可以考虑用二叉树来计算。
    目前是定价用MonteCarlo模拟，希腊字母是用UOR把Drift的观察尺度进行更改
    '''
    if not isinstance(ObDate, list):
        raise ValueError(u'T必须得是日期，ObDate必须得是日期序列')
    if T == ObDate[-1]:
        raise ValueError(u'到最后一期了目前不好计算，过一段时间再改')
    T = DealTradeDate.timedate(T)
    BeginDate = DealTradeDate.timedate(BeginDate)
    ObDate = sorted(ObDate)
    ObDate = list(map(lambda x: DealTradeDate.timedate(x), ObDate))
    TotalDays = (ObDate[-1] - BeginDate).days
    SettleRatio = list(map(lambda x: (x - BeginDate).days * 1.0 / TotalDays, ObDate))
    TimeRatio = TotalDays / 365
    # ObSeri = list(map(lambda x: int(mytdate(T, x) * YearDays), ObDate))
    ObSeri = list(map(lambda x: int(singlemytdate(T, x, rest * YearDays) * YearDays), ObDate))
    HSeri = (1 + np.arange(len(ObDate)) * (0 if ChangeStep == None else ChangeStep)) * H
    Num = max(sum([ObSeri[i] > 0 for i in range(len(ObSeri))]), 1)
    SettleRatio = SettleRatio[-Num:]
    HSeri = HSeri[-Num:]
    ObSeri = ObSeri[-Num:]
    totalsteps = int(ObSeri[-1])
    TempRamdomSample = RamdomSample[:totalsteps, :]
    PriceSeri = GenerateSamplePath(S0, sigma, r, dividend, TempRamdomSample)
    final_index = np.zeros(np.size(PriceSeri, axis=1))
    if KnockInOrNot=='NoKnockIn':
        for (indx, t) in enumerate(ObSeri):
            if t < 0:
                continue
            IfKnockOut = (PriceSeri[t, :] >= HSeri[indx])
            """对于IfKnockOut为True的位置，如果之前没敲出，即final_index[IfKnockOut]==0，则final_index赋值为为对应的结算比率，否则维持之前的数"""
            final_index[IfKnockOut] = np.where(final_index[IfKnockOut] == 0, SettleRatio[indx], final_index[IfKnockOut])
        """经处理后，final_index在所有的发生敲出的路径为对应的敲出点位，其他路径为0"""
        final_value = final_index * Rebate * TimeRatio
        KnockIn_Index = np.any(PriceSeri <= KnockInK, axis=0)

        KnockInNoKnockOut_Index = ((final_index == 0) * KnockIn_Index)
        # final_value[KnockInNoKnockOut_Index]=-np.minimum(np.maximum(K-PriceSeri[-1,KnockInNoKnockOut_Index],0),0.1)
        final_value[KnockInNoKnockOut_Index] = -np.maximum(K - PriceSeri[-1, KnockInNoKnockOut_Index], 0)
        """此处为绝对收益，其他年化收益的地方需要加以处理，不然除了一年的报价，其他报价会有问题"""
        # final_value[KnockInNoKnockOut_Index] = 0
        NoKnockInNoKnockOut_Index = ((final_index == 0) * (KnockIn_Index == 0))
        final_value[NoKnockInNoKnockOut_Index] = CashRebate * TimeRatio

        final_index[final_index == 0] = SettleRatio[-1]
        OptionFeeCash = final_index * OptionFee * TimeRatio
    else:
        for (indx, t) in enumerate(ObSeri):
            if t < 0:
                continue
            IfKnockOut = (PriceSeri[t, :] >= HSeri[indx])
            """对于IfKnockOut为True的位置，如果之前没敲出，即final_index[IfKnockOut]==0，则final_index赋值为为对应的结算比率，否则维持之前的数"""
            final_index[IfKnockOut] = np.where(final_index[IfKnockOut] == 0, SettleRatio[indx], final_index[IfKnockOut])
        """经处理后，final_index在所有的发生敲出的路径为对应的敲出点位，其他路径为0"""
        final_value = final_index * Rebate * TimeRatio
        KnockInNoKnockOut_Index = (final_index == 0)
        # final_value[KnockInNoKnockOut_Index]=-np.minimum(np.maximum(K-PriceSeri[-1,KnockInNoKnockOut_Index],0),0.1)
        final_value[KnockInNoKnockOut_Index] = -np.maximum(K - PriceSeri[-1, KnockInNoKnockOut_Index], 0)
        """此处为绝对收益，其他年化收益的地方需要加以处理，不然除了一年的报价，其他报价会有问题"""
        final_index[final_index == 0] = SettleRatio[-1]
        OptionFeeCash = final_index * OptionFee * TimeRatio
    # final_value = np.where(final_value > 0, final_value * (1 + ProfitRate), final_value)
    return np.mean(np.exp(-final_index * TimeRatio * r) * (final_value - OptionFeeCash))

if __name__=='__main__':
    # ObDate = [datetime(2021, 2, 8, 0, 0), datetime(2021, 3, 8, 0, 0), datetime(2021, 4, 8, 0, 0), datetime(2021, 5, 8, 0, 0), datetime(2021, 6, 18, 0, 0), datetime(2021, 7, 8, 0, 0), datetime(2021, 8, 8, 0, 0), datetime(2021, 9, 8, 0, 0), datetime(2021, 10, 8, 0, 0), datetime(2021, 11, 8, 0, 0), datetime(2021, 12, 8, 0, 0), datetime(2022, 1, 8, 0, 0)]
    # SalesFees = 0.0
    # Notmat = 1
    # Coupon = 0.101
    # date = datetime(2021, 1, 8)
    # C = AutoCall_NewSnowBall_All_Series(Series=1, K=1, L=0.7, U=1, M=0, Step=0, T=date,
    #                            sigma=0.17, r=0.015, dividend=0.015+0.065, Rebate=Coupon,
    #                            C=0.02, par=1, outidx=0, ObDate=ObDate,
    #                            BeginDate=date, life=1, rest=0, greekstype='Delta',
    #                            SalesFee=SalesFees)
    # print(C)
    # #
    # # 个股
    # ObDate = [datetime(2021, 2, 8, 0, 0), datetime(2021, 3, 8, 0, 0), datetime(2021, 4, 8, 0, 0), datetime(2021, 5, 8, 0, 0), datetime(2021, 6, 18, 0, 0), datetime(2021, 7, 8, 0, 0)]
    # SalesFees = 0.0
    # Notmat = 1
    # Coupon = 0.457
    # date = datetime(2021, 1, 8)
    # C = AutoCall_NewSnowBall_All_Series(Series=1, K=1, L=0.85, U=1, M=0, Step=0, T=date,
    #                            sigma=0.35, r=0.05, dividend=0, Rebate=Coupon,
    #                            C=0.02, par=1, outidx=0, ObDate=ObDate,
    #                            BeginDate=date, life=1, rest=0, greekstype='Price',
    #                            SalesFee=SalesFees)
    # print(C)

    # 瑞華通威股份平倉測算
    # 2021/3/3,2021/4/6,2021/5/6,2021/6/3,2021/7/5,2021/8/3
    # ObDate = [datetime(2021, 3, 3), datetime(2021, 4, 6), datetime(2021, 5, 6),
    #           datetime(2021, 6, 3), datetime(2021, 7, 5),
    #           datetime(2021, 8, 3)]
    # C = AutoCall_NewSnowBall_All_Series(Series=0.66721, K=1, L=0.75, U=1.03, M=0, Step=0, T=datetime(2021,3,15),
    #                                 sigma=0.7454, r=0.04, dividend=0.0, Rebate=0.603,
    #                                 C=0.0, par=1, outidx=0, ObDate=ObDate,
    #                                 BeginDate=datetime(2021,2,3), life=1, rest=0, greekstype='Price',
    #                                 SalesFee=0)
    # print(C)

    # 个股起息PV测算
    # ObDate = [datetime(2021, 2, 25), datetime(2021, 3, 25), datetime(2021, 4, 26), datetime(2021, 5, 25), datetime(2021, 6, 25), datetime(2021, 7, 26)]


    # ObDateStr = "2021/3/18,2021/4/19,2021/5/18,2021/6/18,2021/7/19,2021/8/18"
    # ObDate = GetStrSplit2(ObDateStr)
    #
    # # S, K, L, U, M, T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate='',  rest=0, greekstype='Price', life =1
    # # outidx = 0 未敲入!!!!!!!!
    # C = AutoCall_NewSnowBall_All_Series(Series=420.50/401.86, K=1, L=0.8, U=1.03, M=0.7, Step=0, T=datetime(2021,5,28),
    #                                 sigma=60/100, r=0.04, dividend=0.0, Rebate=50/100,
    #                                 C=0.025*0, par=1, outidx=1, ObDate=ObDate,
    #                                 BeginDate=datetime(2021,2,18), life=1, rest=0, greekstype='Price',
    #                                 SalesFee=0)
    # print(C)

    # 批量测算
    # KO = 2171.4048
    # Vol = 35/100
    # Rebate = 32.6/100
    # BeginDate = datetime(2021, 2, 1)
    # NowDate = datetime(2021, 6, 1)
    # ObDateStr = "2021/3/1,2021/4/1,2021/4/29,2021/6/1,2021/7/1,2021/8/2"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    # for S in [2218.00,2240.18,2262.36]:
    #     # 已敲入
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.9, U=1.03, M=0.0, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0.0, par=1, outidx=1, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Price',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))
    #
    # KO = 96.9436
    # Vol = 35/100
    # Rebate = 35.9/100
    # BeginDate = datetime(2021, 2, 1)
    # NowDate = datetime(2021, 6, 1)
    # ObDateStr = "2021/3/1,2021/4/1,2021/4/29,2021/6/1,2021/7/1,2021/8/2"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    # for S in [104.94,105.99,107.04]:
    #     # 已敲入
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.8, U=1.03, M=0.0, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0.0, par=1, outidx=1, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Price',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))
    #
    # KO = 311.8222
    # Vol = 46/100
    # Rebate = 32.1/100
    # BeginDate = datetime(2021, 2, 2)
    # NowDate = datetime(2021, 6, 1)
    # ObDateStr = "2021/3/2,2021/4/2,2021/5/6,2021/6/2,2021/7/2,2021/8/2"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    # for S in [315.12,318.27,321.42]:
    #     # 已敲入
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.8, U=1.03, M=0.0, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0.0, par=1, outidx=1, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Price',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))
    #
    # KO = 58.76 # 起初价格
    # Vol = 58/100
    # Rebate = 49.40/100
    # BeginDate = datetime(2021, 2, 1)
    # NowDate = datetime(2021, 6, 28)
    # ObDateStr = "2021/3/1,2021/4/1,2021/4/29,2021/6/1,2021/7/1,2021/8/2"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    # for S in [60.53, 62, 64]:
    #     # 已敲入
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.80, U=1.03, M=0.0, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0.0, par=1, outidx=1, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Price',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))
    #

    # KO = 112.69  # 起初价格
    # Vol = 70/100
    # Rebate = 61.20/100
    # BeginDate = datetime(2021, 2, 3)
    # NowDate = datetime(2021, 6, 11)
    # ObDateStr = "2021/3/3,2021/4/6,2021/5/6,2021/6/3,2021/7/5,2021/8/3"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    # for S in [116.08, 117.24, 119.00]:
    #     # 已敲入
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.75, U=1.03, M=0.0, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0.0, par=1, outidx=1, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Price',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))

    # # 性能提升
    # import time
    # ObDate = [datetime(2020, 6, 13), datetime(2020, 7, 13), datetime(2020, 8, 13), datetime(2020, 9, 13),
    #           datetime(2020, 10, 13), datetime(2020, 11, 13),
    #           datetime(2020, 12, 13), datetime(2021, 1, 13), datetime(2021, 2, 13),
    #           datetime(2021, 3, 13), datetime(2021, 4, 13), datetime(2021, 5, 13), datetime(2021, 6, 13),
    #           datetime(2021, 7, 13), datetime(2021, 8, 13), datetime(2021, 9, 13),
    #           datetime(2021, 10, 13), datetime(2021, 11, 13),
    #           datetime(2021, 12, 13), datetime(2022, 1, 13), datetime(2022, 2, 13),
    #           datetime(2022, 3, 13), datetime(2022, 4, 13), datetime(2022, 5, 13)]
    # t = datetime(2020, 5, 13)
    # SalesFees = 0
    # Coupon = 0.2
    # now = time.time()
    # # AutoCall_SnowBall_Step_All(S, K, L, U, M, Step, T, sigma, r, dividend, Rebate, C, par, outidx, ObDate, BeginDate='', life =1, rest=0, greekstype='Price',SalesFee = 0)
    # NoSaleFee =AutoCall_NewSnowBall_All_Series(np.array([1,1.01,1,1.01,1,1.01,1,1.01,1,1.01]), K = 1, L = 0.8, U = 1, M=0, Step = 0,T = t,
    #                                        sigma = 0.18, r = 0.015, dividend = 0.15, Rebate = Coupon,
    #                                        C = 0.02, par = 1, outidx = 0, ObDate = ObDate,
    #                                        BeginDate=t, life =1, rest=0, greekstype='Price',SalesFee = 0)
    # end = time.time()
    # print(NoSaleFee)
    # print(end-now)

    # Res = pd.DataFrame({})
    # import dateutil.relativedelta
    # today = datetime.today().date()
    # ObDate = [today + dateutil.relativedelta.relativedelta(months=m) for m in np.arange(1,25)]
    # ObDate = [datetime(x.year, x.month, x.day) for x in ObDate]
    # today = datetime.today()
    # for idx,testdate in enumerate([ObDate[5],ObDate[8],ObDate[11]]):
    #     testdate = testdate + dateutil.relativedelta.relativedelta(days=-10)
    #     print(testdate)
    #     for S in np.linspace(0.7,1.2,51):
    #         # print(S)
    #         if S <= 0.75:
    #             Delta = AutoCall_NewSnowBall_All_Series(Series=[S], K=1, L=0.75, U=1, M=0, Step=0, T=testdate,
    #                                    sigma=0.14, r=0.015, dividend=0.015+0.042, Rebate=0.144,
    #                                    C=0.025, par=1, outidx=1, ObDate=ObDate,
    #                                    BeginDate=today, life=1, rest=0, greekstype='Delta',
    #                                    SalesFee=0)
    #             indic = "已敲入"
    #         else:
    #             Delta = AutoCall_NewSnowBall_All_Series(Series=[S], K=1, L=0.75, U=1, M=0, Step=0, T=testdate,
    #                                                     sigma=0.14, r=0.015, dividend=0.015 + 0.042, Rebate=0.144,
    #                                                     C=0.025, par=1, outidx=0, ObDate=ObDate,
    #                                                     BeginDate=today, life=1, rest=0, greekstype='Delta',
    #                                                     SalesFee=0)
    #             indic = "未敲出"
    #         Res.loc["第"+str(6+idx*3)+"个敲出观察日前10天", str(round(S*100,0))+"%"+" "+indic] = Delta
    #         # Res.loc["近第"+str(6+idx*3)+"个月敲出观察日", "Delta"] = Delta
    #         # print(Res)
    #
    # Res.to_excel("./雪球敲入附近Delta变化测算表.xlsx")
    #
    #
    # ObDateStr = "2021/7/5	2021/8/5	2021/9/5	2021/10/5	2021/11/5	2021/12/5"
    # ObDateStr = ",".join(ObDateStr.split("	"))
    #
    # ObDate = GetStrSplit2(ObDateStr)
    # print(len(ObDate), "M")
    # SalesFees = 0.0
    # Notmat = 1
    # Coupon = 0.31
    # date = datetime(2021, 6, 5)
    # C = AutoCall_NewSnowBall_All_Series(Series=1, K=1, L=0.8, U=1, M=0, Step=0, T=date,
    #                            sigma=0.40, r=0.05, dividend=0.0, Rebate=Coupon,
    #                            C=0.00, par=1, outidx=0, ObDate=ObDate,
    #                            BeginDate=date, life=1, rest=0, greekstype='Price',
    #                            SalesFee=SalesFees)
    # print(C)

    # 熬成资产
    # KO =  12.9409  # 起初价格
    # Vol = 45/100
    # Rebate = 26/100
    # BeginDate = datetime(2021, 4, 16)
    # NowDate = datetime(2021, 6, 17)
    # ObDateStr = "2021/5/17,2021/6/16,2021/7/16,2021/8/16,2021/9/16,2021/10/15"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    # for S in [10.87]:
    #     # 已敲入
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.8, U=1.05, M=0.8, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0.0, par=1, outidx=1, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Price',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))
    #
    # KO = 13.0676  # 起初价格
    # Vol = 45/100
    # Rebate = 26/100
    # BeginDate = datetime(2021, 4, 19)
    # NowDate = datetime(2021, 6, 17)
    # ObDateStr = "2021/5/19,2021/6/21,2021/7/19,2021/8/19,2021/9/22,2021/10/19"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    # for S in [10.87]:
    #     # 已敲入
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.8, U=1.05, M=0.8, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0.0, par=1, outidx=1, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Price',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))
    #
    # KO =  12.0631   # 起初价格
    # Vol = 45/100
    # Rebate = 24/100
    # BeginDate = datetime(2021, 5, 28)
    # NowDate = datetime(2021, 6, 17)
    # ObDateStr = "2021/6/28,2021/7/28,2021/8/27,2021/9/28,2021/10/28,2021/11/29"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    # for S in [10.87]:
    #     # 已敲入
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.8, U=1.05, M=0.8, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0.0, par=1, outidx=1, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Price',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))
    # 熬成资产 结束


    # KO = 71.74  # 起初价格
    # Vol = 68/100
    # Rebate = 40/100
    # BeginDate = datetime(2021, 6, 1)
    # NowDate = datetime(2021, 6, 28)
    # ObDateStr = "2021/7/1,2021/8/2,2021/9/1,2021/9/30,2021/11/1,2021/12/1"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    # for S in [86.6]:
    #     # 已敲入
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.75, U=1.03, M=0.0, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0, par=1, outidx=0, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Price',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))
    #
    #
    #
    # KO = 381.547  # 起初价格
    # Vol = 65/100
    # Rebate = 40/100
    # BeginDate = datetime(2021, 5, 31)
    # NowDate = datetime(2021, 6, 28)
    # ObDateStr = "2021/6/30,2021/7/30,2021/8/31,2021/9/30,2021/11/1,2021/11/30"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    # for S in [453.44]:
    #     # 已敲入
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.8, U=1.03, M=0.0, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0, par=1, outidx=0, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Price',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))


    # KO = 1  # 起初价格
    # Vol = 12/100
    # Rebate = 15.8/100
    # BeginDate = datetime(2021, 6, 30)
    # NowDate = datetime(2021, 6, 30)
    # ObDateStr = "2021/7/30,2021/8/31,2021/9/30,2021/11/1,2021/11/30,2021/12/30,2022/1/30,2022/2/27,2022/3/30,2022/4/30,2022/5/30,2022/6/30,2022/7/30,2022/8/31,2022/9/30,2022/11/1,2022/11/30,2022/12/30,2023/1/30,2023/2/27,2023/3/30,2023/4/30,2023/5/30,2023/6/30"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    # for S in [1]:
    #     # 已敲入
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.85, U=1.03, M=0.85, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.015, dividend=0.015+0.09, Rebate=Rebate,
    #                                         C=0.025*0.15, par=1, outidx=0, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Price',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))


    # KO = 75.90  # 起初价格
    # Vol = 65/100
    # Rebate = 43.5/100
    # BeginDate = datetime(2021, 2, 1)
    # NowDate = datetime(2021, 6, 29)
    # ObDateStr = "2021/3/1,2021/4/1,2021/4/29,2021/6/1,2021/7/1,2021/8/2"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    # for S in [89.8]:
    #     # 已敲入
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.7, U=1.03, M=0.0, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0, par=1, outidx=0, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Price',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))

    # KO = 46.54  # 起初价格
    # Vol = 35/100
    # Rebate = 31/100
    # BeginDate = datetime(2021, 1, 27)
    # NowDate = datetime(2021, 7, 2)
    # ObDateStr = "2021/2/26,2021/3/26,2021/4/27,2021/5/27,2021/6/28,2021/7/27"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    # for S in [35]:
    #     # 已敲入
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.8, U=1.03, M=0.0, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0, par=1, outidx=0, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Delta',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))


    # KO = 45.18 # 起初价格
    # Vol = 35/100
    # Rebate = 40/100
    # BeginDate = datetime(2021, 2, 1)
    # NowDate = datetime(2021, 7, 5)
    # ObDateStr = "2021/3/1,2021/4/1,2021/4/29,2021/6/1,2021/7/1,2021/8/2"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    # for S in [35]:
    #     # 已敲入
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.85, U=1.03, M=0.0, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0, par=1, outidx=0, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Delta',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))

    # KO = 45.18 # 起初价格
    # Vol = 35/100
    # Rebate = 40/100
    # BeginDate = datetime(2021, 2, 22)
    # NowDate = datetime(2021, 7, 5)
    # ObDateStr = "2021/3/22,2021/4/22,2021/5/21,2021/6/21,2021/7/21,2021/8/23"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    # for S in [35]:
    #     # 已敲入
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.85, U=1.03, M=0.0, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0, par=1, outidx=1, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Delta',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))

    # KO = 45.18  # 起初价格
    # Vol = 35/100
    # Rebate = 31/100
    # BeginDate = datetime(2021, 1, 27)
    # NowDate = datetime(2021, 7, 6)
    # ObDateStr = "2021/2/26,2021/3/26,2021/4/27,2021/5/27,2021/6/28,2021/7/27"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    #
    # # 已敲入
    # for S in [34.95]:
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.8, U=1.03, M=0.0, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0, par=1, outidx=1, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Delta',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))
    #
    # KO = 43.34   # 起初价格
    # Vol = 35/100
    # Rebate = 40/100
    # BeginDate = datetime(2021, 2, 1)
    # NowDate = datetime(2021, 7, 6)
    # ObDateStr = "2021/3/1,2021/4/1,2021/4/29,2021/6/1,2021/7/1,2021/8/2"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    #
    # # 已敲入
    # for S in [34.95]:
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.85, U=1.03, M=0.0, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0, par=1, outidx=1, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Delta',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))
    #
    # KO = 45.84   # 起初价格
    # Vol = 35/100
    # Rebate = 40.2/100
    # BeginDate = datetime(2021, 2, 22)
    # NowDate = datetime(2021, 7, 6)
    # ObDateStr = "2021/3/22,2021/4/22,2021/5/21,2021/6/21,2021/7/21,2021/8/23"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    #
    # # 已敲入
    # for S in [34.95]:
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.85, U=1.03, M=0.0, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0, par=1, outidx=1, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Delta',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))
    #
    # KO = 38.77   # 起初价格
    # Vol = 35/100
    # Rebate = 42/100
    # BeginDate = datetime(2021, 6, 10)
    # NowDate = datetime(2021, 7, 6)
    # ObDateStr = "2021/7/9,2021/8/10,2021/9/10,2021/10/11,2021/11/10,2021/12/10"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    #
    # # 已敲入
    # for S in [34.95]:
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.85, U=1.03, M=0.0, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0, par=1, outidx=1, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Delta',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))

    # # 2/3 亿纬锂能
    # KO = 112.69   # 起初价格
    # Vol = 65/100
    # Rebate = 61.2/100
    # BeginDate = datetime(2021, 2, 3)
    # NowDate = datetime(2021, 7, 12)
    # ObDateStr = "2021/3/3,2021/4/6,2021/5/6,2021/6/3,2021/7/5,2021/8/3"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    #
    # # 已敲入
    # for S in [133]:
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.75, U=1.03, M=0.0, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0, par=1, outidx=1, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Price',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))

    #
    # KO = 88.30   # 起初价格
    # Vol = 20/100
    # Rebate = 40/100
    # BeginDate = datetime(2021, 2, 18)
    # NowDate = datetime(2021, 7, 15)
    # ObDateStr = "2021/3/18,2021/4/19,2021/5/18,2021/6/18,2021/7/19,2021/8/18"
    #
    # UnWindPnL = []
    # ObDate = GetStrSplit2(ObDateStr)
    #
    # # 已敲入
    # for S in [88.3]:
    #     C = AutoCall_NewSnowBall_All_Series(Series=S/KO, K=1, L=0.8, U=1, M=0.7, Step=0, T=NowDate,
    #                                         sigma=Vol, r=0.04, dividend=0.0, Rebate=Rebate,
    #                                         C=0.025*0.3, par=1, outidx=0, ObDate=ObDate,
    #                                         BeginDate=BeginDate, life=1, rest=0, greekstype='Delta',
    #                                         SalesFee=0)
    #     UnWindPnL.append(str(round(C*100,2))+"%")
    # print(", ".join(UnWindPnL))

    print(AutoCall_NewSnowBall_All_Series(Series=[1], K=1, L=0.75, U=1,
                                    M=0, Step=0, T=date,
                                    sigma=Vol_new, r=rf, dividend=rf - mu, Rebate=Rebate,
                                    C=0.025 * Margin, par=1, outidx=if_in, ObDate=ObDate,
                                    BeginDate=s_d, life=1, rest=0, greekstype='Delta',
                                    SalesFee=0))

