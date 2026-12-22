import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Theme, Card, Flex, Grid, Text, Heading, Badge, Button, Table, Tabs, Select, Callout } from '@radix-ui/themes';
import { Activity, ArrowUpRight, Wallet, RefreshCw, Layers, ShieldCheck } from 'lucide-react';
import { createChart, CandlestickSeries, LineSeries, ColorType } from 'lightweight-charts';
import '@radix-ui/themes/styles.css';
import './style.css';

const pairs = ['BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'BNB/USDT', 'XRP/USDT'];
const money = n => n == null ? '—' : Number(n).toLocaleString('en-US', {minimumFractionDigits: 2, maximumFractionDigits: 2});
const date = n => n ? new Date(n).toLocaleString('ru-RU', {timeZone: 'UTC'}) + ' UTC' : '—';
async function get(url, signal) {
  const r = await fetch(url, {signal});
  if (!r.ok) throw new Error(`HTTP ${r.status}: ${url}`);
  return r.json();
}

function Chart({points, candles = false}) {
  const ref = useRef(null);
  useEffect(() => {
    const chart = createChart(ref.current, {autoSize: true, height: 260,
      layout: {background: {type: ColorType.Solid, color: '#111113'}, textColor: '#9b9ba7', attributionLogo: true},
      grid: {vertLines: {color: '#202024'}, horzLines: {color: '#202024'}},
      timeScale: {timeVisible: true, borderColor: '#303036'}, rightPriceScale: {borderColor: '#303036'}});
    const series = chart.addSeries(candles ? CandlestickSeries : LineSeries, candles ?
      {upColor: '#30a46c', downColor: '#e5484d', wickUpColor: '#30a46c', wickDownColor: '#e5484d', borderVisible: false} :
      {color: '#3dd68c', lineWidth: 2, priceFormat: {type: 'price', precision: 2, minMove: 0.01}});
    const valid = points.filter(p => Number.isFinite(p.time));
    series.setData([...new Map(valid.map(p => [Math.floor(p.time), {...p, time: Math.floor(p.time)}])).values()].sort((a,b) => a.time-b.time));
    chart.timeScale().fitContent();
    return () => chart.remove();
  }, [points, candles]);
  return <div ref={ref} className="chart" aria-label={candles ? 'Свечи 1h' : 'Реализованный баланс USDT'}/>;
}

function TradeTable({rows, closed}) {
  return rows.length ? <Table.Root><Table.Header><Table.Row>
    {['ID / Пара','Открытие','Объём, USDT','Вход','Выход / Сейчас','PnL, USDT', closed ? 'Закрытие / Причина' : 'Сигнал'].map(x => <Table.ColumnHeaderCell key={x}>{x}</Table.ColumnHeaderCell>)}
  </Table.Row></Table.Header><Table.Body>{rows.map(t => <Table.Row key={t.trade_id}>
    <Table.RowHeaderCell>#{t.trade_id} · {t.pair}</Table.RowHeaderCell><Table.Cell>{date(t.open_timestamp)}</Table.Cell>
    <Table.Cell>{money(t.stake_amount)}</Table.Cell><Table.Cell>{money(t.open_rate)}</Table.Cell>
    <Table.Cell>{money(closed ? t.close_rate : t.current_rate)}</Table.Cell>
    <Table.Cell><Text color={(t.profit_abs ?? 0) < 0 ? 'red' : 'green'}>{money(t.profit_abs)}</Text></Table.Cell>
    <Table.Cell>{closed ? `${date(t.close_timestamp)} · ${t.exit_reason}` : t.enter_tag}</Table.Cell>
  </Table.Row>)}</Table.Body></Table.Root> : <div className="empty"><Layers size={23}/><Text>Пока нет {closed ? 'закрытых' : 'открытых'} сделок</Text><Text size="2" color="gray">Только фактические сделки paper-forward. Исторический OOS сюда не подмешивается.</Text></div>;
}

function App() {
  const [data, setData] = useState(null), [market, setMarket] = useState({}), [error, setError] = useState('');
  const [pair, setPair] = useState(pairs[0]), [busy, setBusy] = useState(false);
  const [marketErrors, setMarketErrors] = useState({});
  const refreshRef = useRef(null);
  useEffect(() => {
    const controller = new AbortController();
    let running = false;
    const refresh = async () => {
      if (running) return;
      running = true; setBusy(true);
      try {
        const [d, ...results] = await Promise.allSettled([get('/api/dashboard', controller.signal),
          ...pairs.map(p => get('/api/candles?pair='+encodeURIComponent(p), controller.signal))]);
        if (controller.signal.aborted) return;
        if (d.status === 'rejected') throw d.reason;
        setData(d.value); setError('');
        const next = {}, failures = {};
        results.forEach((r,i) => r.status === 'fulfilled' ? next[pairs[i]] = r.value : failures[pairs[i]] = r.reason.message);
        setMarket(next); setMarketErrors(failures);
      } catch (e) { if (!controller.signal.aborted) setError(e.message); }
      finally { running = false; if (!controller.signal.aborted) setBusy(false); }
    };
    refreshRef.current = refresh;
    refresh(); const id = setInterval(refresh, 15000);
    return () => { clearInterval(id); controller.abort(); };
  }, []);
  const bot = data?.bot, api = data?.api || {}, profit = api.profit;
  const open = api.status || [];
  const balance = api.balance?.currencies?.find(c => c.currency === 'USDT');
  const rows = market[pair]?.rows || [];
  const chartPoints = rows.map(r => ({time: new Date(r.date).getTime()/1000, open:r.open, high:r.high, low:r.low, close:r.close}));
  const failed = Object.keys(data?.errors || {});
  return <Theme appearance="dark" accentColor="green" grayColor="slate" radius="medium" scaling="95%">
    <header><Flex align="center" gap="3"><div className="brand"><Activity size={20}/></div><Heading size="4">QUANT LAB</Heading><Text color="gray" size="2">/ Paper terminal</Text></Flex><Flex align="center" gap="3"><Badge color="amber" variant="soft">PAPER · NO REAL FUNDS</Badge><Badge color={bot?.status === 'RUNNING' ? 'green' : 'gray'}>{bot?.status || 'CONNECTING'}</Badge></Flex></header>
    <main><Flex justify="between" align="center" mb="5" wrap="wrap" gap="3"><div><Heading size="7">Обзор счёта</Heading><Text color="gray" as="p" mt="2">HourlyMeta · Binance Spot · 1h / 4h / 1d · Read-only</Text></div><Button variant="outline" color="gray" onClick={() => refreshRef.current?.()} disabled={busy}><RefreshCw size={15}/>{busy ? 'Обновление…' : 'Обновить'}</Button></Flex>
    {(error || failed.length > 0) && <Callout.Root color="red" mb="4"><Callout.Text>Данные недоступны или устарели: {error || failed.join(', ')}. Последний успешный снимок: {date(data?.as_of)}</Callout.Text></Callout.Root>}
    <Grid columns={{initial:'1',sm:'2',lg:'4'}} gap="4" mb="5">
      {[[Wallet,'Реализованный баланс',money(bot?.virtual_balance_realized_usdt),'USDT · без плавающего PnL'],[ArrowUpRight,'Закрытый PnL',money(profit?.profit_closed_coin),'USDT · после комиссий'],[Layers,'Открытые позиции',api.status ? `${open.length} / 5` : '—',`Свободно ${money(balance?.free ?? bot?.free_usdt)} USDT`],[ShieldCheck,'Модели готовы',data ? `${data.models.filter(m => m.status==='ready').length} / 5` : '—','Primary + Meta · retrain 8h']].map(([Icon,label,value,hint]) => <Card key={label}><Flex justify="between" mb="3"><Text size="2" color="gray">{label}</Text><Icon size={17} color="#9b9ba7"/></Flex><Heading size="7" className="numbers">{value}</Heading><Text size="1" color="gray" as="p" mt="2">{hint}</Text></Card>)}
    </Grid>
    <Grid columns={{initial:'1',lg:'2'}} gap="4" mb="5">
      <Card><Flex justify="between" align="center" mb="3"><Heading size="3">Кривая баланса</Heading><Badge color="gray">Realized · USDT</Badge></Flex>{data?.equity ? <Chart points={data.equity}/> : <div className="empty">История баланса недоступна</div>}<Text color="gray" size="1">Начальный капитал + закрытый PnL. Без сделок линия остаётся плоской.</Text></Card>
      <Card><Flex justify="between" align="center" mb="3"><Heading size="3">Рынок · 1h</Heading><Select.Root value={pair} onValueChange={setPair}><Select.Trigger aria-label="Торговая пара"/><Select.Content>{pairs.map(p => <Select.Item key={p} value={p}>{p}</Select.Item>)}</Select.Content></Select.Root></Flex>{rows.length ? <Chart points={chartPoints} candles/> : <div className="empty">{marketErrors[pair] || 'Ожидание обработанных свечей…'}</div>}<Text color="gray" size="1">Закрытые свечи Freqtrade · {date(market[pair]?.last_analyzed)}</Text></Card>
    </Grid>
    <Card mb="5"><Flex justify="between" mb="4" align="center"><Heading size="4">Модели и Regime Filter</Heading><Badge variant="outline">Frozen thresholds · {bot?.threshold ?? '—'} / {bot?.meta_threshold ?? '—'}</Badge></Flex><div className="table-scroll"><Table.Root><Table.Header><Table.Row>{['Пара','Модель','Режим','Primary / Meta','Строк / Meta','Обучена (UTC)','Следующая очередь ≥ (UTC)'].map(t => <Table.ColumnHeaderCell key={t}>{t}</Table.ColumnHeaderCell>)}</Table.Row></Table.Header><Table.Body>{(data?.models || []).map(m => {
      const r = market[m.pair]?.rows.at(-1), enabled = r?.regime;
      return <Table.Row key={m.pair}><Table.RowHeaderCell>{m.pair}</Table.RowHeaderCell><Table.Cell><Badge color={m.status==='ready' ? 'green' : 'red'}>{m.status}</Badge></Table.Cell><Table.Cell><Badge color={enabled===1 ? 'green' : 'gray'}>{enabled==null ? 'Нет данных' : enabled===1 ? 'TREND · PASS' : 'FILTERED'}</Badge></Table.Cell><Table.Cell>{r?.['&-primary']?.toFixed(3) ?? '—'} / {r?.['&-meta']?.toFixed(3) ?? '—'}{r?.do_predict !== 1 && <Text color="amber" size="1"> · invalid</Text>}</Table.Cell><Table.Cell>{m.rows ?? '—'} / {m.meta_rows ?? '—'}</Table.Cell><Table.Cell>{date(m.trained_at)}</Table.Cell><Table.Cell>{date(m.next_retrain_at)}</Table.Cell></Table.Row>;
    })}</Table.Body></Table.Root></div><Text size="1" color="gray" as="p" mt="3">Время — оценка trained_at + 8h, не обещание точного старта: FreqAI обучает пары последовательно. Режим — из последней обработанной закрытой свечи стратегии.</Text></Card>
    <Card><Tabs.Root defaultValue="open"><Tabs.List><Tabs.Trigger value="open">Открытые позиции ({api.status ? open.length : '—'})</Tabs.Trigger><Tabs.Trigger value="closed">Журнал сделок ({data && !failed.includes('trades') ? data.closed.length : '—'})</Tabs.Trigger></Tabs.List><div className="table-scroll"><Tabs.Content value="open"><TradeTable rows={open}/></Tabs.Content><Tabs.Content value="closed"><TradeTable rows={[...(data?.closed || [])].reverse()} closed/></Tabs.Content></div></Tabs.Root></Card>
    <footer><Text size="1" color="gray">PID {bot?.pid ?? '—'} · Heartbeat {bot?.heartbeat_age_seconds ?? '—'}s · Обновлено {date(data?.as_of)}</Text><Text size="1" color="gray" className="hash">Freeze {data?.freeze?.slice(0,16) || '—'} · <a href="https://www.tradingview.com/" target="_blank" rel="noreferrer">Charts by TradingView</a></Text></footer>
    </main></Theme>;
}
createRoot(document.getElementById('root')).render(<App/>);
